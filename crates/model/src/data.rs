//! Corpus in, batches of token ids out.

use candle_core::{Device, Result, Tensor};

/// xorshift64, same as in `autograd` — the crates stay independent on purpose
/// (`autograd` is a dead end, not a dependency), so the six lines are repeated
/// rather than shared.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Share of the corpus held out for validation: the last 10%, as in every
/// run since M3, so val losses stay comparable across milestones.
pub const VAL_FRACTION: f64 = 0.1;

/// A tokenized corpus, split once into train and validation.
pub struct Dataset {
    pub train: Vec<u32>,
    pub val: Vec<u32>,
    pub vocab_size: usize,
}

impl Dataset {
    /// Splits by position, not at random: the validation slice is the tail of
    /// the corpus. Random sampling would put near-identical sentences on both
    /// sides and make the validation loss flattering nonsense.
    pub fn new(tokens: Vec<u32>, vocab_size: usize, val_fraction: f64) -> Self {
        let cut = ((tokens.len() as f64) * (1.0 - val_fraction)) as usize;
        Dataset {
            train: tokens[..cut].to_vec(),
            val: tokens[cut..].to_vec(),
            vocab_size,
        }
    }

    /// One batch of `batch` windows of length `block`.
    ///
    /// Returns inputs `[B, T]` and targets `[B, T]`, where `target[b][t]` is the
    /// token that followed `input[b][t]`. The whole of next-token prediction is
    /// that one-position shift.
    pub fn batch(
        &self,
        split: Split,
        shape: BatchShape,
        rng: &mut Rng,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let BatchShape { batch, block } = shape;
        let data = match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
        };
        assert!(data.len() > block + 1, "corpus shorter than one window");

        let mut inputs = Vec::with_capacity(batch * block);
        let mut targets = Vec::with_capacity(batch * block);
        for _ in 0..batch {
            // Windows start anywhere, so the model never sees the corpus in a
            // fixed alignment.
            let start = rng.below(data.len() - block - 1);
            inputs.extend_from_slice(&data[start..start + block]);
            targets.extend_from_slice(&data[start + 1..start + block + 1]);
        }

        // [B, T]
        let inputs = Tensor::from_vec(inputs, (batch, block), device)?;
        let targets = Tensor::from_vec(targets, (batch, block), device)?;
        Ok((inputs, targets))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
}

/// The `[B, T]` of every tensor in the loop: B windows of T tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchShape {
    pub batch: usize,
    pub block: usize,
}

/// Cross-entropy of always predicting the uniform distribution: `ln(V)`.
///
/// The floor a model must beat to have learned anything at all.
pub fn uniform_baseline(vocab_size: usize) -> f64 {
    (vocab_size as f64).ln()
}

/// Cross-entropy of always predicting the corpus's own token frequencies.
///
/// The sharper bar: it uses no context whatsoever, so anything a model gains
/// over this is genuinely about what came before.
pub fn unigram_baseline(tokens: &[u32], vocab_size: usize) -> f64 {
    let mut counts = vec![0usize; vocab_size];
    for &t in tokens {
        counts[t as usize] += 1;
    }

    let total = tokens.len() as f64;
    let mut entropy = 0.0;
    for c in counts {
        if c > 0 {
            let p = c as f64 / total;
            entropy -= p * p.ln();
        }
    }
    entropy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_are_inputs_shifted_by_one() {
        let data = Dataset::new((0..100u32).collect(), 100, 0.1);
        let mut rng = Rng::new(1);
        let (x, y) = data
            .batch(
                Split::Train,
                BatchShape { batch: 4, block: 8 },
                &mut rng,
                &Device::Cpu,
            )
            .unwrap();

        assert_eq!(x.dims(), &[4, 8]); // [B, T]
        assert_eq!(y.dims(), &[4, 8]);

        // The corpus is 0,1,2,... so every target must be its input plus one.
        let xs: Vec<u32> = x.flatten_all().unwrap().to_vec1().unwrap();
        let ys: Vec<u32> = y.flatten_all().unwrap().to_vec1().unwrap();
        for (a, b) in xs.iter().zip(&ys) {
            assert_eq!(*b, a + 1);
        }
    }

    #[test]
    fn split_is_positional() {
        let data = Dataset::new((0..100u32).collect(), 100, 0.1);
        assert_eq!(data.train.len(), 90);
        assert_eq!(data.val.len(), 10);
        assert_eq!(data.val[0], 90); // the tail, not a random sample
    }

    #[test]
    fn baselines_are_ordered() {
        // A skewed corpus: unigram knows the skew, uniform does not.
        let mut tokens = vec![0u32; 90];
        tokens.extend(vec![1u32; 10]);

        let uniform = uniform_baseline(2);
        let unigram = unigram_baseline(&tokens, 2);

        assert!((uniform - 2f64.ln()).abs() < 1e-12);
        assert!(unigram < uniform, "{unigram} should be below {uniform}");

        // A flat corpus gives the two the same value — there is no skew to know.
        let flat: Vec<u32> = (0..100).map(|i| i % 2).collect();
        assert!((unigram_baseline(&flat, 2) - uniform).abs() < 1e-12);
    }
}
