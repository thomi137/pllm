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

    /// The whole state: xorshift's next output depends on these 64 bits
    /// and nothing else. Saved with a checkpoint so a resumed run draws the
    /// same batches it would have drawn without stopping (M7).
    pub fn state(&self) -> u64 {
        self.0
    }

    /// Inverse of [`state`](Self::state). Unlike [`new`](Self::new) it
    /// does not touch the bits. 0 is xorshift's one fixed point (it would
    /// return 0 forever) and is refused.
    pub fn from_state(state: u64) -> Option<Self> {
        (state != 0).then_some(Rng(state))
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

/// Share of the corpus held out for validation when there is no separate
/// validation text: the last 10%, as in every run since M3, so val losses
/// stay comparable across milestones.
pub const VAL_FRACTION: f64 = 0.1;

/// A tokenized corpus in two parts, train and validation: either one text
/// cut once ([`new`](Dataset::new)), or two texts that were separate from
/// the start ([`with_val`](Dataset::with_val)).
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

    /// Validation text that was never part of the training text.
    ///
    /// For a corpus of whole books the positional cut is the wrong one: its
    /// tail is the end of whichever book comes last, whose beginning the
    /// model has trained on. Held-out books measure how well the model
    /// reads prose it has never seen (design.md D13).
    pub fn with_val(train: Vec<u32>, val: Vec<u32>, vocab_size: usize) -> Self {
        Dataset {
            train,
            val,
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

/// Identifies the tokens a run was trained and validated on: the length of
/// each part, for reading, and a hash over both, for checking.
///
/// A resumed run must see the same train and val tokens. With others, the
/// losses before and after the resume would no longer be comparable, with
/// nothing to show it. The merge table is already in the checkpoint; this
/// closes the other half.
///
/// Both lengths are needed, not only their sum: the hash runs over train
/// then val without a mark between them, so the same stream cut somewhere
/// else has the same hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorpusId {
    pub train_tokens: usize,
    pub val_tokens: usize,
    pub hash: u64,
}

impl Dataset {
    /// FNV-1a, 64 bit, over every token id as 4 little-endian bytes, train
    /// then val: the whole stream in corpus order. Not cryptographic, and
    /// it need not be. It only has to tell two corpora apart that someone
    /// mixed up by accident.
    pub fn corpus_id(&self) -> CorpusId {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = OFFSET;
        for &id in self.train.iter().chain(&self.val) {
            for byte in id.to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(PRIME);
            }
        }
        CorpusId {
            train_tokens: self.train.len(),
            val_tokens: self.val.len(),
            hash,
        }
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
    fn corpus_id_tells_corpora_apart() {
        let a = Dataset::new((0..100u32).collect(), 100, 0.1);
        let same = Dataset::new((0..100u32).collect(), 100, 0.1);
        assert_eq!(a.corpus_id(), same.corpus_id());

        // Same length, same tokens, two swapped: the count cannot see it.
        let mut swapped: Vec<u32> = (0..100).collect();
        swapped.swap(10, 11);
        let b = Dataset::new(swapped, 100, 0.1);
        assert_eq!(a.corpus_id().train_tokens, b.corpus_id().train_tokens);
        assert_ne!(a.corpus_id().hash, b.corpus_id().hash);

        // Same stream, cut elsewhere: the hash cannot see it, the lengths
        // do.
        let c = Dataset::with_val((0..80).collect(), (80..100).collect(), 100);
        assert_eq!(a.corpus_id().hash, c.corpus_id().hash);
        assert_ne!(a.corpus_id(), c.corpus_id());

        // FNV-1a's published value for the empty input is its offset basis.
        let empty = Dataset {
            train: vec![],
            val: vec![],
            vocab_size: 1,
        };
        assert_eq!(empty.corpus_id().hash, 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn rng_continues_from_its_saved_state() {
        let mut a = Rng::new(42);
        for _ in 0..17 {
            a.below(1000);
        }
        let mut b = Rng::from_state(a.state()).unwrap();
        let next_a: Vec<usize> = (0..10).map(|_| a.below(1000)).collect();
        let next_b: Vec<usize> = (0..10).map(|_| b.below(1000)).collect();
        assert_eq!(next_a, next_b);
        assert!(Rng::from_state(0).is_none());
    }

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
    fn separate_val_tokens_never_reach_a_training_batch() {
        // Train is all 1s, val all 2s: any mix-up shows in a single token.
        let data = Dataset::with_val(vec![1; 50], vec![2; 50], 3);
        let shape = BatchShape { batch: 8, block: 8 };
        let mut rng = Rng::new(1);
        for (split, only) in [(Split::Train, 1u32), (Split::Val, 2u32)] {
            let (x, y) = data.batch(split, shape, &mut rng, &Device::Cpu).unwrap();
            for t in [x, y] {
                let ids: Vec<u32> = t.flatten_all().unwrap().to_vec1().unwrap();
                assert!(ids.iter().all(|&id| id == only), "{split:?}: {ids:?}");
            }
        }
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
