//! M8: a counting n-gram model with interpolated Kneser-Ney smoothing.
//!
//! No weights, no gradients. "Training" is one pass over the text that
//! counts every n-gram; the prediction for the next token is arithmetic on
//! those counts. It sits between the bigram (one token of context, learned
//! by gradient descent) and the transformer (64 tokens of context): it sees
//! n − 1 tokens, and it only knows contexts it has seen verbatim.
//!
//! **Smoothing** decides what the model says about a context it has seen
//! rarely or never. Interpolated Kneser-Ney ([Kneser & Ney 1995]; [Chen &
//! Goodman 1999]; formula as in [Goodman 2001], section 2) does it in two
//! moves:
//!
//! 1. **Absolute discounting.** Every count of a context gives up a fixed
//!    amount D (0 < D ≤ 1). The probability mass freed that way goes to
//!    the next-lower order, which uses one token of context less. At the
//!    bottom, order 1 hands its freed mass to the uniform distribution, so
//!    no token ever gets probability 0.
//! 2. **Continuation counts below the top.** The lower orders do not count
//!    how *often* a k-gram occurs, but after how many *different* tokens it
//!    occurs. A lower order is only consulted when the higher one has little
//!    to say, and then the question is "how likely is this token in a new
//!    context", not "how frequent is it". A token that is frequent but
//!    always follows the same word (*Francisco* after *San*) is a poor guess
//!    after an unseen context.
//!
//! For a context h of k − 1 tokens, with h' the same context without its
//! oldest token:
//!
//! ```text
//! P_k(w | h) = max(c(h w) − D_k, 0) / c(h ·)  +  D_k · N(h ·) / c(h ·) · P_{k−1}(w | h')
//! ```
//!
//! c is the raw count at the top order and the continuation count below it,
//! c(h ·) the sum of c(h w) over all w, N(h ·) the number of different w
//! with c(h w) > 0, and P_0 the uniform distribution 1/V. A context that
//! was never seen at order k passes P_{k−1} through unchanged. The second
//! term is exactly the mass the discounts freed, so every P_k sums to 1.
//!
//! D_k = n1 / (n1 + 2·n2), with n1 and n2 the number of k-grams counted
//! exactly once and exactly twice ([Ney, Essen & Kneser 1994]). Counts are
//! whole numbers ≥ 1 and D_k ≤ 1, so c − D_k is never negative. If no
//! k-gram was counted once, the formula gives 0, which would leave no mass
//! for unseen tokens; D_k is then 0.5.
//!
//! **Keys.** A k-gram is stored as one `u64`: its tokens as the digits of a
//! number in base V, oldest first. `[3, 7]` with V = 10 is 37. The context
//! of a k-gram is then `key / V`, its last token `key % V`, and the same
//! k-gram without its oldest token `key % V^(k−1)`. V^n must fit into 64
//! bits: n ≤ 6 for V = 1156.
//!
//! [Ney, Essen & Kneser 1994]: https://www.sciencedirect.com/science/article/abs/pii/S0885230884710011
//! [Kneser & Ney 1995]: https://doi.org/10.1109/ICASSP.1995.479394
//! [Chen & Goodman 1999]: https://doi.org/10.1006/csla.1999.0128
//! [Goodman 2001]: https://arxiv.org/abs/cs/0108005

use std::collections::HashMap;

use candle_core::{Result, Tensor};

use crate::lm::{LanguageModel, Mode};

/// The tokens as one number in base `v`, oldest token first.
pub fn pack(tokens: &[u32], v: u64) -> u64 {
    let mut key = 0;
    for &t in tokens {
        key = key * v + t as u64;
    }
    key
}

/// Inverse of [`pack`] for a k-gram of `k` tokens.
pub fn unpack(mut key: u64, k: usize, v: u64) -> Vec<u32> {
    let mut tokens = vec![0; k];
    for i in (0..k).rev() {
        tokens[i] = (key % v) as u32;
        key /= v;
    }
    tokens
}

/// Where the continuations of one context are in [`Order::next`].
#[derive(Debug, Clone, Copy)]
struct Context {
    start: usize,
    /// N(h ·): different tokens seen after this context.
    len: usize,
    /// c(h ·): their counts summed.
    total: u64,
}

/// The counts of one order k: every k-gram, grouped by its context.
struct Order {
    contexts: HashMap<u64, Context>,
    /// `(next token, count)` for every k-gram; a context's continuations
    /// are one contiguous slice, located by [`Context`].
    next: Vec<(u32, u32)>,
    discount: f64,
}

impl Order {
    /// `rows` are `(k-gram key, count)`, sorted by key, so the k-grams of
    /// one context are neighbours.
    fn new(rows: &[(u64, u32)], v: u64) -> Order {
        let mut contexts = HashMap::new();
        let mut next = Vec::with_capacity(rows.len());
        let mut once = 0u64;
        let mut twice = 0u64;
        for &(key, count) in rows {
            let context = key / v;
            let token = (key % v) as u32;
            let entry = contexts.entry(context).or_insert(Context {
                start: next.len(),
                len: 0,
                total: 0,
            });
            entry.len += 1;
            entry.total += count as u64;
            next.push((token, count));
            match count {
                1 => once += 1,
                2 => twice += 1,
                _ => {}
            }
        }
        let discount = if once == 0 {
            0.5
        } else {
            once as f64 / (once + 2 * twice) as f64
        };
        Order {
            contexts,
            next,
            discount,
        }
    }
}

/// Continuation counts of order k from the k+1-grams above it: for every
/// k-gram, the number of different tokens seen before it. Each distinct
/// k+1-gram `x g` adds one to `g`, which is the k+1-gram's key without its
/// oldest digit, `key % V^k`.
fn continuation_counts(above: &[(u64, u32)], v_pow_k: u64) -> Vec<(u64, u32)> {
    let mut counts: HashMap<u64, u32> = HashMap::new();
    for &(key, _) in above {
        *counts.entry(key % v_pow_k).or_insert(0) += 1;
    }
    let mut rows: Vec<(u64, u32)> = counts.into_iter().collect();
    rows.sort_unstable();
    rows
}

/// A counted n-gram model. See the module documentation for the maths.
pub struct Ngram {
    order: usize,
    vocab_size: usize,
    /// The n-gram counts as counted, sorted by key: all a checkpoint needs.
    /// Everything in `orders` is derived from them.
    counts: Vec<(u64, u32)>,
    /// `orders[k - 1]` is order k, for k = 1..=n.
    orders: Vec<Order>,
}

impl Ngram {
    /// Counts every n-gram of `tokens`.
    pub fn count(tokens: &[u32], vocab_size: usize, order: usize) -> Result<Ngram> {
        check_order(vocab_size, order)?;
        let v = vocab_size as u64;
        let mut counts: HashMap<u64, u32> = HashMap::new();
        for window in tokens.windows(order) {
            *counts.entry(pack(window, v)).or_insert(0) += 1;
        }
        let mut rows: Vec<(u64, u32)> = counts.into_iter().collect();
        rows.sort_unstable();
        Ngram::from_counts(vocab_size, order, rows)
    }

    /// The model for given n-gram counts, `(key, count)` sorted by key.
    fn from_counts(vocab_size: usize, order: usize, counts: Vec<(u64, u32)>) -> Result<Ngram> {
        check_order(vocab_size, order)?;
        let v = vocab_size as u64;
        // Top order first: raw counts. Each order below gets continuation
        // counts from the one above it.
        let mut orders = Vec::with_capacity(order);
        let mut rows = counts.clone();
        for k in (1..=order).rev() {
            orders.push(Order::new(&rows, v));
            if k > 1 {
                rows = continuation_counts(&rows, v.pow(k as u32 - 1));
            }
        }
        orders.reverse();
        Ok(Ngram {
            order,
            vocab_size,
            counts,
            orders,
        })
    }

    /// The model from rows as a checkpoint stores them: `grams` holds
    /// `order` tokens per n-gram, oldest first, `counts` one count each.
    pub fn from_rows(
        vocab_size: usize,
        order: usize,
        grams: &[u32],
        counts: &[u32],
    ) -> Result<Ngram> {
        check_order(vocab_size, order)?;
        if grams.len() != counts.len() * order {
            candle_core::bail!(
                "{} n-gram tokens for {} counts at order {order}",
                grams.len(),
                counts.len()
            );
        }
        let v = vocab_size as u64;
        let mut rows = Vec::with_capacity(counts.len());
        for (gram, &count) in grams.chunks(order).zip(counts) {
            if let Some(&t) = gram.iter().find(|&&t| t as usize >= vocab_size) {
                candle_core::bail!("token {t} in an n-gram, but the vocabulary has {vocab_size}");
            }
            if count == 0 {
                candle_core::bail!("an n-gram with count 0: only seen n-grams are stored");
            }
            rows.push((pack(gram, v), count));
        }
        rows.sort_unstable();
        for pair in rows.windows(2) {
            if pair[0].0 == pair[1].0 {
                candle_core::bail!("the same n-gram twice in the counts");
            }
        }
        Ngram::from_counts(vocab_size, order, rows)
    }

    /// The inverse of [`from_rows`](Ngram::from_rows): n-gram tokens, flat,
    /// and their counts, sorted by n-gram.
    pub fn to_rows(&self) -> (Vec<u32>, Vec<u32>) {
        let v = self.vocab_size as u64;
        let mut grams = Vec::with_capacity(self.counts.len() * self.order);
        let mut counts = Vec::with_capacity(self.counts.len());
        for &(key, count) in &self.counts {
            grams.extend(unpack(key, self.order, v));
            counts.push(count);
        }
        (grams, counts)
    }

    /// n.
    pub fn order(&self) -> usize {
        self.order
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Different k-grams at order k: counted at the top, with a
    /// continuation count below it.
    pub fn distinct(&self, k: usize) -> usize {
        self.orders[k - 1].next.len()
    }

    /// D_k, the discount of order k.
    pub fn discount(&self, k: usize) -> f64 {
        self.orders[k - 1].discount
    }

    /// The distribution over the next token after `context` (oldest token
    /// first). Only the last n − 1 tokens are used; a shorter context uses
    /// the orders it has enough tokens for.
    pub fn probs(&self, context: &[u32]) -> Vec<f64> {
        let v = self.vocab_size as u64;
        let used = &context[context.len().saturating_sub(self.order - 1)..];

        // P_0: uniform.
        let mut p = vec![1.0 / self.vocab_size as f64; self.vocab_size]; // [V]
        for k in 1..=used.len() + 1 {
            let order = &self.orders[k - 1];
            let h = &used[used.len() - (k - 1)..]; // the last k − 1 tokens
            let Some(ctx) = order.contexts.get(&pack(h, v)) else {
                // Never seen at this order: P_k = P_{k-1}.
                continue;
            };
            let d = order.discount;
            let total = ctx.total as f64;
            // The mass the discounts freed, spread like the order below.
            let lambda = d * ctx.len as f64 / total;
            for x in p.iter_mut() {
                *x *= lambda;
            }
            for &(w, c) in &order.next[ctx.start..ctx.start + ctx.len] {
                p[w as usize] += (c as f64 - d) / total;
            }
        }
        p
    }
}

/// n ≥ 1, and V^n must fit into the 64-bit keys.
fn check_order(vocab_size: usize, order: usize) -> Result<()> {
    if order == 0 {
        candle_core::bail!("an n-gram model needs n ≥ 1");
    }
    if (vocab_size as u64).checked_pow(order as u32).is_none() {
        candle_core::bail!(
            "n = {order} is too large for V = {vocab_size}: V^n does not fit into a 64-bit key"
        );
    }
    Ok(())
}

impl LanguageModel for Ngram {
    /// `idx` [B, T] → [B, T, V] logits, which are ln P: a softmax over them
    /// gives P back, because P already sums to 1.
    ///
    /// Position t is predicted from tokens up to t inside its window, as
    /// for the transformer: at the start of a window the context is
    /// shorter than n − 1.
    fn forward(&self, idx: &Tensor, _mode: Mode) -> Result<Tensor> {
        let (b, t) = idx.dims2()?;
        let rows: Vec<Vec<u32>> = idx.to_vec2()?;
        let v = self.vocab_size;
        let mut out = Vec::with_capacity(b * t * v);
        for row in &rows {
            for pos in 0..t {
                let p = self.probs(&row[..=pos]);
                for x in p {
                    out.push(x.ln() as f32);
                }
            }
        }
        Tensor::from_vec(out, (b, t, v), idx.device()) // [B, T, V]
    }

    /// n − 1 tokens of context, at least 1: `generate` needs a token to
    /// continue from even for n = 1, which ignores it.
    fn block_size(&self) -> usize {
        (self.order - 1).max(1)
    }
}

/// Mean −ln P over every position of `tokens` after the first, each
/// predicted from up to n − 1 tokens before it. Exact, no sampling: used by
/// the tests to compare orders on the same text.
pub fn mean_nll(model: &Ngram, tokens: &[u32]) -> f64 {
    let mut total = 0.0;
    for i in 1..tokens.len() {
        let p = model.probs(&tokens[..i]);
        total -= p[tokens[i] as usize].ln();
    }
    total / (tokens.len() - 1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Rng;
    use candle_core::Device;

    /// Rows of ids as a [B, T] tensor.
    fn ids(rows: &[&[u32]], device: &Device) -> Result<Tensor> {
        let t = rows[0].len();
        let mut flat = Vec::with_capacity(rows.len() * t);
        for r in rows {
            flat.extend_from_slice(r);
        }
        Tensor::from_vec(flat, (rows.len(), t), device) // [B, T]
    }

    /// A text of `n` tokens over a vocabulary of `v`, with some structure:
    /// mostly "next = previous + 1", sometimes a random jump.
    fn text(n: usize, v: u32, seed: u64) -> Vec<u32> {
        let mut rng = Rng::new(seed);
        let mut out = vec![0u32];
        for _ in 1..n {
            let prev = *out.last().unwrap();
            let next = if rng.unit() < 0.7 {
                (prev + 1) % v
            } else {
                rng.below(v as usize) as u32
            };
            out.push(next);
        }
        out
    }

    #[test]
    fn keys_are_numbers_in_base_v() {
        assert_eq!(pack(&[3, 7], 10), 37);
        assert_eq!(pack(&[], 10), 0);
        assert_eq!(unpack(37, 2, 10), vec![3, 7]);
        assert_eq!(unpack(7, 3, 10), vec![0, 0, 7]);
        let g = [1155, 0, 17, 1154, 3];
        assert_eq!(unpack(pack(&g, 1156), 5, 1156), g);
    }

    #[test]
    fn counts_and_continuation_counts_by_hand() {
        // 0 1 0 2 0 1: bigrams 01 ×2, 10, 02, 20.
        let m = Ngram::count(&[0, 1, 0, 2, 0, 1], 3, 2).unwrap();
        assert_eq!(m.distinct(2), 4);
        let (grams, counts) = m.to_rows();
        assert_eq!(grams, vec![0, 1, 0, 2, 1, 0, 2, 0]);
        assert_eq!(counts, vec![2, 1, 1, 1]);
        // Continuation counts: 0 follows 1 and 2, 1 follows 0, 2 follows 0.
        assert_eq!(m.distinct(1), 3);
        let order1 = &m.orders[0];
        let ctx = order1.contexts[&0];
        assert_eq!(ctx.total, 4);
        let slice = &order1.next[ctx.start..ctx.start + ctx.len];
        assert_eq!(slice, &[(0, 2), (1, 1), (2, 1)]);
    }

    #[test]
    fn the_discount_is_n1_over_n1_plus_2_n2() {
        // Bigram counts: 01 ×2, 10, 02, 20 → n1 = 3, n2 = 1 → 3 / 5.
        let m = Ngram::count(&[0, 1, 0, 2, 0, 1], 3, 2).unwrap();
        assert!((m.discount(2) - 0.6).abs() < 1e-12);
        // 01 ×2, 10 ×1 → n1 = 1, n2 = 1 → 1/3.
        let m = Ngram::count(&[0, 1, 0, 1], 2, 2).unwrap();
        assert!((m.discount(2) - 1.0 / 3.0).abs() < 1e-12);
        // Nothing counted once: D falls back to 0.5.
        let m = Ngram::count(&[0, 0, 0, 0], 2, 1).unwrap(); // 0 ×4
        assert_eq!(m.discount(1), 0.5);
    }

    #[test]
    fn every_distribution_sums_to_one_and_misses_nothing() {
        let v = 7;
        let tokens = text(400, v, 3);
        for order in 1..=4 {
            let m = Ngram::count(&tokens, v as usize, order).unwrap();
            // Every context of length 0..=3, seen or not.
            for len in 0..=3usize {
                for code in 0..(v as u64).pow(len as u32) {
                    let ctx = unpack(code, len, v as u64);
                    let p = m.probs(&ctx);
                    let sum: f64 = p.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-9, "n={order} {ctx:?}: sum {sum}");
                    assert!(p.iter().all(|&x| x > 0.0), "n={order} {ctx:?}: a zero");
                }
            }
        }
    }

    #[test]
    fn lower_orders_count_contexts_not_occurrences() {
        // Token 5 occurs ten times, always after 4 ("Francisco" after
        // "San"). Token 6 occurs four times, after four different tokens.
        let mut tokens = Vec::new();
        for _ in 0..10 {
            tokens.extend([4, 5]);
        }
        tokens.extend([0, 6, 1, 6, 2, 6, 3, 6]);
        let raw5 = tokens.iter().filter(|&&t| t == 5).count();
        let raw6 = tokens.iter().filter(|&&t| t == 6).count();
        assert!(raw5 > raw6);

        let m = Ngram::count(&tokens, 8, 2).unwrap();
        // With no context the bigram model falls back on order 1, which
        // prefers the token seen in more contexts.
        let p = m.probs(&[]);
        assert!(p[6] > p[5], "p(6) = {} vs p(5) = {}", p[6], p[5]);
        // An unseen context (7 never occurs) leads to the same order 1.
        assert_eq!(m.probs(&[7]), p);
    }

    #[test]
    fn a_unigram_model_is_discounted_frequencies_plus_uniform() {
        // n = 1: raw counts at the top, no context. 0 ×3, 1 ×1 → D = 1/1
        // (n1 = 1, n2 = 0), so p(w) = (c − 1)/4 + 1 · 2/4 · 1/3.
        let m = Ngram::count(&[0, 0, 1, 0], 3, 1).unwrap();
        assert_eq!(m.discount(1), 1.0);
        let p = m.probs(&[2, 1]); // context is ignored at n = 1
        let expect = [2.0 / 4.0 + 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];
        for (a, b) in p.iter().zip(expect) {
            assert!((a - b).abs() < 1e-12, "{p:?}");
        }
    }

    #[test]
    fn longer_contexts_fit_the_training_text_better() {
        let tokens = text(3000, 11, 5);
        let mut last = f64::INFINITY;
        for order in 1..=4 {
            let m = Ngram::count(&tokens, 11, order).unwrap();
            let nll = mean_nll(&m, &tokens);
            assert!(nll < last, "n={order}: {nll} not below {last}");
            last = nll;
        }
    }

    #[test]
    fn forward_is_ln_p_and_reads_only_the_past() {
        let tokens = text(300, 6, 9);
        let m = Ngram::count(&tokens, 6, 3).unwrap();
        let dev = Device::Cpu;
        let a = ids(&[&[1, 2, 3, 4]], &dev).unwrap();
        let b = ids(&[&[1, 2, 3, 0]], &dev).unwrap();
        let la: Vec<Vec<f32>> = m
            .forward(&a, Mode::Eval)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2()
            .unwrap();
        let lb: Vec<Vec<f32>> = m
            .forward(&b, Mode::Eval)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec2()
            .unwrap();
        assert_eq!(la.len(), 4);
        assert_eq!(la[0].len(), 6);
        // Changing token 3 changes nothing before position 3.
        assert_eq!(la[..3], lb[..3]);
        // Position 2 is P(· | 2 3), as logits.
        let p = m.probs(&[2, 3]);
        for (x, y) in la[2].iter().zip(&p) {
            assert!((*x as f64 - y.ln()).abs() < 1e-6);
        }
    }

    #[test]
    fn rows_round_trip_and_bad_rows_are_refused() {
        let tokens = text(500, 9, 2);
        let m = Ngram::count(&tokens, 9, 3).unwrap();
        let (grams, counts) = m.to_rows();
        let back = Ngram::from_rows(9, 3, &grams, &counts).unwrap();
        assert_eq!(back.to_rows(), (grams.clone(), counts.clone()));
        assert_eq!(back.probs(&[1, 2]), m.probs(&[1, 2]));

        assert!(Ngram::from_rows(9, 3, &grams[1..], &counts).is_err()); // length
        let mut big = grams.clone();
        big[0] = 9;
        assert!(Ngram::from_rows(9, 3, &big, &counts).is_err()); // token ≥ V
        let mut zero = counts.clone();
        zero[0] = 0;
        assert!(Ngram::from_rows(9, 3, &grams, &zero).is_err()); // count 0
        let twice = [&grams[..3], &grams[..3]].concat();
        assert!(Ngram::from_rows(9, 3, &twice, &[1, 1]).is_err()); // duplicate
    }

    #[test]
    fn the_order_must_fit_the_keys() {
        assert!(Ngram::count(&[0, 1], 1156, 6).is_ok());
        assert!(Ngram::count(&[0, 1], 1156, 7).is_err());
        assert!(Ngram::count(&[0, 1], 1156, 0).is_err());
    }
}
