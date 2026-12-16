// M6 experiments E1 and E2: what the sampler does to one trained model.
//
//   cargo run --release -p pllm-model --example sampler_experiments -- \
//       <checkpoint dir> <corpus> <output dir>
//
// Writes into the output dir:
//
//   temperature.csv  E1a  val loss of softmax(logits / tau), tau 0.3 .. 2.0
//   repetition.csv   E1b  share of repeated 4-grams in sampled text, per
//                         sampler, and the same number on real val text
//   nucleus.csv      E2   how many tokens the top-p = 0.9 nucleus holds, as
//                         a histogram over val positions
//   samples.txt           one continuation of "Der" per sampler
//
// Nothing here trains: the checkpoint is fixed, only the sampler moves.
// Every random choice (val windows, prompts, draws) comes from data::Rng,
// so a rerun on the same checkpoint gives the same numbers.
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use candle_core::{Device, IndexOp};
use candle_nn::ops::softmax_last_dim;
use pllm_model::checkpoint;
use pllm_model::data::{BatchShape, Dataset, Rng, Split, VAL_FRACTION};
use pllm_model::metrics::{repeated_ngram_fraction, temperature_losses};
use pllm_model::sampling::nucleus_len;
use pllm_model::{LanguageModel, Mode, Sampling, load_corpus};

/// Val batches for the loss curve and the nucleus histogram: 50 x 32
/// windows of T tokens, about 100k predictions.
const BATCHES: usize = 50;
/// Prompts per sampler for the repetition measure, each continued by
/// SAMPLE_LEN tokens.
const PROMPTS: usize = 40;
const PROMPT_LEN: usize = 8;
const SAMPLE_LEN: usize = 200;
const NGRAM: usize = 4;

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ckpt_dir = Path::new(args.get(1).map_or("out/m6/ckpt/depth-L4-a/best", |s| s));
    let corpus = args
        .get(2)
        .map_or("data/deu_news_2025_100K-sentences.txt", |s| s);
    let out = Path::new(args.get(3).map_or("out/m6/sampler", |s| s));
    fs::create_dir_all(out).map_err(candle_core::Error::wrap)?;

    let device = Device::Cpu;
    let ckpt = checkpoint::load(ckpt_dir, &device)?;
    let model = &ckpt.model;
    println!(
        "{}: step {}, val {:.4}",
        ckpt_dir.display(),
        ckpt.meta.step,
        ckpt.meta.losses.val
    );

    // The checkpoint's own merge table, so the ids mean what the model learned.
    let (tokens, _) = load_corpus(corpus, ckpt_dir.join("merges.txt"))?;
    let data = Dataset::new(tokens, ckpt.bpe.vocab_size(), VAL_FRACTION);
    let shape = BatchShape {
        batch: 32,
        block: model.block_size(),
    }; // [B, T]
    let mut rng = Rng::new(6);
    let mut batches = Vec::with_capacity(BATCHES);
    for _ in 0..BATCHES {
        batches.push(data.batch(Split::Val, shape, &mut rng, &device)?);
    }

    // E1a: the loss as a function of temperature, on the same batches.
    let temps: Vec<f64> = (6..=40).map(|i| i as f64 * 0.05).collect(); // 0.30 .. 2.00
    let losses = temperature_losses(model, &batches, &temps)?;
    let mut csv = String::from("temperature,val_loss\n");
    for (t, l) in temps.iter().zip(&losses) {
        writeln!(csv, "{t:.2},{l}").unwrap();
    }
    write(out, "temperature.csv", &csv)?;
    let (best_i, _) = losses
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    println!(
        "E1a: loss at tau 1 = {:.4}, minimum {:.4} at tau {:.2}",
        losses[14], losses[best_i], temps[best_i]
    );

    // E1b: looping. Every sampler continues the same PROMPTS val prompts.
    let mut prompts = Vec::with_capacity(PROMPTS);
    for _ in 0..PROMPTS {
        let start = rng.below(data.val.len() - PROMPT_LEN - SAMPLE_LEN);
        prompts.push(start);
    }
    let samplers: Vec<(String, Sampling)> = vec![
        ("greedy".into(), Sampling::greedy()),
        ("tau 0.25".into(), Sampling::with_temperature(0.25)),
        ("tau 0.5".into(), Sampling::with_temperature(0.5)),
        ("tau 0.75".into(), Sampling::with_temperature(0.75)),
        ("tau 1.0".into(), Sampling::default()),
        ("tau 1.25".into(), Sampling::with_temperature(1.25)),
        ("tau 1.5".into(), Sampling::with_temperature(1.5)),
        (
            "top-k 40".into(),
            Sampling {
                top_k: Some(40),
                ..Sampling::default()
            },
        ),
        (
            "top-p 0.9".into(),
            Sampling {
                top_p: Some(0.9),
                ..Sampling::default()
            },
        ),
    ];
    let mut csv = String::from("sampler,repeated_4grams\n");
    // The bar every sampler is read against: real text of the same length.
    let mut real = 0.0;
    for &start in &prompts {
        let text = &data.val[start + PROMPT_LEN..start + PROMPT_LEN + SAMPLE_LEN];
        real += repeated_ngram_fraction(text, NGRAM);
    }
    real /= PROMPTS as f64;
    writeln!(csv, "real text,{real}").unwrap();
    println!("E1b: real text {real:.3}");
    for (name, s) in &samplers {
        let mut total = 0.0;
        let mut draw = Rng::new(1234);
        for &start in &prompts {
            let prompt = &data.val[start..start + PROMPT_LEN];
            let ids = model.generate(prompt, SAMPLE_LEN, s, &mut draw, &device)?;
            total += repeated_ngram_fraction(&ids[PROMPT_LEN..], NGRAM);
        }
        let mean = total / PROMPTS as f64;
        writeln!(csv, "{name},{mean}").unwrap();
        println!("     {name:<10} {mean:.3}");
    }
    write(out, "repetition.csv", &csv)?;

    // E2: nucleus sizes at p = 0.9, tau = 1, over every val position.
    // Bins by powers of two: 1, 2, 3-4, 5-8, ..., 513-1024, 1025+.
    let mut bins = [0usize; 12];
    let mut within_40 = 0usize;
    let mut positions = 0usize;
    for (x, _) in &batches {
        let logits = model.forward(x, Mode::Eval)?; // [B, T, V]
        let probs = softmax_last_dim(&logits)?; // [B, T, V]
        let (b, t, _) = probs.dims3()?;
        for i in 0..b {
            let rows: Vec<Vec<f32>> = probs.i(i)?.to_vec2()?; // [T][V]
            for row in rows.iter().take(t) {
                let n = nucleus_len(row, 0.9);
                bins[bin_of(n)] += 1;
                within_40 += (n <= 40) as usize;
                positions += 1;
            }
        }
    }
    let mut csv = String::from("from,to,positions\n");
    for (i, &count) in bins.iter().enumerate() {
        let (from, to) = bin_range(i);
        writeln!(csv, "{from},{to},{count}").unwrap();
    }
    write(out, "nucleus.csv", &csv)?;
    println!(
        "E2: {positions} positions, nucleus <= 40 tokens at {:.1}%",
        100.0 * within_40 as f64 / positions as f64
    );

    // One continuation of "Der" per sampler, for reading.
    let mut text = String::new();
    let prompt = ckpt.bpe.encode("Der");
    for (name, s) in &samplers {
        let ids = model.generate(&prompt, 120, s, &mut Rng::new(1234), &device)?;
        writeln!(
            text,
            "## {name}\n{}\n",
            ckpt.bpe.decode(&ids).replace('\n', " ")
        )
        .unwrap();
    }
    write(out, "samples.txt", &text)?;
    Ok(())
}

/// Bin 0 holds 1, bin k (k >= 1) holds 2^(k-1)+1 ..= 2^k, the last bin
/// everything above 1024.
fn bin_of(n: usize) -> usize {
    let mut k = 0;
    while (1usize << k) < n && k < 11 {
        k += 1;
    }
    k
}

fn bin_range(k: usize) -> (usize, String) {
    match k {
        0 => (1, "1".into()),
        11 => (1025, "".into()),
        _ => ((1 << (k - 1)) + 1, (1usize << k).to_string()),
    }
}

fn write(dir: &Path, name: &str, text: &str) -> candle_core::Result<()> {
    let path = dir.join(name);
    fs::write(&path, text).map_err(candle_core::Error::wrap)?;
    println!("written: {}", path.display());
    Ok(())
}
