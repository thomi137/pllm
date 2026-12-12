// Trains the transformer on the German corpus with the M1 merge table.
//
//   cargo run --release -p pllm-model --example train_transformer -- [steps]
//
// Arguments: [steps=3000] [corpus] [merge table]
//
// Built to be compared with train_bigram (val 4.58). Kept identical on
// purpose: tokenizer, the 90/10 positional split, batch [32, 64], batch
// seed 1234, and the loop structure, including where the loss estimates
// draw from the same rng. If any of these differs, the two numbers are not
// comparable.
//
// What differs, unavoidably: the model, and the learning rate. 0.05 was
// right for a lookup table; a transformer needs something like 1e-3.
use candle_core::Device;
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use pllm_model::data::{BatchShape, Dataset, Rng, Split, uniform_baseline, unigram_baseline};
use pllm_model::train::learning_rate;
use pllm_model::{Config, Gpt, LanguageModel, Mode, estimate_loss, load_corpus};

/// Peak learning rate.
const LR: f64 = 1e-3;
/// 0 = no warmup. Switch on only if the loss jumps in the first steps.
const WARMUP_STEPS: usize = 0;

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).map_or(3000, |s| s.parse().expect("steps"));
    let corpus_path = args
        .get(2)
        .map_or("data/deu_news_2025_100K-sentences.txt", |s| s.as_str());
    let merges_path = args.get(3).map_or("out/bpe-de.txt", |s| s.as_str());

    let device = Device::Cpu;
    let shape = BatchShape {
        batch: 32,
        block: 64,
    }; // [B, T] = [32, 64], as in M3

    let (tokens, bpe) = load_corpus(corpus_path, merges_path)?;
    let vocab = bpe.vocab_size();
    println!("corpus : {corpus_path}");
    println!("tokens : {}", tokens.len());
    println!("vocab  : {vocab}");

    let data = Dataset::new(tokens, vocab, 0.1);
    println!("train  : {} tokens", data.train.len());
    println!("val    : {} tokens\n", data.val.len());

    let uniform = uniform_baseline(vocab);
    let unigram = unigram_baseline(&data.train, vocab);
    println!("baseline uniform : {uniform:.4}  (ln {vocab})");
    println!("baseline unigram : {unigram:.4}");
    println!("bigram (M3)      : 4.58 val\n");

    // block_size = T. With the default 128 but training windows of 64,
    // position rows 64..127 would never be trained, and generate would
    // still feed them.
    let cfg = Config {
        block_size: shape.block,
        ..Config::small(vocab)
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &device);
    let model = Gpt::new(&cfg, vb)?;
    let params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    println!("{cfg:?}");
    println!("parameters : {params}\n");

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: learning_rate(0, LR, WARMUP_STEPS),
            ..Default::default()
        },
    )?;
    let mut rng = Rng::new(1234);

    // Time only the training steps, not the loss estimates in between: the
    // per-step number is what decides how long a full run takes.
    let mut train_time = std::time::Duration::ZERO;
    let t0 = std::time::Instant::now();
    for step in 0..=steps {
        let ts = std::time::Instant::now();
        opt.set_learning_rate(learning_rate(step, LR, WARMUP_STEPS));
        let (x, y) = data.batch(Split::Train, shape, &mut rng, &device)?;
        let loss = model.loss(&x, &y, Mode::Train)?;
        opt.backward_step(&loss)?;
        train_time += ts.elapsed();

        if step % 500 == 0 {
            let train = estimate_loss(&model, &data, Split::Train, 20, shape, &mut rng, &device)?;
            let val = estimate_loss(&model, &data, Split::Val, 20, shape, &mut rng, &device)?;
            println!(
                "step {step:>5}  train {train:.4}  val {val:.4}  ({:.2} s/step)",
                train_time.as_secs_f64() / (step + 1) as f64
            );
        }
    }
    let per_step = train_time.as_secs_f64() / (steps + 1) as f64;
    println!(
        "\ntraining: {:.1}s total, {per_step:.3} s/step over {} steps",
        t0.elapsed().as_secs_f32(),
        steps + 1
    );
    println!(
        "projected for 3000 steps: {:.0} min",
        per_step * 3000.0 / 60.0
    );

    let prompt = bpe.encode("Der");
    for temperature in [0.5, 1.0, 1.4] {
        let ids = model.generate(&prompt, 120, temperature, &mut rng, &device)?;
        println!(
            "\ntemperature {temperature}:\n  {}",
            bpe.decode(&ids).replace('\n', " ")
        );
    }

    Ok(())
}
