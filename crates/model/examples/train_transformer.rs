// Trains the transformer on the German corpus with the M1 merge table.
//
//   cargo run --release -p pllm-model --example train_transformer -- [steps]
//
// Arguments: [steps=3000] [lr=1e-3] [eval_every=500] [n_layer=4]
//            [n_embd=512] [block=128] [corpus] [merge table]
//
// Built to be compared with train_bigram (val 4.58), but the real M4
// measurement is Delta_blocks: run twice, once at n_layer=0, at the same
// n_embd/block, and compare (history/m4-transformer.md, design.md D7). The
// n_layer=0 path is a rank-n_embd factorised bigram; whatever it cannot
// learn that n_layer=4 can is what the blocks are for.
//
// eval_every, n_embd and block change the loop structure or the model size:
// only the 3000-step default comparison against the bigram is apples to
// apples; sweeps are for experiments, not for that one number.
//
// Defaults sized for the softmax-rank bottleneck, not for speed: C=512
// clears ~44% of V (history/m4-transformer.md's C=256 batch found 256 at
// 20% still short), and T=128 is twice M3's window so attention has
// something to do. Both make this slow on a laptop CPU (hours, not
// minutes) -- drop n_embd back to 128 for a quick check.
//
// Weight init (design.md D7): Kaiming everywhere, ReZero zeroes every
// block at the start, so there is no init knob left to pass here. Not
// reproducible either way: candle cannot seed its CPU RNG.
use candle_core::Device;
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use pllm_model::data::{BatchShape, Dataset, Rng, Split, uniform_baseline, unigram_baseline};
use pllm_model::train::learning_rate;
use pllm_model::{Config, Gpt, LanguageModel, Mode, estimate_loss, load_corpus};

/// 0 = no warmup. Switch on only if the loss jumps in the first steps.
const WARMUP_STEPS: usize = 0;

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).map_or(3000, |s| s.parse().expect("steps"));
    let lr: f64 = args.get(2).map_or(1e-3, |s| s.parse().expect("lr"));
    let eval_every: usize = args.get(3).map_or(500, |s| s.parse().expect("eval_every"));
    let n_layer: usize = args.get(4).map_or(4, |s| s.parse().expect("n_layer"));
    let n_embd: usize = args.get(5).map_or(512, |s| s.parse().expect("n_embd"));
    let block: usize = args.get(6).map_or(128, |s| s.parse().expect("block"));
    let corpus_path = args
        .get(7)
        .map_or("data/deu-ch_newscrawl_2012_1M-sentences.txt", |s| s.as_str());
    let merges_path = args.get(8).map_or("out/bpe-de.txt", |s| s.as_str());

    let device = Device::Cpu;
    let shape = BatchShape { batch: 32, block }; // [B, T]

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

    // block_size = T: the position table must have exactly as many rows as
    // the training windows are long, or rows past it never get trained and
    // generate would still feed them.
    let cfg = Config {
        block_size: shape.block,
        n_layer,
        n_embd,
        ..Config::small(vocab)
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &device);
    let model = Gpt::new(&cfg, vb)?;
    let params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    println!("{cfg:?}");
    println!("lr {lr}, warmup {WARMUP_STEPS}");
    println!("parameters : {params}\n");

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: learning_rate(0, lr, WARMUP_STEPS),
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
        opt.set_learning_rate(learning_rate(step, lr, WARMUP_STEPS));
        let (x, y) = data.batch(Split::Train, shape, &mut rng, &device)?;
        let loss = model.loss(&x, &y, Mode::Train)?;
        opt.backward_step(&loss)?;
        train_time += ts.elapsed();

        if step % eval_every == 0 {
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
