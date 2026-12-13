// The toy task from `gpt_learns_what_a_bigram_cannot`, run many times, to
// see the *distribution* of outcomes rather than one draw.
//
//   cargo run --release -p pllm-model --example toy_context -- [lr] [init] [runs] [steps]
//
// Arguments: [lr=0.03] [init=mixed|gpt2] [runs=20] [steps=600]
//
// The corpus repeats 0 1 0 2. A bigram cannot tell which of 1 or 2 follows a
// 0 (floor 0.5·ln 2 = 0.347); a model using the token before the 0 can
// (floor 0.058, from windows that start on a 0). Each run builds a fresh
// model (candle's init is not seeded) and trains it on the same batches.
//
// Prints the val losses sorted, the median, and how many runs end below
// the test's bound 0.25 and below the bigram floor.
use candle_core::{DType, Device};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use pllm_model::data::{BatchShape, Dataset, Rng, Split};
use pllm_model::{Config, Gpt, LanguageModel, Mode, WeightInit, estimate_loss};

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let lr: f64 = args.get(1).map_or(0.03, |s| s.parse().expect("lr"));
    let init = match args.get(2).map_or("mixed", |s| s.as_str()) {
        "gpt2" => WeightInit::Gpt2,
        "mixed" => Gpt::DEFAULT_INIT,
        other => panic!("init: `mixed` or `gpt2`, not {other}"),
    };
    let runs: usize = args.get(3).map_or(20, |s| s.parse().expect("runs"));
    let steps: usize = args.get(4).map_or(600, |s| s.parse().expect("steps"));

    // The test's config: C = 16 over 4 heads, 2 layers, T = 6.
    let cfg = Config {
        vocab_size: 3,
        block_size: 6,
        n_embd: 16,
        n_head: 4,
        n_layer: 2,
        dropout: 0.0,
    };
    let tokens: Vec<u32> = (0..4000).map(|i| [0, 1, 0, 2][i % 4]).collect();
    let data = Dataset::new(tokens, cfg.vocab_size, 0.1);
    let shape = BatchShape {
        batch: 16,
        block: 6,
    }; // [B, T]
    let device = Device::Cpu;

    let mut vals = Vec::with_capacity(runs);
    for _ in 0..runs {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = Gpt::with_init(&cfg, init, vb)?;
        let mut opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr,
                ..Default::default()
            },
        )?;
        let mut rng = Rng::new(3);
        for _ in 0..steps {
            let (x, y) = data.batch(Split::Train, shape, &mut rng, &device)?;
            let loss = model.loss(&x, &y, Mode::Train)?;
            opt.backward_step(&loss)?;
        }
        vals.push(estimate_loss(
            &model,
            &data,
            Split::Val,
            10,
            shape,
            &mut rng,
            &device,
        )?);
    }

    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = (vals[(runs - 1) / 2] + vals[runs / 2]) / 2.0;
    let below_bound = vals.iter().filter(|&&v| v < 0.25).count();
    let below_bigram = vals.iter().filter(|&&v| v < 0.5 * 2f64.ln()).count();
    let list: Vec<String> = vals.iter().map(|v| format!("{v:.3}")).collect();
    println!("lr {lr}, {init:?}, {steps} steps, {runs} runs");
    println!("  val    : {}", list.join(" "));
    println!(
        "  median {median:.3}, < 0.25: {below_bound}/{runs}, < bigram floor 0.347: {below_bigram}/{runs}"
    );
    Ok(())
}
