// Times our AdamW (model::optim) against candle's, at the M4 model's size.
//
//   cargo run --release -p pllm-model --example adamw_bench -- [reps=50]
//
// Only the update is timed: the gradients are computed once from one batch,
// and each optimiser is fed its gradients `reps` times. Each has its own
// copy of the model (same shapes, same batch), so neither sees the other's
// updates.
//
// Correctness is not measured here but in optim.rs
// (`matches_candle_bit_for_bit`): the two compute the same numbers. This
// measures only what our version costs.
use candle_core::{DType, Device, Tensor};
use candle_nn::{Optimizer, ParamsAdamW, VarBuilder, VarMap};
use pllm_model::optim::{AdamW, AdamWParams};
use pllm_model::{Config, Gpt, LanguageModel, Mode};

fn main() -> candle_core::Result<()> {
    let reps: usize = std::env::args()
        .nth(1)
        .map_or(50, |s| s.parse().expect("reps"));
    let dev = Device::Cpu;
    // The M4 model that beat the bigram: V 1156, C 256, T 64, 4 blocks.
    let cfg = Config {
        vocab_size: 1156,
        block_size: 64,
        n_embd: 256,
        n_head: 4,
        n_layer: 4,
        dropout: 0.0,
    };

    let ours_vars = VarMap::new();
    let model = Gpt::new(&cfg, VarBuilder::from_varmap(&ours_vars, DType::F32, &dev))?;
    let theirs_vars = VarMap::new();
    let twin = Gpt::new(
        &cfg,
        VarBuilder::from_varmap(&theirs_vars, DType::F32, &dev),
    )?;
    let params: usize = ours_vars.all_vars().iter().map(|v| v.elem_count()).sum();

    // One batch of random tokens, [32, 64]; its gradients drive every update.
    let x = Tensor::rand(0f32, cfg.vocab_size as f32, (32, 64), &dev)?.to_dtype(DType::U32)?;
    let y = Tensor::rand(0f32, cfg.vocab_size as f32, (32, 64), &dev)?.to_dtype(DType::U32)?;
    let grads = model.loss(&x, &y, Mode::Train)?.backward()?;

    // A GradStore is keyed by Var, so each optimiser needs gradients of its
    // own model's Vars: the twin is run on the same batch.
    let theirs_grads = twin.loss(&x, &y, Mode::Train)?.backward()?;

    let mut ours = AdamW::new(&ours_vars, AdamWParams::default())?;
    let mut theirs = candle_nn::AdamW::new(theirs_vars.all_vars(), ParamsAdamW::default())?;

    // Warm-up, then timed, alternating rounds so neither gets the colder cache.
    ours.step(&grads)?;
    theirs.step(&theirs_grads)?;
    let mut t_ours = std::time::Duration::ZERO;
    let mut t_theirs = std::time::Duration::ZERO;
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        ours.step(&grads)?;
        t_ours += t0.elapsed();
        let t0 = std::time::Instant::now();
        theirs.step(&theirs_grads)?;
        t_theirs += t0.elapsed();
    }

    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3 / reps as f64;
    println!("{params} parameters, {reps} updates each\n");
    println!("candle AdamW : {:>7.2} ms/update", ms(t_theirs));
    println!("our AdamW    : {:>7.2} ms/update", ms(t_ours));
    println!("ratio        : {:>7.2}x", ms(t_ours) / ms(t_theirs));
    Ok(())
}
