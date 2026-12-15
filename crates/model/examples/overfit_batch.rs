// Diagnostic: train on one single batch until the model memorises it.
//
//   cargo run --release -p pllm-model --example overfit_batch -- [steps] [lr]
//
// Arguments: [steps=200] [lr=1e-3] [corpus] [merge table]
//
// 2048 positions against ~1.1M parameters: a working model must drive the
// loss towards 0. If it stalls at 2 or 3, there is a bug, and no learning
// rate will fix it. If it passes, the model *can* learn, and a poor result
// on the full corpus is about how fast it learns, not whether.
//
// Same config as train_transformer: dropout and warmup off, since either
// would keep the loss from reaching 0.
use candle_core::Device;
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use pllm_model::data::{BatchShape, Dataset, Rng, Split};
use pllm_model::{Config, Gpt, LanguageModel, Mode, load_corpus};

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).map_or(200, |s| s.parse().expect("steps"));
    let lr: f64 = args.get(2).map_or(1e-3, |s| s.parse().expect("lr"));
    let corpus_path = args
        .get(3)
        .map_or("data/deu-ch_newscrawl_2012_1M-sentences.txt", |s| {
            s.as_str()
        });
    let merges_path = args.get(4).map_or("out/bpe-de.txt", |s| s.as_str());

    let device = Device::Cpu;
    let shape = BatchShape {
        batch: 32,
        block: 64,
    }; // [B, T] = [32, 64]: 2048 positions

    let (tokens, bpe) = load_corpus(corpus_path, merges_path)?;
    let vocab = bpe.vocab_size();
    let data = Dataset::new(tokens, vocab, 0.1);

    // One batch, drawn once, reused every step.
    let (x, y) = data.batch(Split::Train, shape, &mut Rng::new(1234), &device)?;

    let cfg = Config {
        block_size: shape.block,
        ..Config::small(vocab)
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &device);
    let model = Gpt::new(&cfg, vb)?;
    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr,
            ..Default::default()
        },
    )?;

    println!(
        "one batch [32, 64], lr {lr}, {steps} steps, ln V = {:.4}",
        (vocab as f64).ln()
    );
    for step in 0..=steps {
        let loss = model.loss(&x, &y, Mode::Train)?;
        if step % 20 == 0 {
            println!("step {step:>4}  loss {:.4}", loss.to_scalar::<f32>()?);
        }
        opt.backward_step(&loss)?;
    }
    Ok(())
}
