// Trains the bigram model on the German corpus with the M1 merge table.
//
//   cargo run --release -p pllm-model --example train_bigram
//
// Arguments: [steps=3000] [corpus] [merge table] [lr=0.05]
use candle_core::Device;
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use pllm_model::Sampling;
use pllm_model::bigram::new_on_cpu;
use pllm_model::data::{BatchShape, Dataset, Rng, Split, uniform_baseline, unigram_baseline};
use pllm_model::lm::Mode;
use pllm_model::{LanguageModel, estimate_loss, load_corpus};

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).map_or(3000, |s| s.parse().expect("steps"));
    let corpus_path = args
        .get(2)
        .map_or("data/deu_news_2025_100K-sentences.txt", |s| s.as_str());
    let merges_path = args.get(3).map_or("out/bpe-de.txt", |s| s.as_str());
    let lr: f64 = args.get(4).map_or(0.05, |s| s.parse().expect("lr"));

    let device = Device::Cpu;
    let shape = BatchShape {
        batch: 32,
        block: 64,
    }; // [B, T] = [32, 64]

    let (tokens, bpe) = load_corpus(corpus_path, merges_path)?;
    let vocab = bpe.vocab_size();
    println!("corpus : {corpus_path}");
    println!("tokens : {}", tokens.len());
    println!("vocab  : {vocab}");

    let data = Dataset::new(tokens, vocab, 0.1);
    println!("train  : {} tokens", data.train.len());
    println!("val    : {} tokens\n", data.val.len());

    // What the model has to beat, computed before training rather than guessed.
    let uniform = uniform_baseline(vocab);
    let unigram = unigram_baseline(&data.train, vocab);
    println!("baseline uniform : {uniform:.4}  (ln {vocab})");
    println!("baseline unigram : {unigram:.4}\n");

    let (model, varmap) = new_on_cpu(vocab)?;
    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr,
            ..Default::default()
        },
    )?;
    let mut rng = Rng::new(1234);

    let t0 = std::time::Instant::now();
    for step in 0..=steps {
        let (x, y) = data.batch(Split::Train, shape, &mut rng, &device)?;
        let loss = model.loss(&x, &y, Mode::Train)?;
        opt.backward_step(&loss)?;

        if step % 500 == 0 {
            let train = estimate_loss(&model, &data, Split::Train, 20, shape, &mut rng, &device)?;
            let val = estimate_loss(&model, &data, Split::Val, 20, shape, &mut rng, &device)?;
            println!("step {step:>5}  train {train:.4}  val {val:.4}");
        }
    }
    println!("\ntraining: {:.1}s", t0.elapsed().as_secs_f32());

    // Sampling at three temperatures, from the same trained weights.
    let prompt = bpe.encode("Der");
    for temperature in [0.5, 1.0, 1.4] {
        let ids = model.generate(
            &prompt,
            120,
            &Sampling::with_temperature(temperature),
            &mut rng,
            &device,
        )?;
        println!(
            "\ntemperature {temperature}:\n  {}",
            bpe.decode(&ids).replace('\n', " ")
        );
    }

    Ok(())
}
