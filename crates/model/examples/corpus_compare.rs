// M6 experiment E4: one language against another, in units that survive a
// change of tokenizer.
//
//   cargo run --release -p pllm-model --example corpus_compare -- \
//       <label> <corpus> <checkpoint dir> [<checkpoint dir> ...]
//
// Prints one CSV row per checkpoint (header first):
//
//   label,checkpoint,val_bytes,val_tokens,val_words,bytes_per_token,
//   tokens_per_word,val_loss,bits_per_byte,unigram_bits_per_byte
//
// Every checkpoint must have been trained on <corpus>; its own merges.txt
// tokenizes it. The val loss is re-estimated here over 100 batches with a
// fixed seed, rather than read from the training log (20 batches), so the
// two languages are measured with the same, smaller noise.
//
// Why bits per byte: a loss in nats per token depends on how long the
// tokens are. German and English get different merge tables from the same
// recipe, so their per-token losses measure different things. Per byte of
// UTF-8 text they measure the same one (metrics::bits_per_byte).
use std::path::Path;

use candle_core::Device;
use pllm_model::checkpoint;
use pllm_model::data::{BatchShape, Dataset, Rng, Split, VAL_FRACTION, unigram_baseline};
use pllm_model::metrics::bits_per_byte;
use pllm_model::{LanguageModel, estimate_loss, load_corpus};

const BATCHES: usize = 100;

fn main() -> candle_core::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: corpus_compare <label> <corpus> <checkpoint dir>...");
        std::process::exit(2);
    }
    let label = &args[1];
    let corpus = &args[2];
    let device = Device::Cpu;

    println!(
        "label,checkpoint,val_bytes,val_tokens,val_words,bytes_per_token,tokens_per_word,\
         val_loss,bits_per_byte,unigram_bits_per_byte"
    );
    for dir in &args[3..] {
        let dir = Path::new(dir);
        let ckpt = checkpoint::load(dir, &device)?;
        let (tokens, bpe) = load_corpus(corpus, dir.join("merges.txt"))?;
        let data = Dataset::new(tokens, bpe.vocab_size(), VAL_FRACTION);

        // The val split as text: the same bytes the val tokens stand for.
        let text = bpe.decode(&data.val);
        let bytes = text.len();
        let words = text.split_whitespace().count();
        let n = data.val.len();

        let shape = BatchShape {
            batch: 32,
            block: ckpt.model.block_size(),
        }; // [B, T]
        let mut rng = Rng::new(4);
        let loss = estimate_loss(
            &ckpt.model,
            &data,
            Split::Val,
            BATCHES,
            shape,
            &mut rng,
            &device,
        )?;
        // The unigram bar in the same unit: what knowing only token
        // frequencies costs per byte under this tokenizer.
        let unigram = unigram_baseline(&data.train, bpe.vocab_size());

        println!(
            "{label},{},{bytes},{n},{words},{:.4},{:.4},{loss:.4},{:.4},{:.4}",
            dir.display(),
            bytes as f64 / n as f64,
            n as f64 / words as f64,
            bits_per_byte(loss, n, bytes),
            bits_per_byte(unigram, n, bytes),
        );
    }
    Ok(())
}
