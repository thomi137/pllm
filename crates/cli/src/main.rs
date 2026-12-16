//! `pllm`: the three verbs over `tokenizer` and `model`.
//!
//! Thin by rule (CLAUDE.md): every subcommand reads its flags into a struct,
//! calls one function below, and prints what comes back. If an `if` here
//! starts deciding something, the function it decides for is missing in
//! `model` or `tokenizer`.
//!
//!   pllm tokenize data/corpus.txt --merges 900 --out out/bpe-de.txt
//!   pllm train data/corpus.txt --merges-file out/bpe-de.txt --out ckpt
//!   pllm generate --checkpoint ckpt/best --prompt "Der"

use std::error::Error;
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use pllm_model::{
    Checkpointer, Config, Dataset, Device, RunLog, Sampling, TrainSettings, VAL_FRACTION,
    checkpoint, generate_text, load_corpus, new_gpt, train,
};
use pllm_tokenizer::{Bpe, clean};

#[derive(Parser)]
#[command(name = "pllm", about = "A GPT-style language model, from scratch")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train a BPE merge table on a corpus, write it, print stats.
    Tokenize {
        /// Leipzig corpus file: one sentence per line, after an id and a tab.
        corpus: PathBuf,
        /// Merges to learn. Vocab = 256 + merges.
        #[arg(long, default_value_t = 900)]
        merges: u32,
        /// Where to write the merge table.
        #[arg(long, default_value = "out/bpe-de.txt")]
        out: PathBuf,
    },
    /// Train the transformer, writing checkpoints as it goes.
    ///
    /// Writes OUT/last at every evaluation and OUT/best at every new
    /// val minimum. There is no Ctrl-C handler:
    /// an interrupt loses at most the steps since the last evaluation.
    Train {
        /// Leipzig corpus file.
        corpus: PathBuf,
        /// Merge table from `pllm tokenize`.
        #[arg(long, default_value = "out/bpe-de.txt")]
        merges_file: PathBuf,
        /// Checkpoint directory.
        #[arg(long, default_value = "ckpt")]
        out: PathBuf,
        /// Also write every evaluation to this CSV file (step,train,val,secs_per_step).
        #[arg(long)]
        log: Option<PathBuf>,
        #[arg(long, default_value_t = TrainSettings::default().steps)]
        steps: usize,
        #[arg(long, default_value_t = TrainSettings::default().lr)]
        lr: f64,
        #[arg(long, default_value_t = TrainSettings::default().warmup_steps)]
        warmup: usize,
        #[arg(long, default_value_t = TrainSettings::default().eval_every)]
        eval_every: usize,
        #[arg(long, default_value_t = TrainSettings::default().batch)]
        batch: usize,
        #[arg(long, default_value_t = TrainSettings::default().seed)]
        seed: u64,
        /// T: context length, and rows of the position table.
        #[arg(long, default_value_t = 64)]
        block: usize,
        /// C: width of the residual stream.
        #[arg(long, default_value_t = 256)]
        n_embd: usize,
        #[arg(long, default_value_t = 4)]
        n_head: usize,
        /// Transformer blocks. 0 is the factorised-bigram ablation.
        #[arg(long, default_value_t = 4)]
        n_layer: usize,
        #[arg(long, default_value_t = 0.0)]
        dropout: f32,
    },
    /// Load a checkpoint and continue a prompt.
    ///
    /// The model's shape comes from the checkpoint, never from flags.
    Generate {
        /// A checkpoint directory, e.g. ckpt/best.
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value = "Der")]
        prompt: String,
        /// Tokens to sample after the prompt.
        #[arg(long, default_value_t = 200)]
        tokens: usize,
        /// Divides the logits before the softmax. 0 = greedy (always the
        /// most probable token).
        #[arg(long, default_value_t = 0.8)]
        temperature: f64,
        /// Keep only the k most probable tokens before drawing.
        #[arg(long)]
        top_k: Option<usize>,
        /// Keep the smallest set of most probable tokens whose mass reaches p.
        #[arg(long)]
        top_p: Option<f64>,
        #[arg(long, default_value_t = 1234)]
        seed: u64,
    },
}

fn main() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Tokenize {
            corpus,
            merges,
            out,
        } => tokenize(&corpus, merges, &out),
        Command::Train {
            corpus,
            merges_file,
            out,
            log,
            steps,
            lr,
            warmup,
            eval_every,
            batch,
            seed,
            block,
            n_embd,
            n_head,
            n_layer,
            dropout,
        } => {
            let settings = TrainSettings {
                steps,
                lr,
                warmup_steps: warmup,
                eval_every,
                batch,
                seed,
                ..TrainSettings::default()
            };
            let shape = Shape {
                block,
                n_embd,
                n_head,
                n_layer,
                dropout,
            };
            run_training(
                &corpus,
                &merges_file,
                &out,
                log.as_deref(),
                &settings,
                &shape,
            )
        }
        Command::Generate {
            checkpoint,
            prompt,
            tokens,
            temperature,
            top_k,
            top_p,
            seed,
        } => {
            let sampling = Sampling {
                temperature,
                top_k,
                top_p,
            };
            let device = Device::Cpu;
            let ckpt = checkpoint::load(&checkpoint, &device)?;
            let m = ckpt.meta;
            eprintln!(
                "{}: step {}, val {:.4}",
                checkpoint.display(),
                m.step,
                m.losses.val
            );
            let text = generate_text(&ckpt, &prompt, tokens, &sampling, seed, &device)?;
            println!("{text}");
            Ok(())
        }
    }
}

fn tokenize(corpus: &Path, merges: u32, out: &Path) -> Result<(), Box<dyn Error>> {
    let raw = read(corpus)?;
    let spinner = ProgressBar::new_spinner().with_message(format!("learning {merges} merges"));
    spinner.enable_steady_tick(std::time::Duration::from_millis(120));
    let bpe = Bpe::from_corpus(&raw, merges, false);
    spinner.finish_and_clear();

    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(out, bpe.to_string_repr())?;

    println!("written     : {}", out.display());
    println!("vocab       : {}", bpe.vocab_size());
    println!("bytes/token : {:.2}", bpe.bytes_per_token(&clean(&raw)));
    println!("longest tokens:");
    for (id, text) in bpe.longest_tokens(10) {
        println!("  {id:>6}  {text:?}");
    }
    Ok(())
}

/// The architecture flags, before the vocab size is known.
struct Shape {
    block: usize,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    dropout: f32,
}

fn run_training(
    corpus: &Path,
    merges_file: &Path,
    out: &Path,
    log: Option<&Path>,
    settings: &TrainSettings,
    shape: &Shape,
) -> Result<(), Box<dyn Error>> {
    let device = Device::Cpu;
    let (tokens, bpe) = load_corpus(corpus, merges_file)?;
    let cfg = Config {
        vocab_size: bpe.vocab_size(),
        block_size: shape.block,
        n_embd: shape.n_embd,
        n_head: shape.n_head,
        n_layer: shape.n_layer,
        dropout: shape.dropout,
    };
    let (model, varmap) = new_gpt(&cfg, &device)?;
    let data = Dataset::new(tokens, cfg.vocab_size, VAL_FRACTION);
    let params: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    println!("{cfg:?}");
    println!(
        "{params} parameters, {} train / {} val tokens",
        data.train.len(),
        data.val.len()
    );

    let bar = ProgressBar::new(settings.steps as u64 + 1).with_style(ProgressStyle::with_template(
        "{bar:40} {pos}/{len} {msg} eta {eta}",
    )?);
    let mut checkpointer = Checkpointer::new(out, &bpe);
    let mut run_log = RunLog::create(log)?;
    train(&model, &varmap, &data, settings, &device, |report| {
        bar.set_position(report.step as u64 + 1);
        bar.set_message(format!("{:.2} s/step", report.secs_per_step));
        if let Some(l) = report.losses {
            // suspend, not bar.println: println is dropped when the bar is
            // hidden (output piped to a log), and the losses must survive.
            bar.suspend(|| {
                println!(
                    "step {:>5}  train {:.4}  val {:.4}",
                    report.step, l.train, l.val
                )
            });
        }
        checkpointer.record(report, &cfg, &varmap)?;
        run_log.record(report)?;
        Ok(ControlFlow::Continue(()))
    })?;
    bar.finish();
    println!("checkpoints: {0}/last, {0}/best", out.display());
    Ok(())
}

fn read(path: &Path) -> Result<String, Box<dyn Error>> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()).into())
}
