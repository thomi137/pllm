//! `pllm`: the three verbs over `tokenizer` and `model`.
//!
//! Thin by rule (CLAUDE.md): every subcommand reads its flags into a struct,
//! calls one function below, and prints what comes back. If an `if` here
//! starts deciding something, the function it decides for is missing in
//! `model` or `tokenizer`.
//!
//!   pllm tokenize data/corpus.txt --merges 900 --out out/bpe-de.txt
//!   pllm train data/corpus.txt --merges-file out/bpe-de.txt --out ckpt
//!   pllm train data/train.txt --val-file data/val.txt --out ckpt
//!   pllm train data/corpus.txt --resume ckpt/last --steps 3000
//!   pllm train data/train.txt --val-file data/val.txt --ngram 3 --out out/ngram-3
//!   pllm generate --checkpoint ckpt/best --prompt "Der"

use std::error::Error;
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use pllm_model::{
    Arch, Checkpointer, Device, NgramRun, Run, RunLog, Sampling, TrainSettings, generate_text,
    load_any, metrics::bits_per_byte, train,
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
        /// Text file. Leipzig sentence ids (a number and a tab at the start
        /// of a line) are removed.
        corpus: PathBuf,
        /// Merges to learn. Vocab = 256 + merges.
        #[arg(long, default_value_t = 900)]
        merges: u32,
        /// Where to write the merge table.
        #[arg(long, default_value = "out/bpe-de.txt")]
        out: PathBuf,
    },
    /// Train the transformer, writing checkpoints as it goes, or count an
    /// n-gram model with --ngram.
    ///
    /// Writes OUT/last at every evaluation and OUT/best at every new
    /// val minimum, each with the run's state, so either can be resumed
    /// with --resume. There is no Ctrl-C handler: an interrupt loses at
    /// most the steps since the last evaluation. With --ngram there are no
    /// steps: the model is counted once and written to OUT itself.
    Train {
        /// Text file to train on. With --resume, it must be the corpus the
        /// run was trained on (checked by hash).
        corpus: PathBuf,
        /// Validate on this file and train on the whole corpus. Without it,
        /// the corpus's last 10% is held out. Needed again with --resume.
        #[arg(long)]
        val_file: Option<PathBuf>,
        /// Continue the run saved in this checkpoint directory (e.g.
        /// ckpt/last). Architecture, merge table and settings come from
        /// it; only --steps may change, to extend the run.
        #[arg(long, conflicts_with_all = [
            "merges_file", "lr", "warmup", "eval_every", "batch", "seed",
            "block", "n_embd", "n_head", "n_layer", "dropout",
        ])]
        resume: Option<PathBuf>,
        /// Count an n-gram model of this order (n tokens: n − 1 of context
        /// and the next) instead of training the transformer. Kneser-Ney
        /// smoothed; evaluated on windows of --block tokens.
        #[arg(long, conflicts_with_all = [
            "resume", "log", "steps", "lr", "warmup", "eval_every",
            "n_embd", "n_head", "n_layer", "dropout",
        ])]
        ngram: Option<usize>,
        /// Merge table from `pllm tokenize`.
        #[arg(long, default_value = "out/bpe-de.txt")]
        merges_file: PathBuf,
        /// Checkpoint directory.
        #[arg(long, default_value = "ckpt")]
        out: PathBuf,
        /// Also write every evaluation to this CSV file (step,train,val,secs_per_step).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Updates in the whole run, not in addition to a resumed one
        /// [default: 1500; with --resume, the checkpoint's].
        #[arg(long)]
        steps: Option<usize>,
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
            val_file,
            resume,
            ngram,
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
            let device = Device::Cpu;
            let val_file = val_file.as_deref();
            if let Some(order) = ngram {
                let settings = TrainSettings {
                    batch,
                    seed,
                    ..TrainSettings::default()
                };
                let spinner = ProgressBar::new_spinner()
                    .with_message(format!("counting {order}-grams, then measuring"));
                spinner.enable_steady_tick(std::time::Duration::from_millis(120));
                let run = NgramRun::count(
                    &corpus,
                    val_file,
                    &merges_file,
                    order,
                    block,
                    &settings,
                    &device,
                )?;
                spinner.finish_and_clear();
                return report_ngram(&run, &out);
            }
            let run = match resume {
                Some(ckpt_dir) => Run::resume(&corpus, val_file, &ckpt_dir, steps, &device)?,
                None => {
                    let settings = TrainSettings {
                        steps: steps.unwrap_or(TrainSettings::default().steps),
                        lr,
                        warmup_steps: warmup,
                        eval_every,
                        batch,
                        seed,
                        ..TrainSettings::default()
                    };
                    let arch = Arch {
                        block_size: block,
                        n_embd,
                        n_head,
                        n_layer,
                        dropout,
                    };
                    Run::start(&corpus, val_file, &merges_file, &arch, settings, &device)?
                }
            };
            run_training(run, &out, log.as_deref(), &device)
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
            let loaded = load_any(&checkpoint, &device)?;
            eprintln!("{}: {}", checkpoint.display(), loaded.describe());
            let text = generate_text(
                &loaded.model,
                &loaded.bpe,
                &prompt,
                tokens,
                &sampling,
                seed,
                &device,
            )?;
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

fn report_ngram(run: &NgramRun, out: &Path) -> Result<(), Box<dyn Error>> {
    let m = &run.model;
    let l = run.losses;
    println!(
        "{}-gram model, V = {}, {} train / {} val tokens",
        m.order(),
        m.vocab_size(),
        run.data.train.len(),
        run.data.val.len()
    );
    for k in 1..=m.order() {
        println!(
            "  order {k}: {:>9} different {k}-grams, discount {:.3}",
            m.distinct(k),
            m.discount(k)
        );
    }
    println!(
        "train {:.4}  val {:.4}  ({:.3} bits/byte)",
        l.train,
        l.val,
        bits_per_byte(l.val, run.data.val.len(), run.val_bytes())
    );
    run.save(out)?;
    println!("checkpoint: {}", out.display());
    Ok(())
}

fn run_training(
    mut run: Run,
    out: &Path,
    log: Option<&Path>,
    device: &Device,
) -> Result<(), Box<dyn Error>> {
    println!("{:?}", run.cfg);
    println!(
        "{} parameters, {} train / {} val tokens",
        run.parameters(),
        run.data.train.len(),
        run.data.val.len()
    );
    println!("steps {}..={}", run.state.step + 1, run.settings.steps);

    let (val_tokens, val_bytes) = (run.data.val.len(), run.val_bytes());
    let bar = ProgressBar::new(run.settings.steps as u64).with_style(ProgressStyle::with_template(
        "{bar:40} {pos}/{len} {msg} eta {eta}",
    )?);
    bar.set_position(run.state.step as u64);
    let checkpointer = Checkpointer::new(out, &run.bpe, &run.settings, run.data.corpus_id());
    let mut run_log = RunLog::for_run(log, &run.state)?;
    train(
        &run.model,
        &run.data,
        &run.settings,
        &mut run.state,
        device,
        |report, state| {
            bar.set_position(report.step as u64);
            bar.set_message(format!("{:.2} s/step", report.secs_per_step));
            if let Some(l) = report.losses {
                // suspend, not bar.println: println is dropped when the bar is
                // hidden (output piped to a log), and the losses must survive.
                bar.suspend(|| {
                    println!(
                        "step {:>5}  train {:.4}  val {:.4}  ({:.3} bits/byte)",
                        report.step,
                        l.train,
                        l.val,
                        bits_per_byte(l.val, val_tokens, val_bytes)
                    )
                });
            }
            checkpointer.record(report, state, &run.cfg, &run.varmap)?;
            run_log.record(report)?;
            Ok(ControlFlow::Continue(()))
        },
    )?;
    bar.finish();
    println!("checkpoints: {0}/last, {0}/best", out.display());
    Ok(())
}

fn read(path: &Path) -> Result<String, Box<dyn Error>> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()).into())
}
