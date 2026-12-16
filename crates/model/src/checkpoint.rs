//! Saving a trained model to disk and loading it back (design.md D9).
//!
//! A checkpoint is a directory of three files:
//!
//! ```text
//! config.txt           what fixes the model, plus where in training it was
//! weights.safetensors  every parameter, by name (candle's own format)
//! merges.txt           the merge table it was trained with
//! ```
//!
//! The merge table travels with the weights because a model is only
//! meaningful with the tokenizer it was trained on: token 700 is whatever
//! merge 444 made, and a different table makes it a different token. The
//! same lesson as `clean()` in M3, one level up.
//!
//! `config.txt` is plain `key value` lines under a version header, written
//! and parsed by hand: no serde (CLAUDE.md allowlist), and the file stays
//! readable with `cat`.

use std::fs;
use std::path::Path;

use candle_core::{DType, Device, Result};
use candle_nn::{VarBuilder, VarMap};
use pllm_tokenizer::Bpe;

use crate::lm::LanguageModel;
use crate::sampling::Sampling;
use crate::train::{Losses, StepReport};
use crate::transformer::{Config, Gpt};

/// First line of every `config.txt`. A changed set of keys gets a new
/// version, so an old checkpoint is rejected instead of misread.
const HEADER: &str = "pllm checkpoint v1";

const CONFIG_FILE: &str = "config.txt";
const WEIGHTS_FILE: &str = "weights.safetensors";
const MERGES_FILE: &str = "merges.txt";

/// Where in training a checkpoint was taken. Not part of the architecture
/// (D4): it is there so you know what you loaded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Meta {
    pub step: usize,
    pub losses: Losses,
}

/// `config.txt`'s contents: header, then one `key value` line per field.
pub fn config_to_text(cfg: &Config, meta: &Meta) -> String {
    let mut s = format!("{HEADER}\n");
    s.push_str(&format!("vocab_size {}\n", cfg.vocab_size));
    s.push_str(&format!("block_size {}\n", cfg.block_size));
    s.push_str(&format!("n_embd {}\n", cfg.n_embd));
    s.push_str(&format!("n_head {}\n", cfg.n_head));
    s.push_str(&format!("n_layer {}\n", cfg.n_layer));
    s.push_str(&format!("dropout {}\n", cfg.dropout));
    s.push_str(&format!("step {}\n", meta.step));
    s.push_str(&format!("train_loss {}\n", meta.losses.train));
    s.push_str(&format!("val_loss {}\n", meta.losses.val));
    s
}

/// Inverse of [`config_to_text`]. Every key must be present exactly once,
/// and no other key may appear: a typo or a key from a newer format is an
/// error, never a silently ignored line or a default.
pub fn config_from_text(text: &str) -> Result<(Config, Meta)> {
    let mut lines = text.lines();
    match lines.next() {
        Some(HEADER) => {}
        other => candle_core::bail!("unknown checkpoint header {other:?}, expected {HEADER:?}"),
    }

    const KEYS: [&str; 9] = [
        "vocab_size",
        "block_size",
        "n_embd",
        "n_head",
        "n_layer",
        "dropout",
        "step",
        "train_loss",
        "val_loss",
    ];
    let mut values: [Option<&str>; 9] = [None; 9];
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let Some((key, value)) = line.split_once(' ') else {
            candle_core::bail!("config line without a value: {line:?}");
        };
        let Some(i) = KEYS.iter().position(|&k| k == key) else {
            candle_core::bail!("unknown config key {key:?}");
        };
        if values[i].is_some() {
            candle_core::bail!("config key {key:?} appears twice");
        }
        values[i] = Some(value.trim());
    }
    for (key, value) in KEYS.iter().zip(&values) {
        if value.is_none() {
            candle_core::bail!("config key {key:?} is missing");
        }
    }

    // All present from here on; parse each by its own type.
    fn parse<T: std::str::FromStr>(key: &str, value: Option<&str>) -> Result<T> {
        let value = value.expect("checked above");
        value.parse().map_err(|_| {
            candle_core::Error::Msg(format!("config key {key:?}: bad value {value:?}"))
        })
    }
    let cfg = Config {
        vocab_size: parse("vocab_size", values[0])?,
        block_size: parse("block_size", values[1])?,
        n_embd: parse("n_embd", values[2])?,
        n_head: parse("n_head", values[3])?,
        n_layer: parse("n_layer", values[4])?,
        dropout: parse("dropout", values[5])?,
    };
    cfg.validate()?;
    let meta = Meta {
        step: parse("step", values[6])?,
        losses: Losses {
            train: parse("train_loss", values[7])?,
            val: parse("val_loss", values[8])?,
        },
    };
    Ok((cfg, meta))
}

/// Writes a checkpoint directory, creating it if needed.
pub fn save(dir: &Path, cfg: &Config, varmap: &VarMap, bpe: &Bpe, meta: &Meta) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join(CONFIG_FILE), config_to_text(cfg, meta))?;
    fs::write(dir.join(MERGES_FILE), bpe.to_string_repr())?;
    varmap.save(dir.join(WEIGHTS_FILE))
}

/// A model loaded from disk, with what it needs to be used.
pub struct Checkpoint {
    pub model: Gpt,
    /// Owns the weights `model` reads. Kept so the model stays trainable.
    pub varmap: VarMap,
    pub bpe: Bpe,
    pub meta: Meta,
}

/// Loads a checkpoint directory.
///
/// The config comes from the file, never from the caller (D4): the weight
/// shapes are whatever it says. The model is built empty from it, then
/// every parameter is overwritten from the weights file. A parameter
/// missing from the file, or of a different shape, is an error.
pub fn load(dir: &Path, device: &Device) -> Result<Checkpoint> {
    let (cfg, meta) = config_from_text(&read(&dir.join(CONFIG_FILE))?)?;

    let table = read(&dir.join(MERGES_FILE))?;
    let bpe = Bpe::from_string_repr(&table)
        .map_err(|e| candle_core::Error::Msg(format!("{MERGES_FILE}: {e}")))?;
    if bpe.vocab_size() != cfg.vocab_size {
        candle_core::bail!(
            "{MERGES_FILE} gives vocab {}, config says {}: not the table this model was trained with",
            bpe.vocab_size(),
            cfg.vocab_size
        );
    }

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = Gpt::new(&cfg, vb)?;
    varmap.load(dir.join(WEIGHTS_FILE))?;

    Ok(Checkpoint {
        model,
        varmap,
        bpe,
        meta,
    })
}

/// `fs::read_to_string`, with the path in the error: "No such file" alone
/// does not say which checkpoint was wrong.
fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path)
        .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", path.display())))
}

/// Saves during training: `last/` at every evaluation, `best/` only when
/// the val loss reaches a new minimum.
///
/// The last checkpoint is not always the best one: M3's val loss rose again
/// after step 1500. `best/` keeps the minimum without stopping the run.
pub struct Checkpointer<'a> {
    dir: &'a Path,
    bpe: &'a Bpe,
    best_val: Option<f64>,
}

impl<'a> Checkpointer<'a> {
    pub fn new(dir: &'a Path, bpe: &'a Bpe) -> Self {
        Checkpointer {
            dir,
            bpe,
            best_val: None,
        }
    }

    /// Call from `train`'s `on_step`. Does nothing between evaluations.
    pub fn record(&mut self, report: &StepReport, cfg: &Config, varmap: &VarMap) -> Result<()> {
        let Some(losses) = report.losses else {
            return Ok(());
        };
        let meta = Meta {
            step: report.step,
            losses,
        };
        save(&self.dir.join("last"), cfg, varmap, self.bpe, &meta)?;

        let improved = match self.best_val {
            None => true,
            Some(best) => losses.val < best,
        };
        if improved {
            self.best_val = Some(losses.val);
            save(&self.dir.join("best"), cfg, varmap, self.bpe, &meta)?;
        }
        Ok(())
    }
}

/// Continues `prompt` by `new_tokens` tokens and returns the whole text.
///
/// The prompt is encoded with the checkpoint's own merge table. An empty
/// prompt is an error: there is no token to continue from. `sampling` is
/// checked by `generate` ([`Sampling::validate`]).
pub fn generate_text(
    ckpt: &Checkpoint,
    prompt: &str,
    new_tokens: usize,
    sampling: &Sampling,
    seed: u64,
    device: &Device,
) -> Result<String> {
    if prompt.is_empty() {
        candle_core::bail!("the prompt is empty: there is no token to continue from");
    }
    let ids = ckpt.bpe.encode(prompt);
    let mut rng = crate::data::Rng::new(seed);
    let out = ckpt
        .model
        .generate(&ids, new_tokens, sampling, &mut rng, device)?;
    Ok(ckpt.bpe.decode(&out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::Mode;
    use candle_core::Tensor;
    use std::path::PathBuf;

    fn cfg() -> Config {
        Config {
            vocab_size: 260,
            block_size: 8,
            n_embd: 16,
            n_head: 2,
            n_layer: 2,
            dropout: 0.1,
        }
    }

    fn meta() -> Meta {
        Meta {
            step: 250,
            losses: Losses {
                train: 3.6987,
                val: 3.9262,
            },
        }
    }

    /// A merge table with exactly 4 merges: vocab 260, as `cfg()` says.
    fn bpe() -> Bpe {
        Bpe::from_corpus(&"der die das ".repeat(20), 4, false)
    }

    /// A fresh directory under the system temp dir, emptied first. The
    /// process id keeps two concurrent `cargo test` runs apart.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pllm-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn new_model(cfg: &Config) -> (Gpt, VarMap) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        (Gpt::new(cfg, vb).unwrap(), varmap)
    }

    #[test]
    fn config_text_round_trips() {
        let text = config_to_text(&cfg(), &meta());
        assert!(text.starts_with("pllm checkpoint v1\n"));
        let (c, m) = config_from_text(&text).unwrap();
        assert_eq!(c, cfg());
        assert_eq!(m, meta());
    }

    #[test]
    fn config_text_rejects_what_it_did_not_write() {
        let good = config_to_text(&cfg(), &meta());
        let cases = [
            ("wrong header", good.replace("v1", "v2")),
            ("missing key", good.replace("block_size 8\n", "")),
            ("unknown key", format!("{good}n_kv_head 2\n")),
            ("duplicate key", format!("{good}n_layer 4\n")),
            ("bad value", good.replace("n_embd 16", "n_embd sixteen")),
            ("no value", good.replace("n_embd 16", "n_embd")),
            ("invalid config", good.replace("n_head 2", "n_head 3")),
        ];
        for (what, text) in cases {
            assert!(config_from_text(&text).is_err(), "{what} was accepted");
        }
    }

    #[test]
    fn saved_and_loaded_model_is_the_same_model() {
        let dir = scratch("ckpt_round_trip");
        let cfg = cfg();
        let (model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();
        let ckpt = load(&dir, &Device::Cpu).unwrap();

        assert_eq!(*ckpt.model.config(), cfg);
        assert_eq!(ckpt.meta, meta());
        assert_eq!(ckpt.bpe.to_string_repr(), bpe().to_string_repr());

        // Identical logits, to the bit.
        let idx = Tensor::new(&[[1u32, 7, 42, 259, 3]], &Device::Cpu).unwrap(); // [1, T]
        let a: Vec<f32> = model
            .forward(&idx, Mode::Eval)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let b: Vec<f32> = ckpt
            .model
            .forward(&idx, Mode::Eval)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(a, b);

        // And identical text at the same seed: the M5 definition of done.
        let fresh = Checkpoint {
            model,
            varmap,
            bpe: bpe(),
            meta: meta(),
        };
        let x = generate_text(&fresh, "der", 30, &Sampling::default(), 7, &Device::Cpu).unwrap();
        let y = generate_text(&ckpt, "der", 30, &Sampling::default(), 7, &Device::Cpu).unwrap();
        assert_eq!(x, y);
        // Not trivially equal: a different seed gives different text.
        let z = generate_text(&ckpt, "der", 30, &Sampling::default(), 8, &Device::Cpu).unwrap();
        assert_ne!(y, z);
    }

    #[test]
    fn load_rejects_a_foreign_merge_table() {
        let dir = scratch("ckpt_foreign_merges");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();

        let other = Bpe::from_corpus(&"der die das ".repeat(20), 5, false); // vocab 261
        fs::write(dir.join(MERGES_FILE), other.to_string_repr()).unwrap();
        assert!(load(&dir, &Device::Cpu).is_err());
    }

    #[test]
    fn load_rejects_weights_of_another_shape() {
        // config.txt says block_size 8; the weights come from block_size 16.
        // The position table [16, C] cannot go into [8, C].
        let dir = scratch("ckpt_wrong_shape");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        save(&dir, &cfg, &varmap, &bpe(), &meta()).unwrap();

        let bigger = Config {
            block_size: 16,
            ..cfg
        };
        let (_model, other) = new_model(&bigger);
        other.save(dir.join(WEIGHTS_FILE)).unwrap();
        assert!(load(&dir, &Device::Cpu).is_err());
    }

    #[test]
    fn checkpointer_keeps_last_and_best_apart() {
        let dir = scratch("ckpt_last_best");
        let cfg = cfg();
        let (_model, varmap) = new_model(&cfg);
        let bpe = bpe();
        let mut ckpt = Checkpointer::new(&dir, &bpe);

        let at = |step: usize, val: Option<f64>| StepReport {
            step,
            steps: 1000,
            losses: val.map(|val| Losses { train: 1.0, val }),
            secs_per_step: 0.1,
        };
        let step_of = |sub: &str| {
            let text = fs::read_to_string(dir.join(sub).join(CONFIG_FILE)).unwrap();
            config_from_text(&text).unwrap().1.step
        };

        ckpt.record(&at(1, None), &cfg, &varmap).unwrap();
        assert!(!dir.exists(), "a step without losses must write nothing");

        ckpt.record(&at(250, Some(4.0)), &cfg, &varmap).unwrap();
        assert_eq!((step_of("last"), step_of("best")), (250, 250));

        ckpt.record(&at(500, Some(4.2)), &cfg, &varmap).unwrap(); // worse
        assert_eq!((step_of("last"), step_of("best")), (500, 250));

        ckpt.record(&at(750, Some(3.9)), &cfg, &varmap).unwrap(); // new minimum
        assert_eq!((step_of("last"), step_of("best")), (750, 750));
    }

    #[test]
    fn generate_text_rejects_an_empty_prompt_and_a_negative_temperature() {
        let cfg = cfg();
        let (model, varmap) = new_model(&cfg);
        let ckpt = Checkpoint {
            model,
            varmap,
            bpe: bpe(),
            meta: meta(),
        };
        assert!(generate_text(&ckpt, "", 5, &Sampling::default(), 1, &Device::Cpu).is_err());
        assert!(
            generate_text(
                &ckpt,
                "der",
                5,
                &Sampling::with_temperature(-1.0),
                1,
                &Device::Cpu
            )
            .is_err()
        );
    }
}
