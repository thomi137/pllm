//! `pllm-plot`: the book's experiment figures, drawn as SVG from the CSVs in
//! `book/src/data/`.
//!
//! Pure std, like the tokenizer: a narrow CSV reader ([`csv`]), linear
//! scales and tick values ([`scale`]), a canvas that writes SVG text with
//! the fonts embedded ([`svg`]), and one function per figure ([`figures`]).
//! This module reads the files and hands each figure its numbers.

pub mod csv;
pub mod figures;
pub mod scale;
pub mod svg;

use std::path::Path;

use csv::Table;
use figures::{Bin, CorpusCurve, DepthCurve, LanguagePair};
use scale::mean;
pub use svg::{Background, Style, Theme};

/// Every training run of E1 to E5 is this long. A log of theirs that ends
/// earlier belongs to a run that has not finished and is left out.
pub const STEPS: f64 = 1500.0;

/// One finished figure: its file name in `book/src/img/` and its SVG.
pub struct Figure {
    pub file: String,
    pub svg: String,
}

/// The file a figure is written to: `m6-width.svg` for the light theme,
/// `m6-width-dark.svg` for the dark one. The book shows whichever matches
/// its current theme (`book/theme/figures.css`).
pub fn file_name(base: &str, theme: Theme) -> String {
    match theme {
        Theme::Light => format!("{base}.svg"),
        Theme::Dark => format!("{base}-dark.svg"),
    }
}

/// Draws every figure whose input files exist in `data`, once per theme.
/// A figure with a missing input is skipped, not drawn empty; a malformed
/// input is an error.
pub fn draw_all(data: &Path, background: Background) -> Result<Vec<Figure>, String> {
    let mut out = Vec::new();
    for theme in [Theme::Light, Theme::Dark] {
        out.extend(draw_theme(data, Style { theme, background })?);
    }
    Ok(out)
}

fn draw_theme(data: &Path, bg: Style) -> Result<Vec<Figure>, String> {
    let mut out = Vec::new();
    let mut add = |base: &str, svg: Option<String>| {
        if let Some(svg) = svg {
            out.push(Figure {
                file: file_name(base, bg.theme),
                svg,
            });
        }
    };
    add("m6-temperature", temperature(data, bg)?);
    add("m6-repetition", repetition(data, bg)?);
    add("m6-nucleus", nucleus(data, bg)?);
    add("m6-width", width(data, bg)?);
    add("m6-depth", depth(data, bg)?);
    add("m6-corpus", corpus(data, bg)?);
    add("e6-news-novels", news_novels(data, bg)?);
    Ok(out)
}

/// The file parsed, `None` if it does not exist. Errors name the file.
fn read(path: &Path) -> Result<Option<Table>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let table = Table::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(table))
}

/// A `pllm train --log` file as `(step, val)` rows.
fn run_log(data: &Path, name: &str) -> Result<Option<Vec<(f64, f64)>>, String> {
    let path = data.join("runs").join(format!("{name}.csv"));
    let Some(t) = read(&path)? else {
        return Ok(None);
    };
    let mut rows = Vec::new();
    for i in 0..t.len() {
        rows.push((t.required(i, "step")?, t.required(i, "val")?));
    }
    Ok(Some(rows))
}

/// The run's final val loss, if it ran the full [`STEPS`].
fn final_val(rows: &[(f64, f64)]) -> Option<f64> {
    match rows.last() {
        Some(&(step, val)) if step == STEPS => Some(val),
        _ => None,
    }
}

/// The step-by-step mean of runs evaluated at the same steps.
pub fn mean_curve(runs: &[Vec<(f64, f64)>]) -> Result<Vec<(f64, f64)>, String> {
    let first = &runs[0];
    let mut out = Vec::new();
    for (i, &(step, _)) in first.iter().enumerate() {
        let mut vals = Vec::new();
        for run in runs {
            match run.get(i) {
                Some(&(s, v)) if s == step => vals.push(v),
                _ => {
                    return Err(format!(
                        "runs are not evaluated at the same steps (step {step})"
                    ));
                }
            }
        }
        out.push((step, mean(&vals)));
    }
    Ok(out)
}

fn temperature(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let Some(t) = read(&data.join("temperature.csv"))? else {
        return Ok(None);
    };
    let mut points = Vec::new();
    for i in 0..t.len() {
        points.push((t.required(i, "temperature")?, t.required(i, "val_loss")?));
    }
    Ok(Some(figures::temperature(&points, bg)))
}

fn repetition(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let Some(t) = read(&data.join("repetition.csv"))? else {
        return Ok(None);
    };
    let mut real = None;
    let mut rows = Vec::new();
    for i in 0..t.len() {
        let name = t.text(i, "sampler")?;
        let share = t.required(i, "repeated_4grams")?;
        if name == "real text" {
            real = Some(share);
        } else {
            rows.push((name.to_string(), share));
        }
    }
    let real = real.ok_or("repetition.csv: no `real text` row")?;
    Ok(Some(figures::repetition(real, &rows, bg)))
}

fn nucleus(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let Some(t) = read(&data.join("nucleus.csv"))? else {
        return Ok(None);
    };
    let mut bins = Vec::new();
    for i in 0..t.len() {
        bins.push(Bin {
            from: t.required(i, "from")? as u32,
            to: t.number(i, "to")?.map(|v| v as u32),
            positions: t.required(i, "positions")? as u32,
        });
    }
    Ok(Some(figures::nucleus(&bins, bg)))
}

fn width(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let mut runs = Vec::new();
    let mut means = Vec::new();
    for c in [32, 64, 128, 256, 512] {
        let mut finals = Vec::new();
        for r in ["a", "b"] {
            // C = 256 at zero blocks is the default model: the depth sweep's
            // zero-block pair, not trained twice.
            let name = if c == 256 {
                format!("depth-L0-{r}")
            } else {
                format!("width-C{c}-{r}")
            };
            if let Some(log) = run_log(data, &name)? {
                if let Some(v) = final_val(&log) {
                    runs.push((c as f64, v));
                    finals.push(v);
                }
            }
        }
        if !finals.is_empty() {
            means.push((c as f64, mean(&finals)));
        }
    }
    if runs.is_empty() {
        return Ok(None);
    }
    Ok(Some(figures::width(&runs, &means, bg)))
}

fn depth(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let mut curves = Vec::new();
    for layers in [0, 1, 2, 4] {
        let mut full = Vec::new();
        for r in ["a", "b"] {
            if let Some(log) = run_log(data, &format!("depth-L{layers}-{r}"))? {
                if final_val(&log).is_some() {
                    full.push(log);
                }
            }
        }
        if !full.is_empty() {
            curves.push(DepthCurve {
                layers,
                points: mean_curve(&full)?,
            });
        }
    }
    if curves.is_empty() {
        return Ok(None);
    }
    Ok(Some(figures::depth(&curves, bg)))
}

fn corpus(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let Some(t) = read(&data.join("corpus.csv"))? else {
        return Ok(None);
    };
    // Mean bits per byte over the checkpoints of one language and depth.
    // Checkpoint paths name the depth as `L0-` or `L4-`.
    let bpb = |lang: &str, layers: u32| -> Result<f64, String> {
        let mut vals = Vec::new();
        for i in 0..t.len() {
            if t.text(i, "label")? == lang
                && t.text(i, "checkpoint")?.contains(&format!("L{layers}-"))
            {
                vals.push(t.required(i, "bits_per_byte")?);
            }
        }
        if vals.is_empty() {
            return Err(format!(
                "corpus.csv: no {lang} checkpoint with {layers} blocks"
            ));
        }
        Ok(mean(&vals))
    };
    // The unigram figure is the same on every row of a language.
    let unigram = |lang: &str| -> Result<f64, String> {
        for i in 0..t.len() {
            if t.text(i, "label")? == lang {
                return t.required(i, "unigram_bits_per_byte");
            }
        }
        Err(format!("corpus.csv: no {lang} rows"))
    };
    let groups = vec![
        LanguagePair {
            name: "unigram".to_string(),
            de: unigram("de")?,
            en: unigram("en")?,
        },
        LanguagePair {
            name: "0 blocks".to_string(),
            de: bpb("de", 0)?,
            en: bpb("en", 0)?,
        },
        LanguagePair {
            name: "4 blocks".to_string(),
            de: bpb("de", 4)?,
            en: bpb("en", 4)?,
        },
    ];
    Ok(Some(figures::corpus(&groups, bg)))
}

/// A val curve in bits per byte. The loss is nats per token; the val text
/// has `tokens` tokens in `bytes` bytes, and ln 2 nats are one bit:
/// loss · tokens / (ln 2 · bytes).
pub fn to_bits_per_byte(rows: &[(f64, f64)], tokens: f64, bytes: f64) -> Vec<(f64, f64)> {
    let factor = tokens / (std::f64::consts::LN_2 * bytes);
    let mut out = Vec::new();
    for &(step, loss) in rows {
        out.push((step, loss * factor));
    }
    out
}

fn news_novels(data: &Path, bg: Style) -> Result<Option<String>, String> {
    let Some(t) = read(&data.join("news-novels.csv"))? else {
        return Ok(None);
    };
    let mut curves = Vec::new();
    for name in ["news", "novels"] {
        for i in 0..t.len() {
            if t.text(i, "corpus")? != name {
                continue;
            }
            let log = t.text(i, "log")?;
            let rows = run_log(data, log)?
                .filter(|rows| !rows.is_empty())
                .ok_or(format!("news-novels.csv: no run log `{log}`"))?;
            let (tokens, bytes) = (t.required(i, "val_tokens")?, t.required(i, "val_bytes")?);
            curves.push(CorpusCurve {
                name: name.to_string(),
                points: to_bits_per_byte(&rows, tokens, bytes),
            });
        }
    }
    let [news, novels] = curves.as_slice() else {
        return Err("news-novels.csv: needs one `news` row and one `novels` row".to_string());
    };
    Ok(Some(figures::news_novels(news, novels, bg)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_figures_sit_next_to_the_light_ones() {
        assert_eq!(file_name("m6-width", Theme::Light), "m6-width.svg");
        assert_eq!(file_name("m6-width", Theme::Dark), "m6-width-dark.svg");
    }

    #[test]
    fn only_a_finished_run_has_a_final_value() {
        assert_eq!(final_val(&[(0.0, 7.0), (1500.0, 4.5)]), Some(4.5));
        assert_eq!(final_val(&[(0.0, 7.0), (750.0, 4.6)]), None);
        assert_eq!(final_val(&[]), None);
    }

    #[test]
    fn mean_curve_averages_step_by_step() {
        let a = vec![(0.0, 7.0), (250.0, 5.0)];
        let b = vec![(0.0, 7.2), (250.0, 4.0)];
        let m = mean_curve(&[a, b]).unwrap();
        assert_eq!(m.len(), 2);
        assert!((m[0].1 - 7.1).abs() < 1e-12);
        assert!((m[1].1 - 4.5).abs() < 1e-12);
    }

    #[test]
    fn mean_curve_refuses_runs_logged_at_different_steps() {
        let a = vec![(0.0, 7.0), (250.0, 5.0)];
        let b = vec![(0.0, 7.0), (200.0, 5.0)];
        assert!(mean_curve(&[a, b]).is_err());
    }

    #[test]
    fn bits_per_byte_divides_by_ln_2_and_by_the_bytes_per_token() {
        // ln 2 nats are 1 bit; at 2 bytes per token that is 0.5 bits per byte.
        let rows = [(250.0, std::f64::consts::LN_2)];
        let out = to_bits_per_byte(&rows, 100.0, 200.0);
        assert_eq!(out[0].0, 250.0);
        assert!((out[0].1 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn missing_inputs_skip_figures_instead_of_failing() {
        let empty = std::env::temp_dir().join("pllm-plot-no-such-dir");
        let figures = draw_all(&empty, Background::Card).unwrap();
        assert!(figures.is_empty());
    }
}
