//! Redraws the book's experiment figures.
//!
//!   cargo run -p pllm-plot -- [repo root] [--transparent] [--out <dir>]
//!
//! Reads `book/src/data/` under the repo root (default `.`) and writes the
//! SVGs to `book/src/img/`, or to `--out`: every figure twice, `<name>.svg`
//! for light pages and `<name>-dark.svg` for dark ones. `--transparent`
//! leaves out the card behind each figure.

use std::path::PathBuf;
use std::process::ExitCode;

use pllm_plot::{Background, draw_all};

const USAGE: &str = "usage: pllm-plot [repo root] [--transparent] [--out <dir>]";

fn main() -> ExitCode {
    let mut root = PathBuf::from(".");
    let mut out = None;
    let mut background = Background::Card;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--transparent" => background = Background::Transparent,
            "--out" => {
                i += 1;
                match args.get(i) {
                    Some(dir) => out = Some(PathBuf::from(dir)),
                    None => {
                        eprintln!("--out needs a directory\n{USAGE}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            flag if flag.starts_with('-') => {
                eprintln!("unknown option {flag}\n{USAGE}");
                return ExitCode::FAILURE;
            }
            path => root = PathBuf::from(path),
        }
        i += 1;
    }

    let data = root.join("book/src/data");
    let out = out.unwrap_or_else(|| root.join("book/src/img"));
    let figures = match draw_all(&data, background) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if figures.is_empty() {
        eprintln!("no input found in {}", data.display());
        return ExitCode::FAILURE;
    }
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("error: {}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    for f in figures {
        let path = out.join(f.file);
        if let Err(e) = std::fs::write(&path, f.svg) {
            eprintln!("error: {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        println!("written {}", path.display());
    }
    ExitCode::SUCCESS
}
