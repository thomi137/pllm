# book/

mdbook sources for "How a small language model works".

## Build locally

    cargo install mdbook mdbook-katex
    mdbook serve book --open

Output goes to `target/book/` (configured in `book.toml`).

## Publishing

Move `.github-workflows-pages.yml` to `.github/workflows/pages.yml` in the
repository root and set Settings -> Pages -> Source to "GitHub Actions".
The book is published at `/`, the rustdoc at `/api/`.

Before publishing, replace `<user>` in `book.toml` with your GitHub handle
so the edit and repository links work.

## Including real source code

Rather than pasting code into a chapter, include it from the crates so it
cannot drift:

    {{#include ../../crates/tokenizer/src/lib.rs:encode}}

with anchors in the Rust file:

    // ANCHOR: encode
    pub fn encode(&self, text: &str) -> Vec<u32> { ... }
    // ANCHOR_END: encode

Renaming the anchor then breaks the build, which is the point.

## Linking the two halves

From a chapter into the API docs:

    [`Bpe::encode`](api/pllm_tokenizer/struct.Bpe.html#method.encode)

From a crate into the book, in `//!` docs:

    //! The algorithm is explained in
    //! [the book](https://<user>.github.io/pllm/tokenizer.html).
