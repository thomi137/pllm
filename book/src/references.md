# References

## Primary

- Gage (1994), *A New Algorithm for Data Compression*, The C Users
  Journal 12(2), 23–38, February 1994,
  [Dr. Dobb's reprint, archived][gage1994] — byte pair encoding, originally
  a compression algorithm, later adapted to tokenization
- Vaswani et al. (2017), *Attention Is All You Need*,
  [arXiv:1706.03762][vaswani2017] — the transformer;
  fifteen readable pages
- Bahdanau et al. (2014), *Neural Machine
  Translation by Jointly Learning to Align and Translate*,
  [arXiv:1409.0473][bahdanau2014] — where attention
  originates, in translation
- Sennrich, Haddow & Birch (2016), *Neural Machine
  Translation of Rare Words with Subword Units*,
  ACL 2016, [arXiv:1508.07909][sennrich2016] — BPE for
  tokenization
- Radford et al. (2019), *Language Models are
  Unsupervised Multitask Learners*,
  [openai.com/index/better-language-models][radford2019]
  — GPT-2; decoder-only, closer to a small model than the original
  transformer paper
- Mikolov et al. (2013), *Efficient Estimation of
  Word Representations in Vector Space*,
  [arXiv:1301.3781][mikolov2013] — word2vec, for context
  on static embeddings

## Components

- Ba, Kiros & Hinton (2016), *Layer Normalization*,
  [arXiv:1607.06450][ba2016]
- He et al. (2015), *Deep Residual Learning for Image
  Recognition*, [arXiv:1512.03385][he2015] —
  residual connections
- Hendrycks & Gimpel (2016), *Gaussian Error
  Linear Units (GELUs)*,
  [arXiv:1606.08415][hendrycks2016] — $\mathrm{GELU}(z) =
  z\,\Phi(z)$, the activation used in the MLP. Unlike ReLU it is smooth and
  weights the input by the probability that a standard normal falls below
  it, rather than gating on the sign alone
- Kingma & Ba (2014), *Adam: A Method for Stochastic
  Optimization*, [arXiv:1412.6980][kingma2014]
- Loshchilov & Hutter (2017), *Decoupled Weight
  Decay Regularization*,
  [arXiv:1711.05101][loshchilov2017] — AdamW
- Bachlechner et al. (2020), *ReZero is All You
  Need: Fast Convergence at Large Depth*,
  [arXiv:2003.04887][bachlechner2020] — residual branches
  gated by a learned scalar that starts at zero
- Su et al. (2021), *RoFormer: Enhanced Transformer with
  Rotary Position Embedding*,
  [arXiv:2104.09864][su2021]
- Press & Wolf (2016), *Using the Output Embedding to
  Improve Language Models*,
  [arXiv:1608.05859][press2016] — weight tying
- Ney, Essen & Kneser (1994), *On Structuring Probabilistic Dependences in
  Stochastic Language Modelling*, Computer Speech & Language 8,
  [ScienceDirect][ney1994] — absolute discounting, and the discount
  $D = n_1 / (n_1 + 2 n_2)$ estimated from the counts
- Kneser & Ney (1995), *Improved Backing-off for M-gram Language
  Modeling*, ICASSP, [doi:10.1109/ICASSP.1995.479394][kneser1995] —
  continuation counts for the lower orders
- Chen & Goodman (1999), *An Empirical Study of Smoothing Techniques for
  Language Modeling*, Computer Speech & Language 13,
  [doi:10.1006/csla.1999.0128][chen1999] — the comparison that made
  interpolated Kneser-Ney the standard for n-gram models
- Goodman (2001), *A Bit of Progress in Language Modeling*,
  [arXiv:cs/0108005][goodman2001] — section 2 gives interpolated
  Kneser-Ney with the uniform floor exactly as [n-grams](ngram.md) uses
  it; the place to start reading, and free

## Theory

- Cybenko (1989), *Approximation by Superpositions
  of a Sigmoidal Function*, Mathematics of Control, Signals and Systems 2,
  303–314, [doi:10.1007/BF02551274][cybenko1989]
- Baur & Strassen (1983), *The Complexity of
  Partial Derivatives*, Theoretical Computer Science 22, 317–330 — the cost
  bound on reverse-mode differentiation,
  [doi:10.1016/0304-3975(83)90110-X][baurstrassen1983]
- Griewank & Walther (2008), *Evaluating
  Derivatives*, 2nd ed., SIAM — the standard reference on automatic
  differentiation and its equivalence to the adjoint method,
  [doi:10.1137/1.9780898717761][griewank2008]
- Maclaurin, Duvenaud & Adams (2015), *Autograd:
  Effortless Gradients in Numpy*, ICML AutoML Workshop — the library the
  term "autograd" comes from; define-by-run tracing of native NumPy code,
  the approach PyTorch adopted.
  [PDF][maclaurin2015]
  · [github.com/HIPS/autograd][maclaurin2015-code]
- Yang et al. (2018), *Breaking the Softmax
  Bottleneck: A High-Rank RNN Language Model*, ICLR 2018,
  [arXiv:1711.03953][yang2018] — a softmax over a
  $C$-dimensional vector can only produce log-probability matrices of rank
  about $C + 1$

## Interpretation and formalism

- Elhage et al. (2021), *A Mathematical Framework for
  Transformer Circuits*,
  [transformer-circuits.pub][elhage2021]
  — the residual stream as a linear channel, $W_QW_K^\top$ as a single
  matrix, induction heads. Replaces metaphor with algebra, and the most
  satisfying treatment for a reader with a mathematical background
- Phuong & Hutter (2022), *Formal Algorithms for
  Transformers*, [arXiv:2207.09238][phuong2022] —
  definitions and pseudocode, no prose
- Clark et al. (2019), *What Does BERT Look At? An
  Analysis of BERT's Attention*,
  [arXiv:1906.04341][clark2019] — what attention
  instances learn empirically

## Practical

- Karpathy, *Neural Networks: Zero to
  Hero* —
  [github.com/karpathy/nn-zero-to-hero][karpathy-zero-to-hero],
  the video "Let's build GPT: from scratch" covers the bigram-to-transformer
  progression in Python
- Karpathy, *nanoGPT* —
  [github.com/karpathy/nanoGPT][karpathy-nanogpt],
  roughly 300 lines, useful as a reference implementation to compare
  against
- Alammar, *The Illustrated Transformer* —
  [jalammar.github.io/illustrated-transformer][alammar2018],
  the best visual introduction

## Data

- Leipzig Corpora Collection,
  [wortschatz.uni-leipzig.de][leipzig] —
  normed-size corpora of 10k to 1M sentences per language, identical format
  across languages, sentence-split and cleaned, CC BY. The 100k-sentence
  packages are around 12–15 MB each and well suited to tokenizer
  experiments
- OPUS / Europarl, [opus.nlpl.eu][opus] —
  parallel corpora, useful when comparing tokenizer behaviour across
  languages on identical content
- Project Gutenberg, [gutenberg.org][gutenberg] —
  the 21 German novels and novellas of [Data](data.md), as plain text

{{#include links.md}}
