# References

## Primary

- <a id="gage1994"></a>Gage (1994), *A New Algorithm for Data Compression*,
  C Users Journal —
  [drdobbs.com/a-new-algorithm-for-data-compression](https://drdobbs.com/a-new-algorithm-for-data-compression/184402829)
  — byte pair encoding, originally a compression algorithm, later adapted to
  tokenization
- <a id="vaswani2017"></a>Vaswani et al. (2017), *Attention Is All You Need*,
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) — the transformer;
  fifteen readable pages
- <a id="bahdanau2014"></a>Bahdanau et al. (2014), *Neural Machine
  Translation by Jointly Learning to Align and Translate*,
  [arXiv:1409.0473](https://arxiv.org/abs/1409.0473) — where attention
  originates, in translation
- <a id="sennrich2015"></a>Sennrich et al. (2015), *Neural Machine
  Translation of Rare Words with Subword Units*,
  [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) — BPE for
  tokenization
- <a id="radford2019"></a>Radford et al. (2019), *Language Models are
  Unsupervised Multitask Learners*,
  [openai.com/index/better-language-models](https://openai.com/index/better-language-models/)
  — GPT-2; decoder-only, closer to a small model than the original
  transformer paper
- <a id="mikolov2013"></a>Mikolov et al. (2013), *Efficient Estimation of
  Word Representations in Vector Space*,
  [arXiv:1301.3781](https://arxiv.org/abs/1301.3781) — word2vec, for context
  on static embeddings

## Components

<<<<<<< HEAD
- Ba, Kiros & Hinton (2016), *Layer Normalization*, arXiv:1607.06450
- He et al. (2015), *Deep Residual Learning for Image Recognition*,
  arXiv:1512.03385 — residual connections
- Hendrycks & Gimpel (2016), *Gaussian Error Linear Units (GELUs)*,
  arXiv:1606.08415 — $\mathrm{GELU}(z) = z\,\Phi(z)$, the activation used in
  the MLP. Unlike ReLU it is smooth and weights the input by the probability
  that a standard normal falls below it, rather than gating on the sign
  alone
- Kingma & Ba (2014), *Adam: A Method for Stochastic Optimization*,
  arXiv:1412.6980
- Loshchilov & Hutter (2017), *Decoupled Weight Decay Regularization*,
  arXiv:1711.05101 — AdamW
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position
  Embedding*, arXiv:2104.09864
- Press & Wolf (2016), *Using the Output Embedding to Improve Language
  Models*, arXiv:1608.05859 — weight tying
- Bachlechner et al. (2020), *ReZero is All You Need: Fast Convergence at
  Large Depth*, arXiv:2003.04887 — each residual branch scaled by a learned
  scalar that starts at zero, so every block begins as the identity
=======
- <a id="ba2016"></a>Ba, Kiros & Hinton (2016), *Layer Normalization*,
  [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
- <a id="he2015"></a>He et al. (2015), *Deep Residual Learning for Image
  Recognition*, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) —
  residual connections
- <a id="hendrycks2016"></a>Hendrycks & Gimpel (2016), *Gaussian Error
  Linear Units (GELUs)*,
  [arXiv:1606.08415](https://arxiv.org/abs/1606.08415) — $\mathrm{GELU}(z) =
  z\,\Phi(z)$, the activation used in the MLP. Unlike ReLU it is smooth and
  weights the input by the probability that a standard normal falls below
  it, rather than gating on the sign alone
- <a id="kingma2014"></a>Kingma & Ba (2014), *Adam: A Method for Stochastic
  Optimization*, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- <a id="loshchilov2017"></a>Loshchilov & Hutter (2017), *Decoupled Weight
  Decay Regularization*,
  [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) — AdamW
- <a id="su2021"></a>Su et al. (2021), *RoFormer: Enhanced Transformer with
  Rotary Position Embedding*,
  [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- <a id="press2016"></a>Press & Wolf (2016), *Using the Output Embedding to
  Improve Language Models*,
  [arXiv:1608.05859](https://arxiv.org/abs/1608.05859) — weight tying
>>>>>>> aa18f8da05c21bbbfcbb294af8853ef076a4af06

## Theory

- <a id="cybenko1989"></a>Cybenko (1989), *Approximation by Superpositions
  of a Sigmoidal Function*, Mathematics of Control, Signals and Systems 2,
  303–314, [doi:10.1007/BF02551274](https://doi.org/10.1007/BF02551274)
- <a id="baurstrassen1983"></a>Baur & Strassen (1983), *The Complexity of
  Partial Derivatives*, Theoretical Computer Science 22, 317–330 — the cost
  bound on reverse-mode differentiation,
  [doi:10.1016/0304-3975(83)90110-X](<https://doi.org/10.1016/0304-3975(83)90110-X>)
- <a id="griewank2008"></a>Griewank & Walther (2008), *Evaluating
  Derivatives*, 2nd ed., SIAM — the standard reference on automatic
  differentiation and its equivalence to the adjoint method,
  [doi:10.1137/1.9780898717761](https://doi.org/10.1137/1.9780898717761)
- <a id="maclaurin2015"></a>Maclaurin, Duvenaud & Adams (2015), *Autograd:
  Effortless Gradients in Numpy*, ICML AutoML Workshop — the library the
  term "autograd" comes from; define-by-run tracing of native NumPy code,
  the approach PyTorch adopted.
  [PDF](https://indico.ijclab.in2p3.fr/event/2914/contributions/6483/subcontributions/180/attachments/6060/7185/automl-short.pdf)
  · [github.com/HIPS/autograd](https://github.com/HIPS/autograd)

## Interpretation and formalism

<<<<<<< HEAD
- Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*,
  transformer-circuits.pub — the residual stream as a linear channel,
  $W_QW_K^\top$ as a single matrix, induction heads. Replaces metaphor with
  algebra, and the most satisfying treatment for a reader with a
  mathematical background
- Phuong & Hutter (2022), *Formal Algorithms for Transformers*,
  arXiv:2207.09238 — definitions and pseudocode, no prose
- Clark et al. (2019), *What Does BERT Look At? An Analysis of BERT's
  Attention*, arXiv:1906.04341 — what attention instances learn empirically
- Yang et al. (2018), *Breaking the Softmax Bottleneck: A High-Rank RNN
  Language Model*, arXiv:1711.03953 — a softmax over a $C$-dimensional
  vector can express log-probability matrices of rank at most about $C + 1$

## Practical

- Karpathy, *Neural Networks: Zero to Hero* — the video "Let's build GPT:
  from scratch" covers the bigram-to-transformer progression in Python
- Karpathy, *nanoGPT* — roughly 300 lines, useful as a reference
  implementation to compare against
- Alammar, *The Illustrated Transformer* — the best visual introduction
=======
- <a id="elhage2021"></a>Elhage et al. (2021), *A Mathematical Framework for
  Transformer Circuits*,
  [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/)
  — the residual stream as a linear channel, $W_QW_K^\top$ as a single
  matrix, induction heads. Replaces metaphor with algebra, and the most
  satisfying treatment for a reader with a mathematical background
- <a id="phuong2022"></a>Phuong & Hutter (2022), *Formal Algorithms for
  Transformers*, [arXiv:2207.09238](https://arxiv.org/abs/2207.09238) —
  definitions and pseudocode, no prose
- <a id="clark2019"></a>Clark et al. (2019), *What Does BERT Look At? An
  Analysis of BERT's Attention*,
  [arXiv:1906.04341](https://arxiv.org/abs/1906.04341) — what attention
  instances learn empirically

## Practical

- <a id="karpathy-zero-to-hero"></a>Karpathy, *Neural Networks: Zero to
  Hero* —
  [github.com/karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero),
  the video "Let's build GPT: from scratch" covers the bigram-to-transformer
  progression in Python
- <a id="karpathy-nanogpt"></a>Karpathy, *nanoGPT* —
  [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT),
  roughly 300 lines, useful as a reference implementation to compare
  against
- <a id="alammar2018"></a>Alammar, *The Illustrated Transformer* —
  [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/),
  the best visual introduction
- <a id="yang2017"></a>Yang et al. (2017), *Breaking the Softmax
  Bottleneck: A High-Rank RNN Language Model*,
  [arXiv:1711.03953](https://arxiv.org/abs/1711.03953)
>>>>>>> aa18f8da05c21bbbfcbb294af8853ef076a4af06

## Data

- <a id="leipzig"></a>Leipzig Corpora Collection,
  [wortschatz.uni-leipzig.de](https://wortschatz.uni-leipzig.de/en/) —
  normed-size corpora of 10k to 1M sentences per language, identical format
  across languages, sentence-split and cleaned, CC BY. The 100k-sentence
  packages are around 12–15 MB each and well suited to tokenizer
  experiments
- <a id="opus"></a>OPUS / Europarl, [opus.nlpl.eu](https://opus.nlpl.eu/) —
  parallel corpora, useful when comparing tokenizer behaviour across
  languages on identical content
