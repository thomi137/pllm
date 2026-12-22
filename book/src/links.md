<!-- markdownlint-disable MD041 MD053 -->
<!--
  Every URL the book cites, once. Each chapter that cites ends with an
  include directive for this file; a definition renders as nothing, so the
  chapter shows only its own text. In the text: [Vaswani et al. 2017][vaswani2017].
  The bibliography (references.md) uses the same labels.

  One blank line between every definition, deliberately: CommonMark only
  treats a `[label]: url` line as a link reference definition if it parses
  cleanly in isolation. Definitions placed back to back with no blank line
  are one block, and if the first line in that block fails to parse (a
  stray character, an unbalanced paren), pulldown-cmark drops the whole
  block back to a literal paragraph -- not just the one bad line, every
  definition after it too, silently, with no build error. This happened
  here: rumelhart1986 had a trailing `)` with no matching `(`, which
  silently broke every reference in the whole file. Blank lines make each
  definition its own block, so one bad line can only break itself.
-->

[rumelhart1986]: https://nature.com/articles/323533a0

[gage1994]: https://web.archive.org/web/20241215200239/https://www.drdobbs.com/article/print?articleId=184402829

[vaswani2017]: https://arxiv.org/abs/1706.03762

[bahdanau2014]: https://arxiv.org/abs/1409.0473

[sennrich2016]: https://arxiv.org/abs/1508.07909

[radford2019]: https://openai.com/index/better-language-models/

[mikolov2013]: https://arxiv.org/abs/1301.3781

[ba2016]: https://arxiv.org/abs/1607.06450

[he2015]: https://arxiv.org/abs/1512.03385

[hendrycks2016]: https://arxiv.org/abs/1606.08415

[kingma2014]: https://arxiv.org/abs/1412.6980

[loshchilov2017]: https://arxiv.org/abs/1711.05101

[bachlechner2020]: https://arxiv.org/abs/2003.04887

[su2021]: https://arxiv.org/abs/2104.09864

[press2016]: https://arxiv.org/abs/1608.05859

[cybenko1989]: https://doi.org/10.1007/BF02551274

[baurstrassen1983]: <https://doi.org/10.1016/0304-3975(83)90110-X>

[griewank2008]: https://doi.org/10.1137/1.9780898717761

[maclaurin2015]: https://indico.ijclab.in2p3.fr/event/2914/contributions/6483/subcontributions/180/attachments/6060/7185/automl-short.pdf

[maclaurin2015-code]: https://github.com/HIPS/autograd

[yang2018]: https://arxiv.org/abs/1711.03953

[elhage2021]: https://transformer-circuits.pub/2021/framework/

[phuong2022]: https://arxiv.org/abs/2207.09238

[clark2019]: https://arxiv.org/abs/1906.04341

[karpathy-zero-to-hero]: https://github.com/karpathy/nn-zero-to-hero

[karpathy-nanogpt]: https://github.com/karpathy/nanoGPT

[alammar2018]: https://jalammar.github.io/illustrated-transformer/

[leipzig]: https://wortschatz.uni-leipzig.de/en/

[opus]: https://opus.nlpl.eu/

[gutenberg]: https://www.gutenberg.org/

[ney1994]: https://www.sciencedirect.com/science/article/abs/pii/S0885230884710011

[kneser1995]: https://doi.org/10.1109/ICASSP.1995.479394

[chen1999]: https://doi.org/10.1006/csla.1999.0128

[goodman2001]: https://arxiv.org/abs/cs/0108005
