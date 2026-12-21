# Experiments

Each section below asks one question of a trained model, answers it with
one number and one figure, and says what the number does and does not show.
Every number can be produced again: each section carries the exact commands,
the raw results are in `book/src/data/`, and

```sh
cargo run -p pllm-plot -- .
```

redraws every figure on this page from those CSVs. The `plot` crate uses
only the standard library; `--transparent` drops the white background.

**Conventions for all sections.**

- `pllm` is the release binary: `cargo build --release`, then
  `target/release/pllm`. The two experiment programs are examples in the
  model crate and are run through `cargo run --release -p pllm-model
  --example …`.
- Unless a section says otherwise (E6 does), a run is the default `pllm train`:
  $C = 256$, $T = 64$, 4 heads, batch 32, 1500 steps, AdamW at
  $10^{-3}$, BPE with 900 merges ($V = 1156$), on the German Leipzig news
  corpus.
- Every training configuration was run **twice**, except the two long
  runs of E6. candle cannot seed its
  CPU random generator, so two runs with the same settings start from
  different weights (see [measuring](measuring.md)). The *noise* of a
  configuration is $|a - b|$ between its two runs; a difference between
  configurations counts only when it is more than twice the noise.
- Losses are val losses in nats per token unless marked as
  [bits per byte](bits-per-byte.md).
- The runs were made three at a time on one 16-thread laptop CPU. Losses are
  unaffected by that; the seconds per step in the logs are not comparable
  with the 2.19 s/step of [measuring](measuring.md) and are not used here.

The training runs of E1 to E5 were these loops (corpus and merge table as
in [the command line](cli.md)):

```sh
D=data/deu_news_2025_100K-sentences.txt
for L in 0 1 2 4; do for R in a b; do
  pllm train $D --merges-file out/bpe-de.txt --n-layer $L \
       --out out/m6/ckpt/depth-L$L-$R --log out/m6/logs/depth-L$L-$R.csv
done; done
for C in 32 64 128 512; do for R in a b; do
  pllm train $D --merges-file out/bpe-de.txt --n-layer 0 --n-embd $C \
       --out out/m6/ckpt/width-C$C-$R --log out/m6/logs/width-C$C-$R.csv
done; done
```

`--log` writes one CSV row per evaluation: `step,train,val,secs_per_step`.
Those files are in `book/src/data/runs/`.

## E1. What temperature does

**Question.** [Sampling](sampling.md) divides the logits by a temperature
$\tau$ before the softmax. Does some $\tau \neq 1$ make the model a better
predictor, or does $\tau$ only change how text *looks*?

**Setup.** One fixed model, the four-block run `depth-L4-a` (val 3.987 at
step 1500). Nothing is retrained; only the sampler moves.

```sh
cargo run --release -p pllm-model --example sampler_experiments -- \
    out/m6/ckpt/depth-L4-a/best data/deu_news_2025_100K-sentences.txt out/m6/sampler
```

Two measurements:

- **Loss against $\tau$.** On the same 50 val batches of $32 \times 64$
  windows (102,400 predictions), the cross-entropy of
  $\mathrm{softmax}(z / \tau)$ for $\tau$ from 0.30 to 2.00.
- **Repetition.** 40 prompts of 8 val tokens, each continued for 200 tokens
  by each sampler, all draws from the same seed. The measure is the share of
  4-grams in a continuation that already occurred earlier in it. The same
  measure on the 200 real val tokens that follow each prompt is the bar to
  read against.

**Number.** The loss is 3.995 at $\tau = 1$ and lowest, 3.990, at
$\tau = 1.05$. Greedy decoding ($\tau = 0$) repeats **72.9 %** of its
4-grams; real text repeats 4.7 %.

<img class="fig-light" src="img/m6-temperature.svg" alt="Val loss against temperature: 7.54 at τ = 0.3, falling steeply to a minimum of 3.990 at τ = 1.05 (3.995 at τ = 1), then rising gently to 4.52 at τ = 2.">
<img class="fig-dark" src="img/m6-temperature-dark.svg" alt="Val loss against temperature: 7.54 at τ = 0.3, falling steeply to a minimum of 3.990 at τ = 1.05 (3.995 at τ = 1), then rising gently to 4.52 at τ = 2.">

| $\tau$ | 0.3 | 0.5 | 0.75 | 1.0 | 1.05 | 1.25 | 1.5 | 1.75 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|
| val loss | 7.536 | 5.111 | 4.207 | 3.995 | **3.990** | 4.033 | 4.172 | 4.346 | 4.525 |

<img class="fig-light" src="img/m6-repetition.svg" alt="Share of repeated 4-grams by sampler: greedy 72.9 %, τ 0.25 10.0 %, real text 4.7 %, τ 0.5 1.5 %, everything from τ 0.75 up, top-k 40 and top-p 0.9 below 0.3 %.">
<img class="fig-dark" src="img/m6-repetition-dark.svg" alt="Share of repeated 4-grams by sampler: greedy 72.9 %, τ 0.25 10.0 %, real text 4.7 %, τ 0.5 1.5 %, everything from τ 0.75 up, top-k 40 and top-p 0.9 below 0.3 %.">

| sampler | repeated 4-grams |
|---|---|
| real text | 4.73 % |
| greedy | **72.91 %** |
| $\tau = 0.25$ | 10.04 % |
| $\tau = 0.5$ | 1.55 % |
| $\tau = 0.75$ | 0.23 % |
| $\tau = 1.0$ | 0.05 % |
| $\tau = 1.25$ | 0.03 % |
| $\tau = 1.5$ | 0 % |
| top-$k$ 40 | 0.05 % |
| top-$p$ 0.9 | 0.10 % |

**Conclusion.** The model is calibrated: dividing the logits by anything
other than about 1 makes the predictions worse, sharply below 1 (7.5 at
$\tau = 0.3$) and gently above. The gain at 1.05 is 0.005 nats, a model
very slightly over-confident; it is not worth acting on. So $\tau$ is not
a way to make the model more right; it trades the model's own distribution
for a sharper or flatter one.

What the sharper one costs shows in the repetition bars. Greedy picks the
most likely token every time and falls into a loop within a sentence or two:

> Derzeit- und Belgiefererhöhung, die sich die Feuerwehren. Die Polizei ist
> die Feuerwehren, dass die Feuerwehren, dass die Feuerwehren, die sich die
> Feuerwehren. …

Between $\tau = 0.25$ (10 %) and $\tau = 0.5$ (1.5 %) the samplers cross the
real-text line. From $\tau = 0.5$ up the model repeats *less* than real
text: it no longer loops, and it also no longer repeats a name or a phrase
the way a news article does. Top-$k$ 40 and top-$p$ 0.9 at $\tau = 1$ sit
with plain sampling.

**Caveat.** One model, one corpus, one prompt length. The repetition
measure counts token 4-grams, so it sees loops and not, for instance, a
sentence that contradicts itself. Text that repeats little is not thereby
good text: at $\tau = 1$ the samples are fluent-looking German-shaped
nonsense ("Der reutuellende Trehlennen, dere volle Bühne …").

## E2. How big is the nucleus?

**Question.** Top-$k$ keeps a fixed number of candidates; top-$p$ keeps
however many it takes to reach probability $p$. If the number top-$p$ needs
varies a lot from position to position, a fixed $k$ is the wrong shape of
cut.

**Setup.** Same model, same 102,400 val positions, $\tau = 1$, the same
command as E1. At each position, count the tokens in the smallest set
whose probability reaches $p = 0.9$ (`sampling::nucleus_len`).

**Number.** Only **26.6 %** of positions need 40 tokens or fewer. The most
common size is 129 to 256 tokens; 3 % of positions need a single token.

<img class="fig-light" src="img/m6-nucleus.svg" alt="Nucleus sizes at p = 0.9 over 102,400 positions: 3.0 % need one token, the share grows with size to a peak of 36.2 % at 129 to 256 tokens, 1.4 % need 257 to 512, none more.">
<img class="fig-dark" src="img/m6-nucleus-dark.svg" alt="Nucleus sizes at p = 0.9 over 102,400 positions: 3.0 % need one token, the share grows with size to a peak of 36.2 % at 129 to 256 tokens, 1.4 % need 257 to 512, none more.">

| tokens in the nucleus | positions | share |
|---|---|---|
| 1 | 3,121 | 3.0 % |
| 2 | 1,301 | 1.3 % |
| 3–4 | 2,176 | 2.1 % |
| 5–8 | 2,552 | 2.5 % |
| 9–16 | 3,951 | 3.9 % |
| 17–32 | 8,122 | 7.9 % |
| 33–64 | 16,278 | 15.9 % |
| 65–128 | 26,357 | 25.7 % |
| 129–256 | 37,089 | **36.2 %** |
| 257–512 | 1,453 | 1.4 % |
| 513 or more | 0 | 0 % |

**Conclusion.** The spread is two orders of magnitude, so no single $k$
fits. A $k$ of 40 cuts off part of the top 90 % at three positions out of
four, while at the confident positions it still lets in 39 tokens that the
model gives almost nothing. Top-$p$ adapts per position, which is why it is
the usual default. The figure also says something about this model rather
than about samplers: at most positions it is genuinely unsure, spreading 90
% of its belief over a hundred or more of its 1156 tokens. That is what a
val loss of 3.99 ($e^{3.99} \approx 54$ effective choices) looks like
position by position.

**Caveat.** The sizes depend on the model. A better model has smaller
nuclei; the conclusion about the *spread* is the one expected to carry over.

## E3. Does width limit the output?

**Question.** A model whose last layer reads a $C$-dimensional vector can
only produce log-probability tables of rank about $C + 1$ ([Yang et al. 2018][yang2018],
the *softmax bottleneck*). [Measuring](measuring.md) left open whether that
limit binds here. With zero blocks the model is a bigram that has to pass
through a $C$-wide vector, so the limit, if any, shows most plainly there.

**Setup.** Zero blocks (`--n-layer 0`), $C \in \{32, 64, 128, 256, 512\}$,
two runs each; $C = 256$ is the pair `depth-L0-a/b` from E5. The training
loop at the top of the page, second loop.

**Number.**

| $C$ | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| val, run a | 4.959 | 4.756 | 4.631 | 4.550 | 4.547 |
| val, run b | 4.969 | 4.748 | 4.637 | 4.563 | 4.555 |
| mean | 4.964 | 4.752 | 4.634 | 4.556 | 4.551 |
| noise $\lvert a - b \rvert$ | 0.010 | 0.008 | 0.007 | 0.013 | 0.008 |

<img class="fig-light" src="img/m6-width.svg" alt="Width sweep at zero layers: mean val loss 4.964 at C = 32, 4.752 at 64, 4.634 at 128, 4.556 at 256, 4.551 at 512.">
<img class="fig-dark" src="img/m6-width-dark.svg" alt="Width sweep at zero layers: mean val loss 4.964 at C = 32, 4.752 at 64, 4.634 at 128, 4.556 at 256, 4.551 at 512.">

**Conclusion.** The bottleneck is real and it binds below $C = 256$. Each
halving of $C$ from 256 down costs 0.08, 0.12, then 0.21 nats, all ten to
twenty times the noise. From 256 to 512 the gain is 0.005, below twice the
noise of either pair (0.016 and 0.026): not measured. At this corpus size, a
rank of about 257 is enough to hold what the bigram statistics say. The M3
bigram, which learns the full $V \times V$ table of rank 1156, settled at
4.58 with its own training settings; it does no better.

**Caveat.** This answers the question for the zero-block model. Whether the
same 256 is enough for the four-block model, whose output has more to say,
would need a width sweep at four blocks, which was not run.

## E4. German against English

**Question.** Is German harder to model than English for this
architecture? Per-token losses cannot answer that: the two tokenizers cut
text into pieces of different length. Bits per byte can, since both
corpora are then measured in the same unit, UTF-8 bytes of val text.

**Setup.** The English Leipzig news corpus of the same year and size
(`eng_news_2025_100K`, 12.5 MB against 11.5 MB), its own tokenizer with the
same 900 merges, and the same model at zero and at four blocks, two runs
each. The German side is the pairs `depth-L0-a/b` and `depth-L4-a/b` of E5.
`corpus_compare` scores each checkpoint on 100 fresh val batches (so its
losses differ slightly from the last row of the training log, which uses
20).

```sh
E=data/eng_news_2025_100K-sentences.txt
pllm tokenize $E --merges 900 --out out/bpe-en.txt
for L in 0 4; do for R in a b; do
  pllm train $E --merges-file out/bpe-en.txt --n-layer $L \
       --out out/m6/ckpt/en-L$L-$R --log out/m6/logs/en-L$L-$R.csv
done; done

cargo run --release -p pllm-model --example corpus_compare -- de \
    data/deu_news_2025_100K-sentences.txt \
    out/m6/ckpt/depth-L0-a/best out/m6/ckpt/depth-L0-b/best \
    out/m6/ckpt/depth-L4-a/best out/m6/ckpt/depth-L4-b/best  > de.csv
cargo run --release -p pllm-model --example corpus_compare -- en $E \
    out/m6/ckpt/en-L0-a/best out/m6/ckpt/en-L0-b/best \
    out/m6/ckpt/en-L4-a/best out/m6/ckpt/en-L4-b/best        > en.csv
```

Bits per byte is the val loss converted from nats per token to bits per
byte of the same text:

$$
\text{bits/byte} = \frac{\text{loss} \cdot \text{tokens}}{\ln 2 \cdot \text{bytes}}
$$

**Number.**

| | German | English |
|---|---|---|
| bytes per token | 2.64 | 2.61 |
| tokens per word | 2.69 | 2.31 |
| unigram, bits/byte | 3.39 | 3.39 |
| 0 blocks, val loss (nats/token) | 4.567 | 4.566 |
| 0 blocks, bits/byte | 2.497 ± 0.007 | 2.525 ± 0.002 |
| 4 blocks, val loss (nats/token) | 3.981 | 3.921 |
| 4 blocks, bits/byte | **2.177** ± 0.015 | **2.168** ± 0.008 |

(± is the noise $|a - b|$ of the pair; the losses are means of two runs.)

<img class="fig-light" src="img/m6-corpus.svg" alt="Bits per byte, German against English: unigram 3.39 and 3.39, 0 blocks 2.50 and 2.52, 4 blocks 2.18 and 2.17.">
<img class="fig-dark" src="img/m6-corpus-dark.svg" alt="Bits per byte, German against English: unigram 3.39 and 3.39, 0 blocks 2.50 and 2.52, 4 blocks 2.18 and 2.17.">

**Conclusion.** At four blocks the two languages cost the same: 2.177
against 2.168 bits per byte, a difference of 0.009 where the rule asks for
more than 0.030. The per-token losses would have said otherwise: 3.981
against 3.921 makes English look 0.06 nats easier, but each German token
carries slightly more text (2.64 bytes against 2.61), and per byte the gap
disappears. That is the reason the unit matters.

Where German differs is in *words*: 2.69 tokens per word against 2.31.
German words are longer (compounds such as *Feuerwehren*,
*Bundesregierung*), so 900 merges cover fewer of them whole. This model
does not mind, because it never sees a word, only bytes and tokens. At zero
blocks German is a little ahead (0.028 bits per byte, just above twice the
noise); English then gains slightly more from the four blocks. Both
differences are small enough that they should not carry an argument.

**Caveat.** One corpus per language, both news from one year, so this
compares two news corpora as much as two languages. The unigram line is
approximate: it is computed from token frequencies on the train split and
converted with the val split's bytes per token. The tokenizer was trained
on each corpus separately with the same number of merges, which is the fair
setting here but not the only one.

## E5. What depth buys

**Question.** How much does each added block lower the loss, and is the
gain spread evenly or front-loaded?

**Setup.** $n_\text{layer} \in \{0, 1, 2, 4\}$ at $C = 256$, two runs each,
same data, same 1500 steps, a constant learning rate. The training loop at
the top of the page, first loop.

**Number.** Val loss after 1500 steps:

| blocks | 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| run a | 4.550 | 4.288 | 4.249 | 3.987 |
| run b | 4.563 | 4.290 | 4.146 | 3.967 |
| mean | 4.556 | 4.289 | 4.197 | 3.977 |
| noise $\lvert a - b \rvert$ | 0.013 | 0.001 | **0.103** | 0.020 |

<img class="fig-light" src="img/m6-depth.svg" alt="Val loss by depth over 1,500 steps: final mean 4.556 with 0 blocks, 4.289 with 1, 4.197 with 2, 3.977 with 4; only 0 blocks stays near the bigram line at 4.58.">
<img class="fig-dark" src="img/m6-depth-dark.svg" alt="Val loss by depth over 1,500 steps: final mean 4.556 with 0 blocks, 4.289 with 1, 4.197 with 2, 3.977 with 4; only 0 blocks stays near the bigram line at 4.58.">

**Conclusion.** The first block buys 0.27 nats; the next three together buy
0.31. A single block is the step from "the previous token" to "any of the
last 64 tokens", and nothing after it is as large. The four-block total, 0.58, agrees
with the $\Delta_\text{blocks} = 0.60$ of [measuring](measuring.md), measured
in a different session on different random weights.

Between one and two blocks, and between two and four, the rule cannot
decide: the two-block pair disagrees by 0.10, so any gain to or from it
needs more than 0.21. The reason for the disagreement shows in the curves.
Every model with at least one block **stalls between steps 500 and 750**,
close to the bigram's 4.58 (one block 4.649 → 4.642, two blocks 4.60 →
4.60, four blocks 4.561 → 4.500), and then falls again. The zero-block
model, which has nothing more to learn than the bigram, shows no stall. The
two two-block runs agree to 0.002 up to step 500 and leave the stall at
different times: run b is already falling at 750, run a only after it.

The learning rate is constant, so the stall is not the schedule. The
likely reading is that the blocks first learn what the bigram knows and
only then learn to use the context; that reading fits the curves but has
not been tested here.

**Caveat.** 1500 steps is a fixed budget, not convergence: the deeper
models are still falling at the end and would likely pull further ahead.
The evaluation every 250 steps is coarse, so "between 500 and 750" is as
precise as the stall can be located. A third run of each configuration
would settle whether the two-block pair's 0.10 is typical or one unlucky
pair.

## E6. News against novels

**Question.** Does the same model predict novels better than news? And does
the answer survive a longer training run?

**Setup.** The novels are 19 German works, from Keller to Kafka and Thomas
Mann, 9.6 MB in one file. Validation is on two whole books that neither the
model nor the tokenizer has seen, *Effi Briest* and *Die Verwandlung*,
for the reason given in [What to hold out](data.md#what-to-hold-out). The
news side is the corpus of E1 to E5. Two comparisons:

- **Short, same vocabulary size.** 900 merges on each corpus, 1500 steps,
  two runs each. The news pair is `depth-L4-a/b` of E5.
- **Long.** 10,000 steps, one run each. The news run uses 2000 merges
  ($V = 2256$), the novels run 900 ($V = 1156$), so only bits per byte can
  compare them. Novels run a is the first 1500 steps of the long novels run:
  the learning rate is constant, so a longer run begins exactly like a
  shorter one.

```sh
N=data/deu_news_2025_100K-sentences.txt
pllm tokenize data/train.txt --merges 900  --out data/bpe-de.txt
pllm tokenize $N             --merges 2000 --out out/bpe-de-2000.txt

# novels: the long run, whose first 1500 steps are run a, then run b
pllm train data/train.txt --val-file data/val.txt --merges-file data/bpe-de.txt \
     --steps 10000 --out out/ckpt-lit   --log out/run-lit.csv
pllm train data/train.txt --val-file data/val.txt --merges-file data/bpe-de.txt \
     --steps 1500  --out out/ckpt-lit-b --log out/run-lit-b.csv
# news: the long run
pllm train $N --merges-file out/bpe-de-2000.txt \
     --steps 10000 --out out/ckpt-10000 --log out/run-10000.csv
```

Both long runs were really made in two parts, 3000 steps and then
`--resume` to 10,000, which gives the same result as one run. The losses
are those of the training log. (The news log's first 3000 steps were kept
only as printed output, so `news-V2256.csv` has four decimals there and no
timings.)

**Number.** The short comparison, at step 1500:

| | News | Novels |
|---|---|---|
| bytes per token | 2.64 | 2.79 |
| run a, val loss (nats/token) | 3.987 | 3.964 |
| run b, val loss (nats/token) | 3.967 | 3.961 |
| mean, val loss (nats/token) | 3.977 | 3.963 |
| run a, bits/byte | 2.180 | 2.051 |
| run b, bits/byte | 2.169 | 2.050 |
| mean, bits/byte | **2.174** | **2.051** |
| noise $\lvert a - b \rvert$ | 0.011 | 0.001 |

The long runs:

| | News, $V = 2256$ | Novels, $V = 1156$ |
|---|---|---|
| bytes per token | 3.10 | 2.79 |
| best val loss (nats/token) | 3.971 | 3.456 |
| best, bits/byte | **1.850** (step 9250) | **1.789** (step 9500) |
| step 10,000, bits/byte | 1.867 | 1.798 |
| train/val gap at step 10,000 (nats/token) | 0.74 | 0.45 |

<img class="fig-light" src="img/e6-news-novels.svg" alt="Bits per byte over 10,000 steps: the novels curve lies below the news curve at every evaluation after step 0 and ends at 1.798 against 1.867; both flatten towards the end.">
<img class="fig-dark" src="img/e6-news-novels-dark.svg" alt="Bits per byte over 10,000 steps: the novels curve lies below the news curve at every evaluation after step 0 and ends at 1.798 against 1.867; both flatten towards the end.">

**What it sounds like.** The novels model at two points of the long run,
with the same prompt, seed and sampler ($\tau = 0.8$, top-$p$ 0.9). At step
3000:

```text
Der
Daumer werden kann, die Atdit, die von der erste Schneelknechtungen,
verbietenen Augenblicksfällig an der Hand lag. Dann er bleich
erzählte, daß er zuerst die Gebärde, in denen nicht zu sagen, der
drückte sein Unterantwort, das mit ihr aufgeschlossen wandelte er ihr
Mitter auf dem Werkmal, der den Morgen der Ton von
unstehen und suchte, in seinem Säulen der richtige Aufbruch des
Zahnsäumens. [...]
```

At step 9500, the best checkpoint:

```text
Der
Friede des Verlangens war, einfach mit Glasscheibe, verborgene
Menge, die wir uns nicht finden, meinetwegen tat über das Talent!"
Eine Erlebnis befinde mich auch, daß ich zu einem Weilchen von
Morgensrätenstab gesteckt habe, daß alles nur die Türe gesehen, die
damals innerlich, da ich versammelt habe.
Was für ein mal wiederkam und sanft und verliebt wurde. Es war dasselbe
Weihnachtssonneur, und ich war von meiner Neigung
bescheiden [...]
```

The early sample is full of words that do not exist (*Schneelknechtungen*,
*Zahnsäumens*); the later one has few (*Morgensrätenstab*,
*Weihnachtssonneur*), and its phrases hold together for longer. Neither
means anything. The line breaks are learned too: the books are wrapped at
about 70 characters, and the model wraps its own text. One sample each is an
illustration, not a measurement.

**Conclusion.** With the same vocabulary size and the same 1500 steps, the
novels cost 2.051 bits per byte against 2.174 for news: 0.124 less, about
6%. The larger noise is 0.011, so the rule asks for more than 0.022,
and the difference counts.

The raw losses would have hidden it. 3.963 against 3.977 nats per token
is a difference of 0.014, within the noise of the news pair. But a novels
token covers 2.79 bytes and a news token 2.64: for the same price per token,
the novels model predicts more text.

In the long runs the novels stay ahead, by 0.061 bits per byte at the best
checkpoints, about 3%. Raw losses would have said 3.971 against 3.456, a
lead of 13%. Most of that is the vocabulary: a token of the news model
carries 3.10 bytes and one of the novels model 2.79, so each is a bigger
guess.

Both curves go flat. Averaged over four evaluations at a time, the novels
loss fell by 0.040 nats, then 0.015, then 0.003, up to step 10,000, while
the train loss kept falling. More steps at this learning rate would mostly
widen the gap between train and val.

**What it means in practice.** None of this ranks the two corpora. It says
that the choice of corpus decides what the same training time buys. The
novels model is below the news pair's final 2.174 by step 1000 in both runs
(2.146 and 2.142), a third of the steps earlier. In the long runs it first
passes the news model's best value, 1.850 at step 9250, at step 5250. The
second comparison is the weaker one: one run each, and different vocabulary
sizes.

**Caveat.** The long comparison is one run per corpus, with no noise
estimate, and the vocabulary sizes differ. Bits per byte makes the units
equal, not the models. In both comparisons the val texts differ, so a
lower number can mean easier text as much as a better model. The novels are
also validated on two books only, and Fontane and Kafka both have other
books in the training set: the books are unseen, the authors are not.

## E7. Counting against attention

**Question.** How far does counting get? An n-gram model sees the last
$n - 1$ tokens and knows only contexts it has seen verbatim. Does a longer
context keep paying, and how far is the best count from the transformer?

**Setup.** The novels of E6: train on `data/train.txt`, validate on the two
held-out books, the same 900-merge table. The counted, Kneser-Ney smoothed
models of [n-grams](ngram.md) for $n = 2, 3, 4, 5$, measured like the
transformer: the same 20 batches of $32 \times 64$ windows a training run
draws at step 0. Counting is deterministic, so there is one run per $n$
and the only noise is the choice of windows.

```sh
for N in 2 3 4 5; do
  pllm train data/train.txt --val-file data/val.txt \
       --merges-file data/bpe-de.txt --ngram $N --out out/ngram-$N
done
```

**Number.** PENDING: the four runs.

| | train (nats/token) | val (nats/token) | val, bits/byte |
|---|---|---|---|
| $n = 2$ | PENDING | PENDING | PENDING |
| $n = 3$ | PENDING | PENDING | PENDING |
| $n = 4$ | PENDING | PENDING | PENDING |
| $n = 5$ | PENDING | PENDING | PENDING |
| transformer, 1500 steps, mean of two runs (E6) | | 3.963 | 2.051 |
| transformer, best of 10,000 steps (E6) | | 3.456 | 1.789 |

**Conclusion.** PENDING.

**Caveat.** PENDING.

{{#include links.md}}
