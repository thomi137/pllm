# Data: what the model learns from

Everything before this chapter was about the model. This one is about the
text: which corpora the book uses, how they are cleaned, which part is kept
back for validation, and the unit in which results on different texts can
be compared.

## Two corpora

| | News | Novels |
|---|---|---|
| source | [Leipzig Corpora Collection][leipzig], German news 2025 | [Project Gutenberg][gutenberg], 21 German works |
| unit | 100,000 unrelated sentences | whole books |
| size | 11.5 MB | 9.6 MB to train on, 0.7 MB held out |
| language | today's, *dass* | from Keller and Storm to Kafka and Thomas Mann, *daß* |
| line breaks | after every sentence | inside sentences, at about 70 characters |

Unless a chapter says otherwise, its numbers come from the news corpus. The
novels came later, and most of this chapter exists because of them: a
corpus of books raises questions that a list of sentences does not.

Both are small. A few megabytes are what a laptop can train on in hours, and
enough to learn spelling, common words and the shape of a clause.

## Cleaning, and a lesson from a real bug

The first run of the [bigram model](bigram.md) scored validation 4.35 —
*better* than the final 4.58 — and its samples were full of digits and tab
characters:

```
Derzeitignellezer, die Mutter-Plagewandstützt. 73	Diese, die Geflipe
```

The Leipzig corpus stores one sentence per line as `id<TAB>sentence`. The
tokenizer had been trained on cleaned text, the model on raw text. Sentence
numbers became frequent tokens, and predicting a number after a tab is easy
— which is exactly why the loss looked better.

> A loss that improves for an unknown reason is a bug report, not a result.

The cleaning now happens inside the tokenizer, so the merge table and every
model see the same text: ids and tabs go, blank lines go, line breaks stay.

The only reason it was caught is that the samples were readable. Always look
at the output, not only at the number.

## What to hold out

Where the cut goes decides what the validation loss measures.

For the news corpus, the last 10% is a fair sample. Its lines are 100,000
unrelated sentences, so the tail is the same kind of text as the rest, and
no sentence in it continues one from the training split.

A corpus of novels is different. Joined into one file and cut at 90%, the
validation split is the end of whichever books come last. The model has
trained on the beginning of one of them: its characters, its places, its
author's favourite turns. The loss then partly measures how well the model
remembers that book, and it comes out too low.

So with books, whole books are held out. Of the 21 novels and novellas, two,
Fontane's *Effi Briest* and Kafka's *Die Verwandlung*, are validation only:

| | works | bytes |
|---|---|---|
| training | 19 | 9,619,167 |
| validation | 2 | 726,231 (7.0%) |

Two books rather than one, so that a single style does not decide the
number, and two authors for the same reason. What this measures is prose
from *books* the model has never seen, not from *authors* it has never
seen: other works by Fontane and Kafka are in the training split.

The held-out text has to stay out of the tokenizer as well. The merge table
is learned from text too. If it has seen the validation books, their
frequent words have already become single tokens, and the validation loss
profits from text that was supposed to be unseen. This leak is easy to miss
because building the merge table does not look like training.

Two things that matter less than they seem to:

- **Joining files creates false neighbours.** The last token of one book is
  followed by the first of the next. A window of $T$ tokens crosses a given
  seam from at most $T$ starting positions. With 18 seams and $T = 64$, that
  is at most 1152 windows out of about 3.5 million, or 0.03%.
- **The merge table hardly notices the seams either.** 18 byte pairs out of
  9.6 million cannot change which pair is the most frequent.

[Running it](cli.md#validating-on-other-text) shows the commands.

## Bits per byte

A new corpus brings a new merge table, and the loss in nats per token then
changes its meaning: longer tokens are fewer and harder to predict. Loss
values from two corpora, or two vocabulary sizes, cannot be compared
directly. Divided by the bytes they cover, they can:

$$
\text{bits per byte} = \frac{L \cdot n_{\text{tokens}}}{\ln 2 \cdot n_{\text{bytes}}}
$$

Both counts are taken on the validation text. This is the
[compression view](loss.md#two-readings-of-the-number) of the loss in its
usual unit: how many bits the model needs for each byte of text.
`pllm train` prints it next to every validation loss,
[E4](experiments.md#e4-german-against-english) uses it to compare German
with English, and [E6](experiments.md#e6-news-against-novels) to compare
news with novels.

### Why fewer is better

A token to which the model gave probability $p$ costs $-\log_2 p$ bits to
write down. A certain prediction costs nothing, a coin flip one bit, a
1-in-1000 surprise about ten. Bits per byte is the total bill divided by the
length of the text, so it falls only if the model puts more probability on
what actually came next.

### Reference points

| | bits/byte |
|---|---|
| plain file, no model | 8 |
| untrained model, all 1156 tokens equally likely (novels) | 3.65 |
| token frequencies only, no context (German news) | 3.39 |
| the best model of E6 (novels) | 1.79 |

The untrained model already beats the plain file, and that gain belongs to
the tokenizer: one token covers 2.79 bytes on average, and choosing among
1156 tokens costs $\log_2 1156 \approx 10.2$ bits where 2.79 plain bytes cost
22.3.

At 1.79 bits per byte, the two validation books would shrink from 724 kB to
about 162 kB, not counting the model itself. The floor is not 0: text is
never fully predictable, and on average no model can beat the true
uncertainty of the language. The number also only counts on text the model
has not seen. A model that had memorised its training text would need almost
no bits for it, and would have learned nothing about German.

The unit is comparable, but the texts may still differ in difficulty. A
lower value on novels than on news can mean a better model or easier text.

## What the corpus buys

"Which corpus is better?" has no answer here: each model is measured on its
own kind of text. A more modest question does have one. **For the same
training time, how far does each corpus take the model?**

Same model, same vocabulary size, same batches of $32 \times 64$ tokens, so
every step costs the same. After 1500 steps the news model needs 2.174 bits
for a byte of unseen news. The novels model needs less than that for a byte
of unseen novels after 1000 steps, in both of its runs: a third of the
training time saved.

The time available on a laptop is fixed, so the corpus is a choice with
consequences, like the width or the depth of the model.
[E6](experiments.md#e6-news-against-novels) has the measurements and the long runs.

{{#include links.md}}
