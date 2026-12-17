# Tokenization: byte-pair encoding

## The problem

Text must become a finite set of integers. Three naive approaches all fail:

| Approach | Vocabulary | Sequence length | Failure |
|---|---|---|---|
| Word-level | 500k+ | short | unknown words are lost; typos are lost |
| Character-level | ~150 | long | attention costs $\mathcal{O}(T^2)$ |
| Byte-level | 256 | longer | same, worse for non-ASCII |

Byte-pair encoding is the compromise: start from bytes, so that every
possible input is encodable and there is no unknown-token symbol, then let
the corpus decide which byte sequences are frequent enough to deserve an id
of their own.

Typical result: 30k–100k vocabulary entries at roughly four bytes per token.

BPE began as a compression algorithm ([Gage 1994][gage1994]) and was adapted to
neural machine translation by
[Sennrich, Haddow & Birch (2016)][sennrich2016].

## Training the merge table

Four steps in a loop:

1. count all adjacent pairs in the corpus
2. take the most frequent pair
3. assign it a new id and replace every occurrence
4. record the rule; return to 1

Stop when the target vocabulary size is reached. This is statistics, not
machine learning — no gradients are involved, and the same table could be
produced by two nested loops.

The critical property is that **merges build on each other**. After merging
`(l,i)` into `li`, the pair `(li,e)` exists where it did not before. The
ranking from round 0 is already wrong after round 0, which is why counts
must be recomputed every round, and why the resulting list of rules is not a
frequency ranking but a history.

Worked on `"lieber lieben liebe"`:

| Round | Winning pair | Existed before? |
|---|---|---|
| 0 | `(l,i)` → `li` | yes |
| 1 | `(li,e)` → `lie` | no — created by round 0 |
| 2 | `(lie,b)` → `lieb` | no — created by round 1 |
| 3 | `(lieb,e)` → `liebe` | no — created by round 2 |

Exactly one pair wins per round. The losers do not simply get their turn
later: after the winning merge the corpus has changed, so a runner-up may
have fewer occurrences, may have vanished entirely, or may be overtaken by a
pair that did not exist a moment earlier. Anything that never reaches first
place before the merge budget runs out never enters the vocabulary at all.

Note also that `lieb` survives. It disappears from the corpus only where an
`e` followed; elsewhere it remains a token in its own right. The vocabulary
grows monotonically and never loses an entry.

## What it does and does not discover

This is why BPE appears to discover morphology: stems and suffixes coexist
in the vocabulary, and context decides which is used.

It discovers nothing of the kind. It counts frequencies. Frequent byte
sequences in natural language happen to be stems and affixes, because those
are reused. The algorithm has no concept of word, morpheme or grammar — a
German merge table contains `" f"` and `"."` alongside `"ung"` and `"sch"`,
and will happily split `Fenster` into `Fen` + `ster`.

It will also fail to relate `gehen` and `ging`: different bytes, different
tokens, no connection.

## Encoding

Encoding applies the learned rules, and here is the one subtlety that breaks
naive implementations:

> Training picks the **most frequent** pair. Encoding picks the pair with the
> **lowest rank**.

Rank is the order in which a rule was learned. Rule 128 may require a token
that rule 56 produces, so applying rules out of order either makes later
rules inapplicable or produces a segmentation that never occurred during
training. The model would then see token combinations it never learned.

Crucially, `decode(encode(x)) == x` still holds in that case. A round-trip
test does not catch the bug; only model quality suffers.

Worked example, encoding `" für"` with the table below:

```
start:        [32, 102, 195, 188, 114]
pass 1:       rules at line 16 and 56 apply; line 16 wins (lower rank)
              [32, 102, 271, 114]
pass 2:       lines 56 and 73 apply; line 56 wins
              [311, 271, 114]
pass 3:       only line 73 applies
              [311, 328]
pass 4:       line 128 applies
              [383]
```

Five bytes, one token.

## The merge file format

Only the pairs are stored, in rank order:

```
pllm bpe v1
101 110
101 114
...
311 328
```

No ids, no vocabulary, no counts. Line $i$ (1-based, excluding the header)
defines id $i + 255$, and the byte string is reconstructed by concatenating
the byte strings of its two parents. Every rule refers only to ids defined
earlier, so a single pass rebuilds the whole vocabulary:

```python
vocab = {i: bytes([i]) for i in range(256)}
for rank, (a, b) in enumerate(merges):
    vocab[256 + rank] = vocab[a] + vocab[b]
```

The file is therefore **order-dependent**. It is a program, not a dictionary:
a sequence of rewrite rules to be applied strictly in sequence. Sorting the
lines or deleting one in the middle invalidates every id after it.

The frequency that decided each merge is not stored. It served its purpose
during training and is not needed for encoding — what survives of it is the
ordering.

Resolving one line by hand shows the recursion. Line 128 of a German table
reads `311 328`:

```
128:  311 328                              -> id 383
      ├─ 311 -> line 56:  32 102
      │         ├─ 32  = byte ' '
      │         └─ 102 = byte 'f'
      └─ 328 -> line 73:  271 114
                ├─ 271 -> line 16:  195 188   = C3 BC = "ü"
                └─ 114 = byte 'r'

id 383 = " f" + "ür" = " für"
```

Line 16 is worth noting: the model had to *learn* that an umlaut is one
character. At byte level `ü` is the two bytes `C3 BC`, and a merge slot is
spent turning them into one token. This is a large part of why German costs
more tokens than English.

Since the file is unreadable as it stands, it is worth appending a comment
per line — `311 328  # 383 = '␣für'` — and stripping everything from `#` on
when parsing. Decoded byte strings also make a useful `inspect` subcommand.

## Consequences worth knowing

**Leading spaces belong to the token.** `" der"` and `"der"` are different
tokens. This is deliberate — mid-sentence and line-initial are different
contexts. It is also why a trailing space in a prompt degrades output: it
forces the model into a token distribution it has rarely seen.

**The corpus determines everything.** Train on English and `"Zürich"`
fragments into four or five tokens; train on German and compounds explode.
Running the same training on comparable corpora in several languages and
comparing bytes-per-token is a short experiment with a clear answer.

**Digits need special handling.** Without it, `"1234"` becomes `"12"+"34"` or
`"1"+"234"` depending on corpus frequency, so the same number receives
different tokens in different contexts. This is part of why language models
are poor at arithmetic.

**A pre-tokenizer split is part of the format.** Production tokenizers split
text by regular expression into chunks — words, numbers, punctuation — and
merge only *within* a chunk, so no token can ever span a word boundary.
Beyond correctness this is a large speedup: encoding cost drops from
quadratic in the text to quadratic in the longest word, and chunks are
independent, hence parallelizable. Changing the split invalidates every
existing merge table, so it belongs in the file header alongside the version
number.

## No unknown tokens, ever

Anything outside the vocabulary still encodes. The emoji 😹 is four bytes
`F0 9F 98 B9`; in a news corpus none of those pairs ever wins a merge, so it
costs four tokens — but it round-trips exactly. That guarantee is what the
256 pre-seeded byte ids buy, and it is the decisive advantage over
word-level tokenization.

The cost is length. One character for four tokens is expensive; in a corpus
full of emoji, merges would form and the cost would drop to one.

A consequence for generation: a token can end **mid-UTF-8**. The first byte
of `ü` is a legal token on its own. A decoder must therefore tolerate
incomplete sequences — lossy conversion during streaming, with a buffer that
emits only complete characters.

{{#include links.md}}
