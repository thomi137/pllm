# Bits per byte

**Bits per byte says how many bits the model needs, on average, to write
down one byte of text it has not seen.** A plain text file uses 8 bits for
every byte. A model that can guess what comes next needs fewer, because it
only has to record what it did not expect. The best model in this book needs
1.79. Lower is better.

It is the validation loss in another unit, read as in
[Loss](loss.md#two-readings-of-the-number): the model as a compressor.
Most letters take one byte; *ä*, *ö*, *ü* and *ß* take two.

## Why fewer is better

A token to which the model gave probability $p$ costs $-\log_2 p$ bits to
write down. A certain prediction costs nothing, a coin flip one bit, a
1-in-1000 surprise about ten. Bits per byte is the total bill divided by the
length of the text, so it falls only if the model puts more probability on
what actually came next.

## Reference points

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

## Why not simply the loss

A new corpus brings a new merge table, and the loss in nats per token then
changes its meaning: longer tokens are fewer and harder to predict. Loss
values from two corpora, or two vocabulary sizes, cannot be compared
directly. Divided by the bytes they cover, they can:

$$
\text{bits per byte} = \frac{L \cdot n_{\text{tokens}}}{\ln 2 \cdot n_{\text{bytes}}}
$$

$L$ is the loss in nats per token. Times the number of tokens, it is the
cost of the whole text in nats; divided by $\ln 2$, the same cost in bits;
divided by the number of bytes, the cost of one byte. Both counts are taken
on the validation text.

For the best novels model: $L = 3.456$, 259,695 tokens, 723,998 bytes.

$$
\frac{3.456 \cdot 259{,}695}{0.6931 \cdot 723{,}998} \approx 1.79
$$

`pllm train` prints it next to every validation loss,
[E4](experiments.md#e4-german-against-english) uses it to compare German
with English, and [E6](experiments.md#e6-news-against-novels) to compare
news with novels.

The unit is comparable, but the texts may still differ in difficulty. A
lower value on novels than on news can mean a better model or easier text.

{{#include links.md}}
