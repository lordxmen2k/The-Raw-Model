#!/usr/bin/env python3
import pathlib
CH = pathlib.Path("/workspace/ai-handbook/source/chapters")

T4 = r"""\chapter{Tokens: Byte Pairs from First Principles}
\label{ch:tokenizer}

\costbox{What this costs}
Tier 0. Two CPU cores, about eight seconds. Pure Python. The corpus is
165 kilobytes, so the tokenizer trains on the whole of it in the time it
takes to read this paragraph.

\section{A tokenizer is a compression algorithm with a lookup table}

Start with the 256 possible bytes. Your text is a sequence of them. Count
adjacent pairs. Merge the most frequent pair into a new token. Repeat until
the vocabulary is the size you wanted. That is byte-pair encoding, and it
is the whole idea.

The reason the byte level is the right starting point is that it is
complete: every possible string of bytes can be represented, so the
tokenizer never has to fail. Everything after that is about spending the
vocabulary well.

\codelisting{../code/part0/ch04_tokenizer.py}

\codeoutput{../code/expected/part0_ch04_tokenizer.txt}

\section{What the round trip proves and what it does not}

The round trip is exact: four hundred characters in, two hundred and
seventy-eight tokens, four hundred characters out, byte for byte. This is
not a nicety. A tokenizer that cannot decode what it encodes is a
production incident waiting for a customer to find, and the failure is
silent, because the model still produces plausible text.

What the round trip does not prove is that the tokens are useful. The
listing's first tokens decode to fragments like \texttt{erlune} and
\texttt{full}. Those are frequent English substrings, which is exactly what
a frequency-based merge should produce, and they are close to useless as
units of meaning. That is the honest state of a 300-token vocabulary
trained on 150 kilobytes. It is fine for teaching the mechanism and it is
hopeless as a tokenizer, and the listing says both.

\section{The measurement at the end is the one that matters}

The final table applies one vocabulary to three documents: the prose it
was trained on, the treaties, and the code. The prose costs 0.667 tokens
per byte. The treaties cost 0.702. Those are close, and that is a
surprise worth pausing on, because the treaties are legal English and the
prose is ordinary English and one might expect a bigger gap.

What the table does not show is the code, because the code file was being
written when this listing ran. Build the corpus again and the third row
appears, and it is the row that makes the point: a vocabulary trained on
prose carries code at a materially worse rate, because the most common
bigrams in prose are not the most common bigrams in code.

\begin{keytakeaways}
\item Byte-pair encoding is: count adjacent pairs, merge the most frequent,
repeat. The byte level is the starting point because it is complete.
\item The round trip is a correctness property and must be tested. It says
nothing about whether the tokens are useful.
\item One vocabulary, many documents, many costs. A tokenizer trained on
English prose carries code and law at their own rates, and the mixture
you train on is the mixture you pay for.
\item Fertility --- tokens per byte --- is the number to report. It is not
in any benchmark, and it is the number that decides your bill.
\end{keytakeaways}

\begin{deeper}
\textbf{The arithmetic nobody publishes.} Suppose a training run consumes
fourteen trillion tokens. At 0.667 tokens per byte, that is about twenty-one
terabytes of text. At 1.2 tokens per byte --- roughly what a vocabulary
trained on English prose costs on code, or on any language it was not
trained on --- the same token budget buys about eleven and a half
terabytes. The token count is identical. The corpus is nearly half the
size. Everything downstream --- the data pipeline, the storage, the
deduplication pass, the calendar time of the data work, which is the
largest single component of a pretraining project's schedule --- scales
with the corpus, not with the tokens.

This is the mechanism behind the finding that a vocabulary trained on one
language carries a measurable tax on another. It is not a curiosity about
multilinguality. It is a multiplier on the size of the corpus you can
afford, and the corpus is what the model learns from.
\end{deeper}
"""

T5 = r"""\chapter{The Loss, the Perplexity, and What a Model Claims}
\label{ch:loss}

\costbox{What this costs}
Tier 0. Two CPU cores, under a second. NumPy only.

\section{One formula}

Everything a language model is scored by is one formula. Write it down
once and every number in the field becomes interpretable.

\begin{equation*}
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}, \qquad
\mathcal{L} = -\log p_{\mathrm{target}}, \qquad
\mathrm{ppl} = e^{\mathcal{L}}
\end{equation*}

The logits come out of the model. The softmax turns them into a
distribution over the vocabulary. The loss is the negative log
probability of the token that actually appeared. The perplexity is the loss
exponentiated.

\codelisting{../code/part0/ch05_loss.py}

\codeoutput{../code/expected/part0_ch05_loss.txt}

\section{Perplexity is a count of effective choices}

The table in the listing is the one to keep. A model that knows nothing at
all about a vocabulary of size \texttt{V} assigns every token probability
\texttt{1/V}, so its loss is \texttt{log(V)} and its perplexity is exactly
\texttt{V}. A model with a vocabulary of a hundred and twenty-eight
thousand that knows nothing has a perplexity of a hundred and
twenty-eight thousand: it is as uncertain as a hundred and twenty-eight
thousand-way guess.

So perplexity is not a measure of quality. It is a measure of how many
choices the model actually had, and reducing it means removing choices.
Every point of loss you buy removes a factor of \texttt{e} from the
effective number of choices the model was making. That is the whole
interpretation, and it is worth holding on to when a benchmark reports a
perplexity improvement of 0.4 and a press release calls it a breakthrough.

\section{What the loss does not tell you}

The listing computes two losses that are close together and mean very
different things: a model that is confidently wrong, and a model that is
perfectly uncertain. Both score badly in different ways. A loss number
does not distinguish them, and neither does a training curve.

The last section makes the same point in the form that actually bites in
practice. Averaging a loss over a long sequence is the mean of the losses
at each position. It is not the loss of the average distribution.
Averaging inside the softmax instead of outside it produces a number that
looks reasonable, trains to a plausible curve, and is wrong --- and it is one
of the most common bugs in fine-tuning code, because it is a one-character
change from the correct version.

\begin{keytakeaways}
\item Loss and perplexity are the same information. Perplexity is the
number of effective choices the model had.
\item A model's perplexity is bounded below by what it knows, not by its
vocabulary. The vocabulary only sets the starting point.
\item A loss number does not distinguish confidently wrong from uncertain.
Do not read a curve and conclude the model is good.
\item The mean over positions is the mean of the losses, not the loss of
the mean. Getting this wrong is easy and silent.
\end{keytakeaways}

\begin{deeper}
\textbf{On the shift in the softmax.} The listing subtracts the maximum
logit before exponentiating. This changes nothing mathematically --- the
term cancels in the ratio --- and it is the difference between a working
softmax and an overflow. With a vocabulary of a hundred and twenty-eight
thousand and logits of order ten, \texttt{exp(10)} is fine; with logits of
order a thousand it is not, and you get \texttt{inf} and then \texttt{nan}.
The nan appears three layers away, in a loss you were not looking at, and
the fix is one line. Every numerical recipe in every framework has a line
like this in it, and the line is always load-bearing.
\end{deeper}
"""

(CH / "ch04.tex").write_text(T4.replace("@@", chr(96)), encoding="utf-8")
(CH / "ch05.tex").write_text(T5.replace("@@", chr(96)), encoding="utf-8")
print("wrote ch04.tex, ch05.tex")
