#!/usr/bin/env python3
"""Write the Part 0 chapters.

The LaTeX opening quote is two backticks. Because these strings are
carried through a JavaScript template literal, the backtick character is
written here as the placeholder @@ and restored below.
"""
import pathlib

OUT = pathlib.Path("/workspace/ai-handbook/source/chapters")
OUT.mkdir(parents=True, exist_ok=True)

def Q(text):
    return text.replace("@@", chr(96))

CH01 = r"""\chapter{Bytes to a Corpus}
\label{ch:corpus}

\costbox{What this costs}
Tier 0. Two CPU cores, about one seconds of compute, and 165 kilobytes of
text. The corpus is in the repository under \texttt{code/data/} and is
built by \texttt{build/make\_corpus.py}, which is part of the build.
Nothing here needs a network connection, a GPU, or an account.

\section{Everything is a file until it is not}

A text file is bytes. A training corpus is a list of bytes that have been
chosen, ordered, chunked and tokenised, and every one of those four
operations is a decision that somebody made and that somebody else will
have to live with.

The corpus this book uses is three documents that are deliberately unlike
each other: ordinary English prose, the space treaties as the United Nations
publishes them, and Python source. It is small --- about 165 kilobytes ---
and it is not a training corpus. It is a laboratory specimen, and it is
enough to make every point in this part of the book that a larger corpus
would make.

\codelisting{../code/part0/ch01_corpus.py}

\codeoutput{../code/expected/part0_ch01_corpus.txt}

\section{What the listing is actually saying}

Three things come out of that output, and they are worth separating.

\textbf{The byte histogram is not uniform.} The most common byte in the
corpus covers fifteen and a half per cent of it. That single fact is why
compression works, why tokenizers have a vocabulary at all, and why a
language model can be good at English without having seen every possible
string. The tail of the distribution is where the interesting bytes live,
and a tokenizer's job is to spend its finite vocabulary on the head and
handle the tail gracefully.

\textbf{The byte-to-character ratio is 1.00 here, and it is not always.} The
corpus happens to be pure ASCII once the LaTeX has been stripped out of the
prose. Real corpora are not: a corpus with any non-Latin script in it has
a bytes-per-character ratio above one, and every byte that is not ASCII is
a byte that has to be represented in the vocabulary or escaped. The
chapter on tokenizers returns to this, because it is the single most
underrated cost in the whole pipeline.

\textbf{The mixture is a choice, and it is yours.} The listing ends by
sampling the same three components at three temperatures. At a
temperature of one, the corpus is what you get if you take everything
that exists. At a temperature of two, the small components get pulled up.
At a temperature of one half, the large component gets pulled down until
the corpus stops being representative of the world and starts being
representative of one document.

Nobody agrees on the right temperature, which is itself informative. It
means that the mixture is a judgement, that the judgement is usually made
by whoever is closest to the data, and that it is worth writing down. A
corpus manifest --- a file saying what went in, in what proportions, and
why --- is a document a lab can publish and a reader can check. It is also
a document that a lab frequently does not publish.

\begin{keytakeaways}
\item A corpus is four decisions: what to include, in what proportion, in
what order, and tokenised how. The first two are usually undocumented.
\item The byte histogram of natural text is heavily skewed, and the skew is
the reason a vocabulary of tens of thousands of tokens can cover a corpus
of trillions of bytes.
\item A non-ASCII corpus pays a bytes-per-character tax on every token.
The tax is invisible in the token count and visible in the bill.
\item Mixture temperature is a judgement call. Write the judgement down.
\end{keytakeaways}

\begin{deeper}
\textbf{What this book does not claim about scale.} Nothing in this listing
scales. A corpus of 165 kilobytes is three orders of magnitude below the
smallest useful training run and seven below a frontier one. The purpose
here is that a corpus you can read in an afternoon teaches you the same
concepts a corpus you cannot read teaches you, because the concepts do not
depend on the size --- they depend on your attention. The techniques that
only work at scale, deduplication across billions of documents and mixture
design over thousands of sources, get their own chapter in Part~I with the
published numbers attached, and they get it because at that scale the
arithmetic of what you can afford to do is the thing that decides what you
do.
\end{deeper}
"""

CH02 = r"""\chapter{Tensors, Shapes, and Three Operations}
\label{ch:tensors}

\costbox{What this costs}
Tier 0. Two CPU cores, under a second. One dependency: NumPy. If you have
never written a tensor by hand, this chapter is the one to read slowly.

\section{Why this chapter comes before any model does}

There is a particular kind of bug that accounts for a large share of the
time people lose in their first month with a framework. It is not a bug in
the model. It is a bug in a shape, and the symptom is an error message
that mentions broadcasting, or a tensor of the wrong rank, or a loss that
is \texttt{nan} for no reason anybody can find.

The cure is not memorising a shape table. The cure is being able to look at
a tensor and say what it means. This chapter builds three of them and asks
what each one says.

\codelisting{../code/part0/ch02_tensors.py}

\codeoutput{../code/expected/part0_ch02_tensors.txt}

\section{One token, three representations}

The listing takes a single sentence of token identifiers and shows it
three ways.

As an \emph{index}, a token is an integer. That is what a tokenizer
produces and what a tensor of shape \texttt{(batch, time)} holds. The
vocabulary size is the width of the integer range. Nothing more.

As a \emph{one-hot vector}, a token is a row of a matrix with one
non-zero entry. This is the representation that makes the first matrix
multiplication in a transformer a no-op, and nobody uses it for that
reason. At a vocabulary of thirty thousand it spends thirty thousand
numbers to say @@token 47@@, and at the scale of a training run that is
the difference between a model that fits in memory and one that does not.

As an \emph{embedding}, a token is a learned vector of dimension
\textsf{d}. The lookup table has shape \texttt{(vocab, d)} and the token is
a row of it. This is the representation the rest of the book is about. The
important property is not the numbers --- they are arbitrary at
initialisation --- but the fact that the mapping is fixed: token 47 is the
same vector everywhere it appears, and learning that vector is a large
part of what the model does.

\section{The three operations}

The listing ends with the three things a transformer block is made of, and
the naming matters more than it looks.

\textbf{Mix} is a matrix multiplication: \texttt{x @ W}. It combines
information across the feature dimension, and it is the operation that
makes a token's representation depend on the other tokens' representations
through the weights that are learned.

\textbf{Gate} is a nonlinearity: \texttt{tanh(x)}. Without it, any number
of stacked matrix multiplications collapses into a single matrix
multiplication, and the model is a linear map no matter how deep it is.
The gate is what buys depth.

\textbf{Attend} is a weighted sum over the time axis, with the weights
produced by a softmax over similarity scores. This is the operation that
makes the model a transformer rather than a feed-forward network: the
representation of a position is a function of the positions around it,
with weights the model computes for itself.

Everything after this chapter is a consequence of those three operations
and of the shapes they need.

\begin{keytakeaways}
\item A token is an integer. An embedding is that integer looked up in a
learned table. The rest of the model is arithmetic on the looked-up rows.
\item Padding is not optional. A batch is a rectangular tensor, and a ragged
batch does not exist.
\item Mix, gate, attend. A transformer block is these three with residual
streams and normalisation around them.
\item The nonlinearity is what makes depth worth having. Without it, depth
is a rhetorical choice.
\end{keytakeaways}

\begin{deeper}
\textbf{On broadcasting, which will bite you.} NumPy's broadcasting rules
let a shape of \texttt{(1, n)} interact with \texttt{(m, k)} without an
explicit operation, and the result is usually what you wanted and
occasionally not. The two rules that cover most of it: a dimension of size
one is stretched to match, and a missing leading dimension is treated as
size one. So \texttt{(3, 1)} plus \texttt{(1, 4)} is \texttt{(3, 4)}, and
\texttt{(3,)} plus \texttt{(3, 4)} is an error rather than a broadcast,
because the first operand cannot be stretched along the axis the second
needs. A tensor library will tell you about the second case. Most of the
time, the first case is where the bug lives, because it succeeds
silently.
\end{deeper}
"""

(OUT / "ch01.tex").write_text(Q(CH01), encoding="utf-8")
(OUT / "ch02.tex").write_text(Q(CH02), encoding="utf-8")
print("wrote ch01.tex, ch02.tex")
