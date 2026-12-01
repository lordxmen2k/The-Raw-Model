#!/usr/bin/env python3
import pathlib
CH = pathlib.Path("/workspace/ai-handbook/source/chapters")
CH.mkdir(parents=True, exist_ok=True)
T = r"""\chapter{An Automatic Differentiation Engine, Written by Hand}
\label{ch:autodiff}

\costbox{What this costs}
Tier 0. Two CPU cores, about half a second. Pure Python. No NumPy, no
PyTorch, no framework of any kind. If you can read Python you can read
this.

\section{Why build one}

Because the frameworks will not tell you what went wrong.

Every deep learning framework in use today is the same design in different
clothes: a tape of operations, and a backward pass that walks the tape in
reverse, calling each operation's own derivative rule. PyTorch has
\texttt{torch.autograd}, JAX has \texttt{jax.grad}, and the engine in this
chapter has a class called \texttt{Value}. The difference between them is
matrix multiplication, a compiler, and a GPU.

The reason to build the small version is not that you will use it. The
reason is that afterwards, when a gradient is wrong, you know it is one of
three things: the forward pass computed the wrong value, the derivative
rule is wrong, or the backward pass visited things in the wrong order.
A framework reports a nan. This engine lets you check.

\codelisting{../code/part0/ch03_autodiff.py}

\codeoutput{../code/expected/part0_ch03_autodiff.txt}

\section{The three ideas}

\textbf{Every number is a node.} The \texttt{Value} class holds a number, a
gradient, and a pointer to the values it was computed from. That is the
whole state. There is no separate tape: the tape is the graph of
provenance, and it is reachable from any node by walking backwards.

\textbf{Every operation knows its own derivative.} When you write
\texttt{a * b}, the result carries a closure that, when called, adds
\texttt{out.grad * b.data} to \texttt{a.grad} and
\texttt{out.grad * a.data} to \texttt{b.grad}. The closure captures the
operands. Nobody maintains a table of derivative formulas anywhere.

\textbf{The backward pass is a topological sort, reversed.} Before any
gradient is computed, the engine walks the provenance graph depth-first and
builds an ordering in which every node comes after everything it was
computed from. It then walks that list backwards, so a node's gradient is
always complete before it is used. This is the part that is easy to get
wrong by hand and that every framework does for you.

\section{The gradient check is the point}

The listing includes a function that computes a derivative two ways: the
analytic one, which comes from the engine, and a finite difference, which
is \texttt{(f(x + e) - f(x - e)) / 2e} for a very small \texttt{e}. If the
two agree to about ten decimal places, the forward pass and the derivative
rule are both right.

This is the single most useful thirty seconds in all of machine learning.
When a model does not train, the first thing to do is to pick one scalar
output and check its gradient numerically. A framework will not do this for
you, because it assumes its own bookkeeping is right --- and often it is,
and the bug is somewhere else. Writing the check by hand means you can
point it at any part of your own model.

\section{Three bugs the first run of this listing found}

They are in the listing because the listing is the file that ran, and the
file that ran had these three defects before they were fixed. All three
are of the same kind, and all three are the kind that a framework
protects you from.

\textbf{One divided by a value raised \texttt{TypeError}.} Python's
\texttt{int} does not defer to an unknown type on division, so the
expression called \texttt{int.\_\_truediv\_\_}, which raised instead of
returning \texttt{NotImplemented}. The fix is a reflected division method
on the value class --- and when it was first added it had the operands the
wrong way round, which is a different bug with the same symptom.

\textbf{\texttt{sum()} over a list of values raised.} The builtin starts
at the integer zero, so the first addition has to defer to the value
class. There is no reflected addition method. This one bites every single
time somebody writes an engine.

\textbf{The worked example printed zeros.} It used inputs of three and
four, so the activation was \texttt{tanh(16)}, and \texttt{tanh(16)} is
\texttt{1.0} to float precision, so the derivative \texttt{(1 - t^2)} is
\texttt{0}. The mathematics was right and the output looked like a bug.
It is now a note in the listing, because saturating activations are the
reason the first published transformer used ReLU and the reason LayerNorm
had to exist before pre-norm blocks worked at all.

\begin{keytakeaways}
\item A framework is a tape, a derivative rule per operation, and a
reversed topological sort. Everything else is performance.
\item Check your gradients numerically. It takes thirty seconds and it is
the only way to localise a bug in a model you wrote yourself.
\item Write the small version before the big one. The small version is
about a hundred lines and you can hold all of it in your head.
\item Two of the three bugs above are about Python's binary operator
protocol, not about mathematics. They will happen to you.
\end{keytakeaways}

\begin{deeper}
\textbf{Why the engine is slow, precisely.} The engine performs one
Python-level operation per scalar. A matrix multiplication of shape
\texttt{(n, n)} is one operation in NumPy and \texttt{n*n} in this engine.
On the toy network in the listing that is the difference between
milliseconds and minutes; on a real model it is the difference between
seconds and months. This is the gap that frameworks close, and it is worth
knowing exactly where the gap is: it is not in the algorithm, it is in the
number of scalar operations per unit of arithmetic.
\end{deeper}
"""
(CH / "ch03.tex").write_text(T.replace("@@", chr(96)), encoding="utf-8")
print("wrote ch03.tex")
