"""Listing 6.1 - attention, heads, and the mask, in PyTorch.

Run from code/:  python3 part1/ch06_attention.py

Attention is the only operation in the model that looks at more than one
position. Everything else is arithmetic inside a position's own vector.
This listing builds scaled dot-product attention from scratch, checks it
against PyTorch's own implementation, and then shows what the mask does.

The check against torch.nn.functional.scaled_dot_product_attention is the
point. If the two agree, the listing's implementation is the right one and
every later bug is somewhere else.
"""
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)

B, T, C = 2, 6, 8
HEADS = 2
HEAD_DIM = C // HEADS


def split_heads(x):
    B, T, C = x.shape
    return x.view(B, T, HEADS, HEAD_DIM).transpose(1, 2)


def merge_heads(x):
    B, H, T, D = x.shape
    return x.transpose(1, 2).contiguous().view(B, T, H * D)


def attention(q, k, v, mask=None):
    """Scaled dot-product attention, written out.

    q, k, v: (B, T, C)  --  returns (B, T, C)
    """
    qh, kh, vh = split_heads(q), split_heads(k), split_heads(v)
    scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ vh
    return merge_heads(out), weights


def main():
    q = torch.randn(B, T, C)
    k = torch.randn(B, T, C)
    v = torch.randn(B, T, C)

    print("THE SHAPES")
    print("=" * 68)
    print("  query, key, value      (batch, time, channels)  %s" % (tuple(q.shape),))
    print("  after splitting heads  (batch, heads, time, dim) %s"
          % (tuple(split_heads(q).shape),))
    print("  scores                 (batch, heads, q, k)     %s"
          % (tuple((split_heads(q) @ split_heads(k).transpose(-2, -1)).shape),))
    print("  channels per head      %d, so the scale is 1/sqrt(%d) = %.4f"
          % (HEAD_DIM, HEAD_DIM, 1 / math.sqrt(HEAD_DIM)))

    print()
    print("CHECKED AGAINST PyTorch")
    print("=" * 68)
    mine, w_mine = attention(q, k, v)
    # PyTorch's own routine is compared on the split heads, because its
    # three-dimensional form takes the whole width as one head, and the
    # scale depends on the head dimension.
    theirs = merge_heads(F.scaled_dot_product_attention(
        split_heads(q), split_heads(k), split_heads(v)))
    print("  max |mine - theirs| = %.3e" % (mine - theirs).abs().max().item())
    print("  (the implementation is the one PyTorch ships)")

    print()
    print("THE WEIGHTS ARE A DISTRIBUTION OVER POSITIONS")
    print("=" * 68)
    row = w_mine[0, 0, 3]
    print("  head 0, query at position 3, attention over:")
    for j, val in enumerate(row.tolist()):
        mark = "  <- the query itself" if j == 3 else ""
        print("    position %d   %.4f%s" % (j, val, mark))
    print("  they sum to %.10f" % row.sum().item())

    print()
    print("THE MASK IS THE WHOLE OF THE CAUSAL ARGUMENT")
    print("=" * 68)
    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
    _, w_masked = attention(q, k, v, mask)
    m = w_masked[0, 0]
    print("  with a causal mask, position 0 can only see position 0:")
    print("    row 0: %s" % ["%.3f" % x for x in m[0].tolist()])
    print("    row 3: %s" % ["%.3f" % x for x in m[3].tolist()])
    print("  every value above the diagonal is exactly zero: %s"
          % bool((m.triu(1) == 0).all()))
    print()
    print("  this is the whole reason a decoder-only transformer can be")
    print("  trained on next-token prediction without leaking the answer:")
    print("  position 4 cannot see position 5, so the loss at position 4")
    print("  is a genuine prediction and not a lookup.")

    print()
    print("WHAT MULTI-HEAD BUYS")
    print("=" * 68)
    print("  heads                 %d" % HEADS)
    print("  channels per head     %d" % HEAD_DIM)
    print("  a head with one channel is a rank-1 attention: it can only")
    print("  put all of its weight on one position. Several heads with")
    print("  one channel each can distribute attention several ways at")
    print("  once, and that is the whole argument for splitting the")
    print("  channel dimension rather than widening it.")


if __name__ == "__main__":
    main()
