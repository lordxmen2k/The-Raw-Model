"""Listing 7.1 - the model, assembled.

Run from code/:  python3 part1/ch07_model.py

The transformer block is: attention, a feed-forward network, and a
residual stream that carries the signal past both. This listing builds
the whole thing, accounts for the parameters, and shows that the residual
stream is the thing that makes depth work.

The initialisation is in here too, because the initial loss is the first
thing you should look at. A model that starts at the uniform loss of
log(vocabulary) is correctly initialised; one that starts far above it is
not, and no amount of training will fix a bad scale cheaply.
"""
import math

import torch
import torch.nn as nn

torch.manual_seed(0)

VOCAB = 256
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
CONTEXT = 64
D_FF = 4 * D_MODEL
INIT_STD = 0.02


class Block(nn.Module):
    """One transformer block, pre-norm."""

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = nn.MultiheadAttention(D_MODEL, N_HEADS, batch_first=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.mlp = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),
            nn.GELU(),
            nn.Linear(D_FF, D_MODEL),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        # weight tying: the output matrix is the input embedding matrix
        self.head.weight = self.tok.weight
        self.reset_parameters()

    def reset_parameters(self):
        """The usual initialisation, and the reason the first loss is sane."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=INIT_STD)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # The two projections that write onto the residual stream are
        # scaled down, so that the variance of the stream does not grow
        # with depth.
        scale = 1.0 / math.sqrt(2 * N_LAYERS)
        for name, p in self.named_parameters():
            if name.endswith("attn.out_proj.weight") or name.endswith("mlp.2.weight"):
                with torch.no_grad():
                    p.mul_(scale)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))[None, :, :]
        # PyTorch's MultiheadAttention takes a two-dimensional boolean
        # mask in which True means "not allowed to attend".
        mask = ~torch.tril(torch.ones(T, T, dtype=torch.bool))
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, VOCAB), targets[:, 1:].reshape(-1))
        return logits, loss


def count_params(m):
    """Count parameters, counting a tied weight once."""
    seen, total = set(), 0
    for p in m.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
    return total


def main():
    model = Model()
    n = count_params(model)

    print("THE MODEL")
    print("=" * 68)
    print("  vocabulary            %d" % VOCAB)
    print("  model width           %d" % D_MODEL)
    print("  heads                 %d" % N_HEADS)
    print("  blocks                %d" % N_LAYERS)
    print("  context               %d" % CONTEXT)
    print("  feed-forward width    %d" % D_FF)
    print("  parameters            %s" % format(n, ","))

    print()
    print("WHERE THE PARAMETERS GO")
    print("=" * 68)
    groups = {}
    for name, p in model.named_parameters():
        key = "blocks (all)" if name.startswith("blocks.") else name
        groups[key] = groups.get(key, 0) + p.numel()
    for k in sorted(groups, key=lambda x: -groups[x]):
        print("  %-18s %10s  %5.1f%%"
              % (k, format(groups[k], ","), 100.0 * groups[k] / n))
    print()
    print("  the embedding and the output matrix are tied, so the")
    print("  embedding is counted once. With a vocabulary this small the")
    print("  lookup table is a large share of the model, and the rest is")
    print("  the blocks that do the work.")

    print()
    print("A FORWARD PASS")
    print("=" * 68)
    idx = torch.randint(0, VOCAB, (2, 16))
    logits, loss = model(idx, idx)
    print("  input                 %s" % (tuple(idx.shape),))
    print("  logits                %s" % (tuple(logits.shape),))
    print("  loss                  %.4f" % loss.item())
    print("  uniform loss          %.4f   (= log %d)" % (math.log(VOCAB), VOCAB))
    print()
    print("  a correctly initialised model starts at the uniform loss,")
    print("  because it has no information to distribute yet. If the first")
    print("  loss is far above log(vocabulary), the initialisation is")
    print("  wrong, and the model will waste its first hundred steps")
    print("  undoing a mistake that training did not cause.")
    print()
    print("  the loss is over positions 0..14 predicting positions 1..15:")
    print("  %d predictions from %d positions, and the last position of"
          % (2 * 15, 2 * 16))
    print("  each row is dropped because there is nothing after it.")

    print()
    print("THE RESIDUAL STREAM")
    print("=" * 68)
    x = model.tok(idx) + model.pos(torch.arange(16))[None, :, :]
    norm0 = x.norm(dim=-1).mean().item()
    blk = model.blocks[0]
    h = blk.ln1(x)
    a, _ = blk.attn(h, h, h, need_weights=False)
    x = x + a
    norm1 = x.norm(dim=-1).mean().item()
    x = x + blk.mlp(blk.ln2(x))
    norm2 = x.norm(dim=-1).mean().item()
    print("  norm of the stream  after the embedding    %.4f" % norm0)
    print("  norm of the stream  after attention        %.4f" % norm1)
    print("  norm of the stream  after the feed-forward %.4f" % norm2)
    print()
    print("  the stream grows rather than being replaced. That is what")
    print("  makes depth possible: a block adds a correction to a value")
    print("  that is already there, and a hundred blocks can add a")
    print("  hundred small corrections without any one of them having to")
    print("  carry the whole signal.")


if __name__ == "__main__":
    main()
