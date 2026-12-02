"""Listing 13.1 - quantisation: what each bit costs.

Run from code/:  python3 part3/ch13_quantise.py

The model from Chapter 8 is trained here, in about ten seconds, on the
reference machine. It is then stored three ways: in the float32 it was
trained in, in eight bits per weight, and in four bits per weight with
a scale for every group of thirty-two weights.

Each version is written to disk, measured with the file system, loaded
back, and asked the same held-out question. The size and the quality
are measured, not estimated, and they are printed side by side.
"""
import math
import os
import pathlib
import sys
import tempfile

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import CONTEXT, D_MODEL, D_FF  # noqa: E402

torch.set_num_threads(1)

GROUP = 32


# ----------------------------------------------------------------------
#  The held-out set
# ----------------------------------------------------------------------

def heldout(data, n_blocks=64, ctx=CONTEXT):
    """The last fifteen per cent of the corpus, in contiguous blocks.

    Contiguous, not sampled: a held-out set should be a stretch of text
    the model has never seen, not a set of unrelated windows drawn at
    random from the part it has seen.
    """
    start = int(data.numel() * 0.85)
    chunk = data[start:]
    xs, ys = [], []
    for i in range(n_blocks):
        s = i * ctx
        if s + ctx + 1 >= chunk.numel():
            break
        xs.append(chunk[s:s + ctx])
        ys.append(chunk[s + 1:s + 1 + ctx])
    return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def loss_on(model, x, y):
    model.eval()
    _, loss = model(x, y)
    model.train()
    return loss.item()


# ----------------------------------------------------------------------
#  Quantisation
# ----------------------------------------------------------------------

def quantise(w, bits, group=None):
    """Symmetric quantisation of a two-dimensional weight.

    group=None gives one scale for the whole row: the scale of an
    output channel. group=32 gives one scale for every group of
    thirty-two input positions along the row.
    """
    out, inn = w.shape
    if group is None:
        scales = w.abs().amax(dim=1, keepdim=True) / (2 ** (bits - 1) - 1)
        scales = torch.where(scales == 0, torch.ones_like(scales), scales)
        q = torch.clamp(torch.round(w / scales),
                        -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
        return q.to(torch.int8), scales.reshape(-1), None
    assert inn % group == 0, "group size must divide the input dimension"
    g = w.reshape(out, inn // group, group)
    scales = g.abs().amax(dim=2, keepdim=True) / (2 ** (bits - 1) - 1)
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    q = torch.clamp(torch.round(g / scales),
                    -(2 ** (bits - 1)), 2 ** (bits - 1) - 1).to(torch.int8)
    return q.reshape(out, inn), scales.reshape(out, -1), group


def dequantise(q, scales, group=None, shape=None):
    """The other direction. The scales are kept in float32."""
    out, inn = shape
    if group is None:
        s = scales.reshape(-1, 1)
        return q.to(torch.float32) * s
    g = q.reshape(out, inn // group, group)
    s = scales.reshape(out, inn // group, 1)
    return (g.to(torch.float32) * s).reshape(out, inn)


def pack4(codes):
    """Two four-bit codes to a byte."""
    c = codes.to(torch.uint8) & 0x0F
    even = c[:, 0::2]
    odd = c[:, 1::2]
    return ((even << 4) | odd).contiguous()


def tensor_bytes(payload):
    return sum(t.numel() * t.element_size() for t in payload.values())


# ----------------------------------------------------------------------
#  The variants
# ----------------------------------------------------------------------

def build_variant(model, mats, bits, group):
    """Quantise, write to disk, and report both sizes.

    The state dictionary that comes back is the whole model: the
    matrices replaced by their dequantised values, everything else
    untouched. The output matrix is tied to the token embedding, so
    the embedding's dequantised value is written to both names and the
    tie survives.
    """
    payload = {}
    state = dict(model.state_dict())
    for name, p in mats.items():
        q, s, g = quantise(p.detach(), bits, group)
        if bits == 4:
            payload[name + ".codes"] = pack4(q)
            payload[name + ".shape"] = torch.tensor(list(p.shape), dtype=torch.int64)
        else:
            payload[name + ".codes"] = q
        payload[name + ".scales"] = s
        value = dequantise(q, s, group, tuple(p.shape))
        state[name] = value
        if name == "tok.weight":
            state["head.weight"] = value
    payload["__header__"] = torch.tensor([group or 0, bits], dtype=torch.int64)
    return payload, state


def main():
    torch.manual_seed(0)
    print("THE MODEL")
    print("=" * 68)
    model, ch08_eval = _ref.train_base()
    params = dict(model.named_parameters())
    mats = {k: v for k, v in params.items() if v.ndim == 2}
    n_all = sum(p.numel() for p in params.values())
    n_mat = sum(p.numel() for p in mats.values())
    print("  parameters, tied weight once   %s" % format(n_all, ","))
    print("  parameters in matrices          %s  (%.1f%%)"
          % (format(n_mat, ","), 100.0 * n_mat / n_all))
    print("  chapter 8 evaluation loss       %.4f" % ch08_eval)
    print("  matrix names                    %d" % len(mats))
    for name in sorted(mats):
        print("    %-26s %s" % (name, tuple(mats[name].shape)))
    print()
    print("  the embeddings are matrices too, and they are the reason")
    print("  quantisation looks disappointing at this size: a 256-word")
    print("  vocabulary on a 64-wide model is a lookup table, and a")
    print("  lookup table is where the bits are cheapest to keep.")
    print()

    data = _ref.load_bytes(_ref.PLAIN)
    x, y = heldout(data)
    base_loss = loss_on(model, x, y)
    print("THE HELD-OUT SET")
    print("=" * 68)
    print("  corpus bytes                    %s" % format(data.numel(), ","))
    print("  held-out starts at              byte %s"
          % format(int(data.numel() * 0.85), ","))
    print("  held-out blocks                 %d of %d tokens"
          % (x.shape[0], x.shape[1]))
    print("  float32 loss                    %.4f" % base_loss)
    print("  float32 perplexity              %.2f" % math.exp(base_loss))
    print()

    rows = []
    variants = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        # ---- float32 -------------------------------------------------
        payload32 = {k: v.detach().contiguous().clone()
                     for k, v in params.items()}
        fp32_path = tmp / "model-fp32.pt"
        torch.save(payload32, fp32_path)
        variants["float32"] = {
            "payload": tensor_bytes(payload32),
            "file": os.stat(fp32_path).st_size,
            "model": model,
            "loss": base_loss,
        }

        # ---- int8, one scale per output channel ----------------------
        payload, state = build_variant(model, mats, 8, None)
        int8_path = tmp / "model-int8.pt"
        torch.save(payload, int8_path)
        m8 = _ref.Model()
        m8.load_state_dict(state)
        variants["int8 per-channel"] = {
            "payload": tensor_bytes(payload),
            "file": os.stat(int8_path).st_size,
            "model": m8,
            "loss": loss_on(m8, x, y),
        }

        # ---- int4, one scale per group of thirty-two ------------------
        payload, state = build_variant(model, mats, 4, GROUP)
        int4_path = tmp / "model-int4.pt"
        torch.save(payload, int4_path)
        m4 = _ref.Model()
        m4.load_state_dict(state)
        variants["int4 group-32"] = {
            "payload": tensor_bytes(payload),
            "file": os.stat(int4_path).st_size,
            "model": m4,
            "loss": loss_on(m4, x, y),
        }

    print("THE THREE FILES")
    print("=" * 68)
    print("  %-18s %12s %12s %10s %9s %9s"
          % ("format", "payload", "file", "bits/wt", "loss", "perplexity"))
    for name, v in variants.items():
        print("  %-18s %12s %12s %10.2f %9.4f %9.2f"
              % (name, format(v["payload"], ","), format(v["file"], ","),
                 v["payload"] * 8.0 / n_all, v["loss"], math.exp(v["loss"])))
    print()
    print("  payload is the bytes the tensors themselves occupy; file is")
    print("  what the file system says the file is, container included.")
    print("  bits per weight is the payload divided by the number of")
    print("  parameters, the tied weight counted once.")
    print()
    for name in list(variants)[1:]:
        v = variants[name]
        print("  %-18s %.2fx smaller than float32,  loss %+.4f,  ppl %+.2f"
              % (name, variants["float32"]["payload"] / v["payload"],
                 v["loss"] - base_loss, math.exp(v["loss"]) - math.exp(base_loss)))
    print()
    print("  a scheme that counted only the codes would report four")
    print("  bits per weight for the int4 file, which is really %.2f."
          % (variants["int4 group-32"]["payload"] * 8.0 / n_all))
    print("  The difference is the scales, and the scales are the price")
    print("  of the group size.")
    print()

    print("THE ARITHMETIC")
    print("=" * 68)
    out, inn = D_MODEL, D_FF
    for bits, group in ((8, None), (4, GROUP)):
        codes = out * inn * bits / 8
        scales = out * (1 if group is None else inn // group) * 4
        total = codes + scales
        print("  a %d by %d weight at %d bits%s"
              % (out, inn, bits, "" if group is None else " in groups of %d" % group))
        print("    codes                %8.0f bytes" % codes)
        print("    float32 scales       %8d bytes" % scales)
        print("    total                %8.0f bytes  (%.3f bits per weight)"
              % (total, total * 8 / (out * inn)))
    print()
    print("  the scales are a fixed cost per group. Make the group")
    print("  smaller and the scales grow; make it larger and the")
    print("  quantisation gets worse. The group size is a trade, and")
    print("  the trade is the whole design.")
    print()

    print("WHAT THE MODEL STILL SAYS")
    print("=" * 68)
    prompt = b"The Moon Agreement has"
    idx = torch.tensor([list(prompt)], dtype=torch.long)
    for name, v in variants.items():
        with torch.no_grad():
            logits, _ = v["model"](idx)
        top = torch.softmax(logits[0, -1], dim=-1)
        best = int(top.argmax())
        print("  %-18s next byte %-6r  probability %.4f"
              % (name, bytes([best]).decode("utf-8", "replace"), top[best].item()))
    print()
    print("  the most likely next byte survives quantisation, and the")
    print("  probabilities move by a few hundredths. That is the honest")
    print("  result at this size, and it is not a promise about a")
    print("  larger model, where the error accumulates over more")
    print("  layers and more of the output distribution has to survive.")
    print()

    print("WHAT THIS DOES NOT SAY")
    print("=" * 68)
    print("  This model has %s parameters and two layers."
          % format(n_all, ","))
    print("  It fits in half a megabyte in float32, so nothing here")
    print("  needs quantising to be shipped. The chapter is about the")
    print("  arithmetic of the trade, measured on the one model this")
    print("  book has. The published numbers for real models are in the")
    print("  chapter's references, and they are not measurements of")
    print("  this model.")


if __name__ == "__main__":
    main()
