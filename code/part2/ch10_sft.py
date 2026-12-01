"""Listing 10.1 - supervised fine-tuning, and the defect that
affected most trainers.

Run from code/:  python3 part2/ch10_sft.py

Supervised fine-tuning looks like pretraining with the loss moved. It is
not. Two things change: the data is instructions and responses rather
than a document, and the loss is computed only on the response tokens.

This listing builds a small arithmetic instruction set, masks the loss to
the response, and then demonstrates the loss-normalisation defect:
dividing by the number of tokens in the sequence rather than by the number
of tokens in the response. The defect is small, silent, and changes the
effective learning rate by the ratio of the two.
"""
import torch
import torch.nn.functional as F

from _common import (VOCAB, CONTEXT, new_model, param_groups, cosine_lr)

torch.manual_seed(0)
torch.set_num_threads(2)

PAD = 0
BATCH = 8
STEPS = 400
LR = 3e-3


def make_dataset(n=256, seed=11):
    """A small arithmetic instruction set, generated deterministically.

    prompt:   "12 + 7 ="
    response: " 19"
    """
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        a = int(torch.randint(2, 90, (1,), generator=g))
        b = int(torch.randint(2, 90, (1,), generator=g))
        op = "+" if int(torch.randint(0, 2, (1,), generator=g)) == 0 else "-"
        if op == "-" and b > a:
            a, b = b, a
        ans = a + b if op == "+" else a - b
        rows.append(("%d %s %d =" % (a, op, b), " %d" % ans))
    return rows


def encode(prompt, response, maxlen=24):
    """Bytes to ids, with a mask saying which ids are the response."""
    p = list(prompt.encode())
    r = list(response.encode())
    ids = (p + r)[:maxlen]
    mask = ([0] * len(p) + [1] * len(r))[:maxlen]
    while len(ids) < maxlen:
        ids.append(PAD)
        mask.append(0)
    return ids, mask


def collate(rows):
    enc = [encode(p, r) for p, r in rows]
    return (torch.tensor([e[0] for e in enc], dtype=torch.long),
            torch.tensor([e[1] for e in enc], dtype=torch.long))


def sft_loss(model, ids, mask, normalise_by="response"):
    """The loss, with the response mask applied.

    normalise_by="response" is correct.
    normalise_by="sequence" is the defect.
    """
    logits, _ = model(ids)
    pred = logits[:, :-1, :]
    target = ids[:, 1:]
    m = mask[:, 1:].float()
    token_loss = F.cross_entropy(
        pred.reshape(-1, VOCAB), target.reshape(-1), reduction="none")
    token_loss = token_loss.view(target.shape)
    per_row = (token_loss * m).sum(dim=1)
    if normalise_by == "response":
        denom = m.sum(dim=1).clamp(min=1.0)
    else:
        denom = torch.full_like(per_row, float(target.shape[1]))
    return (per_row / denom).mean()


@torch.no_grad()
def answer(model, prompt, length=12):
    model.eval()
    ids = list(prompt.encode())
    for _ in range(length):
        window = torch.tensor([ids[-CONTEXT:]], dtype=torch.long)
        logits, _ = model(window)
        ids.append(int(logits[0, -1].argmax()))
    model.train()
    return bytes(ids[len(prompt.encode()):]).decode("utf-8", "replace")


def main():
    rows = make_dataset()
    print("THE DATA")
    print("=" * 68)
    print("  %d instruction and response pairs" % len(rows))
    for p, r in rows[:4]:
        print("    %-14r -> %r" % (p, r))

    ids, mask = collate(rows[:4])
    print()
    print("  encoded, with the response mask")
    print("    ids   %s" % ids[0].tolist()[:16])
    print("    mask  %s" % mask[0].tolist()[:16])
    resp = int(mask.sum())
    seq = ids.numel()
    print("    %d response tokens in %d sequence tokens: %.1f%%"
          % (resp, seq, 100.0 * resp / seq))
    print()
    print("  the response is a small fraction of the sequence. That is")
    print("  what makes the normalisation defect matter.")

    print()
    print("THE DEFECT")
    print("=" * 68)
    model = new_model()
    l_correct = sft_loss(model, ids, mask, "response").item()
    l_defect = sft_loss(model, ids, mask, "sequence").item()
    print("  loss, normalised by the response tokens   %.6f" % l_correct)
    print("  loss, normalised by the sequence tokens   %.6f" % l_defect)
    print("  ratio                                       %.4f"
          % (l_defect / l_correct))
    print()
    print("  the defective version reports a smaller loss and applies a")
    print("  smaller gradient, by exactly the ratio of the two token")
    print("  counts. Nothing crashes. The run is simply trained at a")
    print("  lower effective learning rate than the one you asked for,")
    print("  and the curve looks like a model that has stopped learning.")

    print()
    print("A FINE-TUNING RUN")
    print("=" * 68)
    model = new_model(seed=0)
    opt = torch.optim.AdamW(param_groups(model), lr=LR, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(3)
    print("  step   loss")
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, STEPS, LR)
        idx = torch.randint(0, len(rows), (BATCH,), generator=gen)
        batch_ids, batch_mask = collate([rows[int(i)] for i in idx])
        loss = sft_loss(model, batch_ids, batch_mask, "response")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 30 == 0 or step == STEPS - 1:
            print("  %4d   %.4f" % (step, loss.item()))

    print()
    print("WHAT THE MODEL NOW ANSWERS")
    print("=" * 68)
    hits = 0
    for p, r in rows[:8]:
        got = answer(model, p)
        ok = got.strip() == r.strip()
        hits += 1 if ok else 0
        print("  %s %-12s expected %-5s got %r"
              % ("ok " if ok else "   ", p, r.strip(), got))
    print()
    print("  %d of 8 exact." % hits)
    print()
    print("  a model this small learns the shape of the task in a")
    print("  hundred and twenty steps: a space, a number, a newline. It")
    print("  does not learn arithmetic. What it learns is that the")
    print("  answer is a number, and that is enough to make the loss")
    print("  fall and the perplexity drop. Reading a fine-tuning curve")
    print("  as evidence of capability is the mistake this chapter")
    print("  exists to prevent.")


if __name__ == "__main__":
    main()
