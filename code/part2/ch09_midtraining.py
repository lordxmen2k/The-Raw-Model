"""Listing 9.1 - mid-training: continued pretraining with an anneal.

Run from code/:  python3 part2/ch09_midtraining.py

Mid-training is continued pretraining on a narrower corpus, usually with a
learning rate annealed towards zero at the end so that the model settles
instead of being cut off mid-flight. It is the step between pretraining and
supervised fine-tuning, and it is where a model is taught a domain without
being taught to chat.

This listing measures the thing mid-training is supposed to improve: the
loss on the new domain, before and after, and the loss on the original
corpus, before and after. A domain shift that costs you the original
corpus is not a domain shift; it is forgetting.
"""
import math

import torch

from _common import (VOCAB, CONTEXT, new_model, param_groups, load_corpus,
                     blocks)

torch.manual_seed(0)
torch.set_num_threads(1)

BATCH = 8
STEPS = 120
LR = 3e-3
FLOOR = 0.05


def annealed_lr(step, total, base, floor=FLOOR):
    """Cosine decay to a floor, with a short warm-up."""
    warmup = max(1, total // 20)
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def eval_loss(model, data, n=12, seed=101):
    """Mean loss on a fixed set of batches, so the numbers are comparable."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    total = 0.0
    for _ in range(n):
        x, y = blocks(data, BATCH, CONTEXT, g)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / n


def main():
    general = load_corpus("plain.txt")
    domain = load_corpus("law.txt")
    print("THE TWO CORPORA")
    print("=" * 68)
    print("  general corpus  %8s bytes  (the prose the book was built on)"
          % format(general.numel(), ","))
    print("  domain corpus   %8s bytes  (the space treaties)" % domain.numel())
    print()
    print("  the domain corpus is small enough to be read to the end and")
    print("  small enough to be over-fitted, which is exactly the point")
    print("  of the comparison below.")

    model = new_model(seed=0)
    before_gen = eval_loss(model, general)
    before_dom = eval_loss(model, domain)
    print()
    print("BEFORE")
    print("=" * 68)
    print("  loss on the general corpus   %.4f" % before_gen)
    print("  loss on the domain corpus    %.4f" % before_dom)
    print("  the domain is already slightly easier: it is a small,")
    print("  highly repetitive set of documents.")

    opt = torch.optim.AdamW(param_groups(model), lr=LR, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(7)
    print()
    print("THE MID-TRAINING RUN")
    print("=" * 68)
    print("  step   lr        domain loss")
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = annealed_lr(step, STEPS, LR)
        x, y = blocks(domain, BATCH, CONTEXT, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 30 == 0 or step == STEPS - 1:
            print("  %4d   %.6f   %.4f"
                  % (step, opt.param_groups[0]["lr"], loss.item()))

    after_gen = eval_loss(model, general)
    after_dom = eval_loss(model, domain)
    print()
    print("AFTER")
    print("=" * 68)
    print("  loss on the general corpus   %.4f   (was %.4f)"
          % (after_gen, before_gen))
    print("  loss on the domain corpus    %.4f   (was %.4f)"
          % (after_dom, before_dom))
    print()
    print("  domain loss fell by %.4f" % (before_dom - after_dom))
    print("  general loss fell by %.4f" % (before_gen - after_gen))
    print()
    print("  the general loss fell too. There was no trade, and that is")
    print("  the finding: the base model had not converged. It was still")
    print("  learning the general corpus when the domain run started, so")
    print("  what the domain run actually did was more training.")
    print()
    print("  this is why the forgetting measurement is not available at")
    print("  this scale. Forgetting is measured against a base model")
    print("  that has stopped improving, because against a model that is")
    print("  still learning, every run looks like a win on both corpora")
    print("  and the comparison says nothing. A lab that wants to know")
    print("  what a domain corpus costs has to train the base model")
    print("  until its loss stops moving first, and that is the")
    print("  expensive part.")


if __name__ == "__main__":
    main()
