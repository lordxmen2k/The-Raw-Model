"""Listing 11.1 - direct preference optimisation, from the formula.

Run from code/:  python3 part2/ch11_dpo.py

DPO removes the reward model. Instead of learning what humans prefer and
then optimising a policy against that learned value, you take the policy
itself and ask it to prefer the chosen completion over the rejected one,
relative to a frozen reference.

That is the whole idea, and the formula is short enough to write out:

    loss = -log sigmoid( beta * ( (logp_chosen - logp_ref)
                               - (logp_rejected - logp_ref) ) )

The reference model is the only complication, and it is the reason DPO is
stable: the quantity being maximised is the gap to a fixed point, so the
policy cannot run away by moving both completions at once.
"""
import copy
import math

import torch
import torch.nn.functional as F

from _common import VOCAB, CONTEXT, new_model, param_groups, cosine_lr
from ch10_sft import make_dataset, encode

torch.manual_seed(0)
torch.set_num_threads(1)

BATCH = 8
STEPS = 200
LR = 1e-3
BETA = 0.1


def sequence_logprob(model, ids, mask):
    """Summed log probability of the masked (response) tokens."""
    logits, _ = model(ids)
    pred = logits[:, :-1, :]
    target = ids[:, 1:]
    m = mask[:, 1:].float()
    lp = -F.cross_entropy(
        pred.reshape(-1, VOCAB), target.reshape(-1),
        reduction="none")
    lp = lp.view(target.shape)
    return (lp * m).sum(dim=1)


def dpo_loss(policy, reference, c_ids, c_mask, r_ids, r_mask, beta=BETA):
    """The DPO objective, on paired chosen and rejected sequences."""
    pol_c = sequence_logprob(policy, c_ids, c_mask)
    pol_r = sequence_logprob(policy, r_ids, r_mask)
    with torch.no_grad():
        ref_c = sequence_logprob(reference, c_ids, c_mask)
        ref_r = sequence_logprob(reference, r_ids, r_mask)
    logits = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    return -F.logsigmoid(logits).mean(), logits


def make_pairs(rows, seed=5):
    """A chosen response and a rejected response for each prompt.

    The rejected answer is the correct answer with a different number, so
    the pair differs in content rather than in style.
    """
    g = torch.Generator().manual_seed(seed)
    pairs = []
    for p, r in rows:
        good = r.strip()
        wrong = str((int(good) + 1 + int(torch.randint(0, 8, (1,), generator=g)))
                     % 100)
        pairs.append((p, " " + good, " " + wrong))
    return pairs


def collate_pairs(pairs):
    c = [encode(p, r) for p, r, _ in pairs]
    rj = [encode(p, w) for p, _, w in pairs]
    return (torch.tensor([e[0] for e in c], dtype=torch.long),
            torch.tensor([e[1] for e in c], dtype=torch.long),
            torch.tensor([e[0] for e in rj], dtype=torch.long),
            torch.tensor([e[1] for e in rj], dtype=torch.long))


def main():
    rows = make_dataset()
    pairs = make_pairs(rows)
    print("THE PREFERENCE DATA")
    print("=" * 68)
    for p, c, r in pairs[:4]:
        print("    %-12s  chosen %-5r  rejected %r" % (p, c, r))
    print()
    print("  the two responses differ in one number. A preference pair that")
    print("  differs in style teaches style; one that differs in content")
    print("  teaches content.")

    print()
    print("THE OBJECTIVE")
    print("=" * 68)
    policy = new_model(seed=1)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad_(False)

    batch = collate_pairs(pairs[:BATCH])
    loss, logits = dpo_loss(policy, reference, *batch)
    print("  at the start, the policy and the reference are identical:")
    print("    margin (logp_chosen - logp_ref)  %+.6f" % logits.mean().item())
    print("    loss                             %.6f" % loss.item())
    print("    -log sigmoid(0)                  %.6f" % (-math.log(0.5)))
    print()
    print("  the loss starts at log 2 because the policy has no opinion")
    print("  yet, and an undecided policy loses exactly half the time.")

    print()
    print("A DPO RUN")
    print("=" * 68)
    policy = new_model(seed=1)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(policy), lr=LR, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(9)
    print("  step   loss      margin   chosen-wins")
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, STEPS, LR)
        idx = torch.randint(0, len(pairs), (BATCH,), generator=gen)
        loss, logits = dpo_loss(
            policy, reference, *collate_pairs([pairs[int(i)] for i in idx]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 40 == 0 or step == STEPS - 1:
            wins = (logits > 0).float().mean().item()
            print("  %4d   %.4f   %+.4f   %5.1f%%"
                  % (step, loss.item(), logits.mean().item(), 100 * wins))

    print()
    print("  the margin is the quantity DPO actually moves: how much more")
    print("  the policy prefers the chosen completion than the reference")
    print("  does. The loss falls as the margin grows, and the margin")
    print("  cannot grow by moving both completions, because the")
    print("  reference is frozen. That constraint is the whole of the")
    print("  stability argument.")

    print()
    print("WHAT IT DID AND DID NOT DO")
    print("=" * 68)
    print("  the model now prefers the correct answer to a wrong one by a")
    print("  measurable margin. It has not learned arithmetic. A")
    print("  preference is a statement about which of two things to")
    print("  prefer, and a model can learn that preference perfectly")
    print("  while still being unable to compute either of them.")


if __name__ == "__main__":
    main()
