"""Listing 12.1 - reinforcement learning with a verifiable reward.

Run from code/:  python3 part2/ch12_grpo.py

RLHF needs a reward model, which needs preference data, which needs people.
RLVR replaces the reward model with a checker: a function that says whether
a completion is right. For arithmetic, a checker is three lines of code and
it never gets tired and it never disagrees with itself.

GRPO is the particular form this listing implements. For each prompt it
samples a group of completions, scores them with the checker, and computes
an advantage by comparing each completion's reward with the mean of its
group. The policy is then pushed up on the better-than-average completions
and down on the worse-than-average ones. There is no value function and
no critic, which is where most of the machinery goes away.

The task is copying, not arithmetic, and that is deliberate. The point of
the listing is the mechanism, and the mechanism needs a policy that is
sometimes right: a group in which every completion earns the same reward
has no variance, no advantage, and no gradient. So the listing starts
from a policy that has been briefly fine-tuned on the task and is still
improving, which is the situation RLVR is used in and the situation in
which it does something.
"""
import torch
import torch.nn.functional as F

from _common import VOCAB, CONTEXT, new_model, param_groups, cosine_lr
from ch10_sft import encode, collate, sft_loss

torch.manual_seed(0)
torch.set_num_threads(2)

BATCH = 3
GROUP = 6
COMPLETION = 8
SFT_STEPS = 300
GRPO_STEPS = 200
LR = 2e-3
TEMP = 1.0
PAD = 0


def copy_dataset(n=128, seed=13):
    """A copy task with a checker.

    prompt:    "repeat: 2468"
    response:  " 2468"
    """
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        digits = "".join(str(int(torch.randint(0, 10, (1,), generator=g)))
                         for _ in range(4))
        rows.append(("repeat: " + digits, " " + digits))
    return rows


def check(prompt, completion):
    """The verifiable reward: graded partial credit.

    The reward is the fraction of the requested digits that the
    completion reproduces, in order, before it first gets one wrong. The
    model has to learn to copy and to stop, and the checker does not
    care what follows a correct prefix.

    The reward is graded rather than all-or-nothing, and that matters
    more than it looks. A binary reward gives a group signal only when
    the group contains both a correct and an incorrect completion. If the
    policy always fails, every group is uniform and the gradient is
    zero; if the policy always succeeds, the same is true. Grading the
    reward gives a group a gradient across the whole range of partial
    competence, which is why rubrics with partial credit are what a
    frontier lab actually runs on tasks where a binary answer is too
    harsh to learn from.
    """
    want = prompt.split(":")[-1].strip()
    got = completion.strip()
    matched = 0
    for w, g in zip(want, got):
        if w != g:
            break
        matched += 1
    return matched / max(1, len(want))


def encode_prompt(prompt, maxlen=16):
    ids = list(prompt.encode())[:maxlen]
    while len(ids) < maxlen:
        ids.append(PAD)
    return ids


@torch.no_grad()
def sample_group(model, prompt_ids, generator):
    """Sample a whole group of completions at once.

    The group is sampled as a single batch, which is one forward pass per
    generated token rather than one per completion per token.
    """
    model.eval()
    G = len(prompt_ids)
    ids = [list(p) for p in prompt_ids]
    for _ in range(COMPLETION):
        window = torch.tensor([i[-CONTEXT:] for i in ids], dtype=torch.long)
        logits, _ = model(window)
        probs = torch.softmax(logits[:, -1, :] / TEMP, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        for k in range(G):
            ids[k].append(int(nxt[k]))
    model.train()
    return [i[len(p):] for i, p in zip(ids, prompt_ids)], ids


def group_advantages(rewards):
    """Group-relative advantage: the reward minus the group mean."""
    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std(unbiased=False)
    if float(std) < 1e-6:
        return torch.zeros_like(r), float(mean), 0.0
    return (r - mean) / std, float(mean), float(std)


def grpo_loss(model, prompts, generator):
    """The GRPO objective, on sampled completions.

    A group in which every completion earned the same reward has no
    variance, so it has no advantage, and it contributes nothing to the
    gradient. That is not a bug in the algorithm; it is the algorithm
    working. The listing counts those groups and reports them.
    """
    loss = torch.zeros((), dtype=torch.float32)
    stats = []
    dead_groups = 0
    for prompt in prompts:
        pid = encode_prompt(prompt)
        comps, fulls = sample_group(model, [pid] * GROUP, generator)
        rewards = [check(prompt, bytes(c).decode("utf-8", "replace"))
                   for c in comps]
        adv, mean, std = group_advantages(rewards)
        if float(std) < 1e-6:
            dead_groups += 1
        for comp, full, a in zip(comps, fulls, adv.tolist()):
            if abs(a) < 1e-6:
                continue
            ids = torch.tensor([full], dtype=torch.long)
            logits, _ = model(ids)
            # the completion occupies the last n tokens; the log
            # probability of each is read off the position before it
            start = len(full) - len(comp) - 1
            n = len(comp)
            lp = -F.cross_entropy(
                logits[0, start:start + n, :],
                ids[0, start + 1:start + 1 + n],
                reduction="none")
            loss = loss + a * lp.sum()
        stats.append((mean, rewards))
    if not loss.requires_grad:
        loss = loss + 0.0 * sum(p.sum() for p in model.parameters())
    return loss / max(1, len(prompts)), stats, dead_groups


def main():
    rows = copy_dataset()
    print("THE TASK")
    print("=" * 68)
    print("  %d prompts, each four digits to repeat" % len(rows))
    for p, r in rows[:4]:
        print("    %-16r -> %r" % (p, r))
    print()
    print("  the reward is a function of the answer, not of the answer's")
    print("  style. There is no reward model to train, no preference")
    print("  data to collect, and no critic to destabilise the run.")
    print()
    print("  the reward is graded: the fraction of the four digits that")
    print("  the completion reproduces before it first goes wrong.")

    print()
    print("STAGE ONE: A BRIEF FINE-TUNE, TO GET A POLICY THAT IS ALMOST RIGHT")
    print("=" * 68)
    model = new_model(seed=2)
    opt = torch.optim.AdamW(param_groups(model), lr=LR, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(4)
    for step in range(SFT_STEPS):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, SFT_STEPS, LR)
        idx = torch.randint(0, len(rows), (8,), generator=gen)
        ids, mask = collate([rows[int(i)] for i in idx])
        loss = sft_loss(model, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print("  %d steps of supervised fine-tuning, then the policy is" % SFT_STEPS)
    print("  copying, and still getting it wrong sometimes.")

    print()
    print("STAGE TWO: GRPO, WITH A CHECKER FOR A REWARD")
    print("=" * 68)
    opt = torch.optim.AdamW(param_groups(model), lr=LR, betas=(0.9, 0.95))
    print("  step   loss       group mean reward   correct   dead groups")
    for step in range(GRPO_STEPS):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, GRPO_STEPS, LR)
        idx = torch.randint(0, len(rows), (BATCH,), generator=gen)
        prompts = [rows[int(i)][0] for i in idx]
        loss, stats, dead = grpo_loss(model, prompts, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == GRPO_STEPS - 1:
            mean_r = sum(m for m, _ in stats) / max(1, len(stats))
            solved = sum(1 for m, rw in stats for r in rw if r >= 1.0)
            total = sum(len(rw) for _, rw in stats)
            print("  %4d   %+.4f      %6.3f              %2d/%2d      %d/%d"
                  % (step, loss.item(), mean_r, solved, total,
                     dead, len(stats)))
    print()
    print("  the group mean reward is the number to watch. It is the")
    print("  fraction of sampled completions that pass the checker, and")
    print("  it is measured against the policy itself, not against a")
    print("  target.")
    print()
    print("  the dead groups are the ones to understand. A group in which")
    print("  every completion earned the same reward has no advantage and")
    print("  no gradient. Early on, when the policy is uniformly wrong,")
    print("  every group is dead and the run does nothing. That is the")
    print("  reason RLVR is applied to a policy that is already partly")
    print("  right: a policy that always fails teaches the algorithm")
    print("  nothing at all.")

    print()
    print("WHY GROUP RELATIVE")
    print("=" * 68)
    print("  the advantage of a completion is how it did relative to the")
    print("  other completions of the same prompt. That removes the")
    print("  baseline, which is what a value function was for. Without")
    print("  a baseline, a completion that is merely average would look")
    print("  like a failure, and the policy would be pushed to imitate")
    print("  the best of a group it cannot explain.")
    print()
    print("  the cost of removing it is variance: with a group of %d," % GROUP)
    print("  the estimate of the baseline is noisy, and a group of one")
    print("  would leave nothing to compare against. This is the")
    print("  engineering reason the group size is a hyperparameter and")
    print("  not an arbitrary number.")


if __name__ == "__main__":
    main()
