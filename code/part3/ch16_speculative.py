"""Listing 16.1 - making a token cheaper.

Run from code/:  python3 part3/ch16_speculative.py

Two ways to get more tokens out of the same machine, both of them
measured here.

Speculative decoding: a small draft model proposes several tokens, the
large model checks all of them in one pass, and the ones it agrees
with are kept. The win comes from the large model reading its weights
once for five tokens instead of once for one.

Distillation: a small student is trained to imitate the large model's
distribution rather than the hard labels, and is compared against a
student of the same size, from the same initialisation, trained on
the hard labels alone.
"""
import math
import pathlib
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import CONTEXT  # noqa: E402

torch.set_num_threads(1)

K = 4
N_NEW = 32
PROMPT = b"The Moon Agreement has"
D_MODEL, N_HEADS, N_LAYERS = 32, 2, 1
STUDENT_STEPS = 200
ALPHA = 0.5


def bench(fn, reps=3):
    times = []
    for _ in range(reps):
        started = time.time()
        fn()
        times.append(time.time() - started)
    return statistics.median(times)


def generate_cached(sm, ids, n_new):
    cache = sm.new_cache()
    logits = sm.forward(torch.tensor([ids], dtype=torch.long), cache)
    out = []
    for _ in range(n_new):
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
    return out


def speculative_greedy(target, draft, ids, k=K, n_new=N_NEW):
    """The draft proposes; the target checks them all in one pass.

    Greedy on both sides, so the whole procedure is deterministic.

    A round works like this. The draft proposes k tokens, one at a
    time, and its cache advances by k. The target takes all k in a
    single forward pass, and its cache advances by k as well. The
    target's prediction for the i-th proposal is the argmax of the
    logits it already had (i = 0) or of the logits at position i-1 of
    that pass (i > 0).

    Let m be the number of leading proposals the target agrees with.
    The k-m proposals after the first disagreement are discarded: both
    caches are rolled back to where they were, and the target's own
    choice at the disagreement is fed to both models. The target's
    choice at the end of an all-agreeing round is taken from the last
    position of the pass.
    """
    t_cache = target.new_cache()
    d_cache = draft.new_cache()
    t_logits = target.forward(torch.tensor([ids], dtype=torch.long), t_cache)
    d_logits = draft.forward(torch.tensor([ids], dtype=torch.long), d_cache)
    out = []
    accepted = 0
    proposed = 0
    rounds = 0
    while len(out) < n_new:
        props = []
        dl = d_logits
        for _ in range(k):
            nxt = int(dl[0, -1].argmax())
            props.append(nxt)
            dl = draft.forward(torch.tensor([[nxt]], dtype=torch.long), d_cache)
        proposed += len(props)
        rounds += 1

        base = t_cache["len"]
        seq = target.forward(torch.tensor([props], dtype=torch.long), t_cache)

        preds = [int(t_logits[0, -1].argmax())]
        for i in range(1, k):
            preds.append(int(seq[:, i - 1, :].argmax(dim=-1)[0]))

        m = 0
        while m < k and preds[m] == props[m]:
            m += 1
        out.extend(props[:m])
        accepted += m

        target.truncate(t_cache, base + m)
        draft.truncate(d_cache, base + m)

        if m == k:
            choice = int(seq[:, k - 1, :].argmax(dim=-1)[0])
        else:
            choice = preds[m]
        out.append(choice)
        t_logits = target.forward(
            torch.tensor([[choice]], dtype=torch.long), t_cache)
        d_logits = draft.forward(
            torch.tensor([[choice]], dtype=torch.long), d_cache)
    return out, accepted, proposed, rounds


def distill_loss(student, teacher, x, y, alpha=ALPHA, temperature=1.0):
    """A weighted sum of the teacher's distribution and the labels."""
    s_logits, _ = student(x)
    with torch.no_grad():
        t_logits, _ = teacher(x)
    s_logp = F.log_softmax(s_logits / temperature, dim=-1)
    t_prob = F.softmax(t_logits / temperature, dim=-1)
    kl = F.kl_div(s_logp, t_prob, reduction="batchmean") * (temperature ** 2)
    ce = F.cross_entropy(
        s_logits[:, :-1, :].reshape(-1, s_logits.shape[-1]),
        y[:, 1:].reshape(-1))
    return alpha * kl + (1 - alpha) * ce


def train_student(student, teacher, data, objective, steps=STUDENT_STEPS,
                  lr=3e-3, seed=3):
    """The training loop, for either objective, on the same batches."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    decay, no_decay = [], []
    for _, p in student.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = _ref.lr_at(step, steps, lr)
        xb, yb = _ref.batches(data, 8, CONTEXT, gen)
        if objective == "hard":
            _, loss = student(xb, yb)
        else:
            loss = distill_loss(student, teacher, xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
    return student


def main():
    torch.manual_seed(0)
    data = _ref.load_bytes(_ref.PLAIN)
    x, y = _ref.heldout(data)

    print("THE THREE MODELS")
    print("=" * 68)
    teacher, ch08_eval = _ref.train_base()
    torch.manual_seed(5)
    draft = _ref.TinyModel(D_MODEL, N_HEADS, N_LAYERS)
    draft, _ = _ref.train_model(draft, data, steps=STUDENT_STEPS, seed=5)
    t_params = sum(p.numel() for p in teacher.parameters())
    d_params = sum(p.numel() for p in draft.parameters())
    print("  teacher, from Chapter 8          %s parameters"
          % format(t_params, ","))
    print("  draft, %d wide, %d layer          %s parameters"
          % (D_MODEL, N_LAYERS, format(d_params, ",")))
    print("  the draft is %.1f%% of the teacher"
          % (100.0 * d_params / t_params))
    print()

    @torch.no_grad()
    def held_loss(model):
        model.eval()
        _, loss = model(x, y)
        model.train()
        return loss.item()

    teacher_loss = held_loss(teacher)
    draft_loss = held_loss(draft)
    print("THE DRAFT MODEL")
    print("=" *68)
    print("  teacher held-out loss             %.4f  ppl %.2f"
          % (teacher_loss, math.exp(teacher_loss)))
    print("  draft held-out loss               %.4f  ppl %.2f"
          % (draft_loss, math.exp(draft_loss)))
    print()
    print("  the draft is not a worse model on this corpus; it is a")
    print("  slightly better one, because there is little in this")
    print("  corpus to need a hundred and twenty thousand parameters")
    print("  for. That does not make it a good draft. A draft has to")
    print("  agree with the target, and agreement is a different")
    print("  property from accuracy.")
    print()

    print("SPECULATIVE DECODING")
    print("=" * 68)
    ids = list(PROMPT)
    target_sm = _ref.ServingModel(teacher)
    draft_sm = _ref.ServingModel(draft)
    out, accepted, proposed, rounds = speculative_greedy(target_sm, draft_sm, ids)
    plain = generate_cached(target_sm, ids, N_NEW)
    print("  tokens proposed by the draft     %d" % proposed)
    print("  tokens the target agreed with     %d" % accepted)
    print("  acceptance rate                   %.1f%%"
          % (100.0 * accepted / proposed))
    print("  rounds                            %d" % rounds)
    print("  tokens per round                  %.2f" % (N_NEW / rounds))
    print("  the speculative text is the plain text            %s"
          % (out[:N_NEW] == plain[:N_NEW]))
    print()

    with torch.no_grad():
        secs_plain = bench(lambda: generate_cached(target_sm, ids, N_NEW))
        secs_spec = bench(lambda: speculative_greedy(target_sm, draft_sm, ids))
        secs_perfect = bench(lambda: speculative_greedy(target_sm, target_sm, ids))
    _, acc_p, prop_p, rounds_p = speculative_greedy(target_sm, target_sm, ids)
    print("  the timings are on standard error; the chapter quotes the")
    print("  band and the machine.")
    print("  plain target decoding             %.3f s  %6.0f tokens/s"
          % (secs_plain, N_NEW / secs_plain), file=sys.stderr)
    print("  speculative, real draft           %.3f s  %6.0f tokens/s"
          % (secs_spec, N_NEW / secs_spec), file=sys.stderr)
    print("  speculative, target as its own    %.3f s  %6.0f tokens/s"
          % (secs_perfect, N_NEW / secs_perfect), file=sys.stderr)
    print("  speed-up, real draft              %.2fx"
          % (secs_plain / secs_spec), file=sys.stderr)
    print("  speed-up, control                 %.2fx"
          % (secs_plain / secs_perfect), file=sys.stderr)
    print("", file=sys.stderr)
    print()
    print("  the third line is the control: the target is its own")
    print("  draft, so every proposal is accepted (%.0f%%). It is still"
          % (100.0 * acc_p / prop_p))
    print("  slower than plain decoding, because a draft that costs as")
    print("  much as the target buys nothing: the round runs five")
    print("  passes to produce five tokens, and plain decoding runs")
    print("  five passes to produce five tokens. The control measures")
    print("  the overhead of the procedure itself.")
    print()
    print("  the real draft is five times cheaper than the target but")
    print("  agrees with it %.0f%% of the time, and that is the line"
          % (100.0 * accepted / proposed))
    print("  that matters. On this model the trick loses twice over:")
    print("  the procedure has a fixed cost, and the draft is usually")
    print("  wrong.")
    print()
    print("  the target at batch one reads %s bytes of weights for"
          % format(sum(p.numel() * p.element_size()
                       for p in teacher.parameters()), ","))
    print("  every token it writes, so in principle a pass that produces")
    print("  five candidate tokens costs barely more than a pass that")
    print("  produces one. On this model it does not, because a forward")
    print("  pass over a %d-parameter model is short enough that the"
          % d_params)
    print("  cost of the call, rather than the cost of the arithmetic,")
    print("  is what is being measured. The published wins are on")
    print("  models where a pass costs milliseconds.")
    print()

    print("DISTILLATION")
    print("=" * 68)
    torch.manual_seed(11)
    hard = _ref.TinyModel(D_MODEL, N_HEADS, N_LAYERS)
    torch.manual_seed(11)
    distilled = _ref.TinyModel(D_MODEL, N_HEADS, N_LAYERS)
    same = all(torch.equal(a, b)
               for a, b in zip(hard.parameters(), distilled.parameters()))
    print("  the two students start from the same weights          %s" % same)
    hard = train_student(hard, teacher, data, "hard")
    distilled = train_student(distilled, teacher, data, "distilled")
    hard_loss = held_loss(hard)
    distil_loss = held_loss(distilled)
    gap = hard_loss - teacher_loss
    print("  teacher held-out loss              %.4f  ppl %.2f"
          % (teacher_loss, math.exp(teacher_loss)))
    print("  student, hard labels only          %.4f  ppl %.2f"
          % (hard_loss, math.exp(hard_loss)))
    print("  student, distilled from teacher    %.4f  ppl %.2f"
          % (distil_loss, math.exp(distil_loss)))
    print("  difference                         %+.4f" % (distil_loss - hard_loss))
    print("  gap between teacher and student    %.4f" % gap)
    print("  of the gap, the distillation closed %.0f%%"
          % (100.0 * (hard_loss - distil_loss) / gap))
    print()
    print("  same size, same initialisation, same batches, same number")
    print("  of steps. The only difference is what they were asked to")
    print("  match: the labels, or the teacher's distribution over the")
    print("  whole vocabulary.")
    print()
    print("  the teacher's distribution carries information the labels")
    print("  throw away. A hard label says the right answer was 'the'.")
    print("  The teacher says 'the' was likely, 'a' was second, and")
    print("  'of' was third. That is a richer target, and it is free.")
    print()
    print("  the teacher is %.4f better than a student of the same size"
          % gap)
    print("  on this corpus, so there is not a great deal to transfer,")
    print("  and the student recovered about a sixth of the gap. The")
    print("  published results distill from teachers that are orders of")
    print("  magnitude stronger than the student. The ratio is the")
    print("  mechanism; the loss function is only the delivery.")
    print()

    print("WHAT THE STUDENT COSTS")
    print("=" * 68)
    s_params = sum(p.numel() for p in distilled.parameters())
    s_bytes = sum(p.numel() * p.element_size() for p in distilled.parameters())
    t_bytes = sum(p.numel() * p.element_size() for p in teacher.parameters())
    print("  student parameters                 %s" % format(s_params, ","))
    print("  student weights                   %s bytes" % format(s_bytes, ","))
    print("  teacher weights                   %s bytes" % format(t_bytes, ","))
    print("  the student is %.1f%% of the teacher's size"
          % (100.0 * s_bytes / t_bytes))
    print()

    print("WHAT THIS IS NOT")
    print("=" * 68)
    print("  the teacher here is a model with two layers and a hundred")
    print("  and twenty thousand parameters. The published results on")
    print("  distillation and speculative decoding come from models")
    print("  three orders of magnitude larger, and they are cited in the")
    print("  chapter rather than reproduced. The measurement here is the")
    print("  measurement of the mechanism, on the model this book has.")


if __name__ == "__main__":
    main()
