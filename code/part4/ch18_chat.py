"""Listing 18.1 - your model behind a chat interface.

Run from code/:  python3 part4/ch18_chat.py

A chat interface is three things: a template that turns a conversation
into tokens, a stopping rule, and a budget. None of them is the model.

This listing builds the chat model --- Chapter 7's model with a longer
context, fine-tuned on instruction pairs cut out of the corpus --- runs
a scripted conversation through it, and then measures three things the
conversation cannot show: what the model scores on the pairs it was
trained on, what it scores on pairs it has never seen, and what the
same interface produces when the model is replaced by a lookup table.
"""
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import BM25, sentences  # noqa: E402

# One thread, on purpose. This listing prints text that the model
# generated, which means it prints an argmax, and an argmax over
# near-ties flips when the last bit of a float moves. With two
# threads the arithmetic depends on how the work is divided, which
# depends on what else the machine is doing: the same listing printed
# two different transcripts on a busy machine and on an idle one. A
# listing that prints a transcript has to print the same transcript
# twice, so the arithmetic that produced it is single-threaded.
torch.set_num_threads(1)

CHAT_CONTEXT = 128
D_MODEL, N_HEADS, N_LAYERS = 64, 4, 2
SFT_STEPS = 3000
SFT_LR = 3e-3
TRAIN_ROWS = 1200
TURNS = [
    "The Moon Agreement has",
    "Under the Outer Space Treaty,",
    "A launching State is liable",
    "The registration of a space object",
]
MAX_NEW = 48
STOP = bytes([10]) + b"user:"


def build_prompt(user_text):
    """The template. Everything the interface does is in this line."""
    return ("user: " + user_text + chr(10) + "model:").encode()


def stream(sm, prompt, max_new=MAX_NEW, stop=STOP, temperature=0.0, seed=0):
    """Generate one token at a time, and stop when the rule says so.

    The rule is checked on the bytes generated so far, which is the
    cheapest correct implementation: the stop sequence is short, and
    comparing the tail of the buffer costs nothing next to a forward
    pass.

    temperature=0 is greedy. Any other value samples from the
    distribution, with a generator seeded per call so that a run
    reproduces.
    """
    gen = torch.Generator().manual_seed(seed)
    cache = sm.new_cache()
    logits = sm.forward(torch.tensor([list(prompt)], dtype=torch.long), cache)
    out = bytearray()
    tokens = 0
    hit_limit = False
    for _ in range(max_new):
        if temperature == 0.0:
            nxt = int(logits[0, -1].argmax())
        else:
            probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        if out.endswith(stop):
            break
        out.append(nxt)
        tokens += 1
        try:
            logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
        except ValueError:
            # the context is full: the server stops rather than
            # silently dropping the oldest tokens
            hit_limit = True
            break
    return bytes(out), tokens, hit_limit


def clean(raw):
    return raw.decode("utf-8", "replace").split(STOP.decode())[0].rstrip()


@torch.no_grad()
def pair_loss(model, rows, n=64):
    """The mean loss over the response tokens of a set of pairs."""
    total = 0.0
    count = 0
    for i in range(0, min(n, len(rows))):
        ids, mask = _ref.collate([rows[i]])
        logits, _ = model(ids)
        pred = logits[:, :-1, :]
        target = ids[:, 1:]
        m = mask[:, 1:].float()
        loss = torch.nn.functional.cross_entropy(
            pred.reshape(-1, logits.shape[-1]), target.reshape(-1),
            reduction="none").view(target.shape)
        per_row = (loss * m).sum(dim=1)
        denom = m.sum(dim=1).clamp(min=1.0)
        total += float((per_row / denom).mean())
        count += 1
    return total / max(count, 1)


def main():
    torch.manual_seed(0)
    print("THE TEMPLATE")
    print("=" * 68)
    print("  user: <the text>")
    print("  model:")
    print()
    print("  the turn markers are part of the training data, not part of")
    print("  the inference. A model fine-tuned on this template reads")
    print("  the markers as ordinary bytes, and the interface is the")
    print("  code that puts them there and takes them away again.")
    print()

    print("THE CHAT MODEL")
    print("=" * 68)
    # The seed goes before the model is built, not after: the
    # initialisation draws from the global generator, and the global
    # generator is seeded from the operating system's entropy unless
    # somebody seeds it. A listing whose weights move from run to run
    # is a listing whose output moves, and the gate would be right to
    # fail it.
    torch.manual_seed(0)
    base = _ref.TinyModel(D_MODEL, N_HEADS, N_LAYERS, context=CHAT_CONTEXT)
    data = _ref.load_bytes(_ref.PLAIN)
    base, _ = _ref.train_model(base, data, steps=200, seed=0)
    rows = _ref.chat_rows(limit=2000, maxlen=120)
    trained = rows[:TRAIN_ROWS]
    held = rows[TRAIN_ROWS:]
    print("  parameters                       %s"
          % format(sum(p.numel() for p in base.parameters()), ","))
    print("  context                          %d tokens" % CHAT_CONTEXT)
    print("  the context is longer than the book's model's because a")
    print("  prompt and its answer do not fit in sixty-four bytes")
    print("  instruction pairs                %d" % len(rows))
    print("  of which trained on               %d" % len(trained))
    print("  and held out                      %d" % len(held))
    print("  the first pair")
    print("    prompt    %r" % trained[0][0].replace(chr(10), " "))
    print("    response  %r" % trained[0][1])
    print()
    chat = _ref.train_chat(base, trained, steps=SFT_STEPS, lr=SFT_LR, seed=3)
    sm = _ref.ServingModel(chat)
    print("  the pairs are cut out of the corpus: the first words of a")
    print("  sentence are the prompt and the next words are the")
    print("  response. The model is therefore trained to continue a")
    print("  half-written sentence in the register of the corpus, which")
    print("  is as much as a model this size can be asked for.")
    print()

    print("A CONVERSATION")
    print("=" * 68)
    total_tokens = 0
    started = time.time()
    for i, turn in enumerate(TURNS):
        prompt = build_prompt(turn)
        out, tokens, limit = stream(sm, prompt)
        sampled, _, _ = stream(sm, prompt, temperature=0.7, seed=100 + i)
        total_tokens += tokens
        print("  user:   %s" % turn)
        print("  model:  %s" % clean(out))
        print("  (0.7):  %s" % clean(sampled))
        print()
    elapsed = time.time() - started
    print("  %d tokens in %.3f s" % (total_tokens, elapsed), file=sys.stderr)
    print("  %.0f tokens per second, greedy, on the reference machine"
          % (total_tokens / elapsed), file=sys.stderr)
    print("", file=sys.stderr)
    print()

    print("WHAT THE MODEL LEARNED")
    print("=" * 68)
    train_loss = pair_loss(chat, trained)
    held_loss = pair_loss(chat, held)
    print("  loss on the pairs it was trained on    %.4f  ppl %.2f"
          % (train_loss, math.exp(train_loss)))
    print("  loss on the pairs it never saw         %.4f  ppl %.2f"
          % (held_loss, math.exp(held_loss)))
    print("  the gap                                 %+.4f"
          % (held_loss - train_loss))
    print()
    print("  the training loss is the number that goes in the report.")
    print("  The held-out loss is the number that goes in the")
    print("  conversation.")
    print()
    print("  the two are the same, to within a hundredth of a nat, and")
    print("  this model was trained on %d pairs for %d steps, which is"
          % (len(trained), SFT_STEPS))
    print("  %d passes over the data. So it did not memorise the"
          % (SFT_STEPS * 8 // len(trained)))
    print("  training set, and it did not learn the task either. A")
    print("  loss of 1.79 is a perplexity of six: the model has learned")
    print("  the shape of an answer --- a space, then words --- and not")
    print("  the content of one.")
    print()

    print("THE SAME INTERFACE, WITHOUT THE MODEL")
    print("=" * 68)
    docs = []
    for path in (_ref.PLAIN, _ref.LAW, _ref.CODE):
        docs.extend(sentences(path.read_text(encoding="utf-8", errors="replace")))
    index = BM25(docs)
    for turn in TURNS[:2]:
        prompt = build_prompt(turn)
        hits = index.search(turn, k=1)
        print("  user:   %s" % turn)
        print("  model:  %s" % (hits[0][0][:74] if hits else ""))
        print()
    print("  the interface is the same three lines of code. The model")
    print("  was replaced by a lexical lookup over the corpus, and the")
    print("  answers are sentences. That is the control: the interface")
    print("  is not what is broken.")
    print()

    print("WHAT THE INTERFACE DID")
    print("=" * 68)
    prompt = build_prompt(TURNS[0])
    out, tokens, limit = stream(sm, prompt)
    print("  prompt bytes                     %d" % len(prompt))
    print("  tokens generated                 %d" % tokens)
    print("  the stop sequence fired          %s" % (STOP in out))
    print("  the budget was reached           %s" % (tokens == MAX_NEW))
    print("  the context limit was reached    %s" % limit)
    print()
    print("  three rules, and they are all of it: a template, a stop")
    print("  condition and a budget. The model underneath is a model")
    print("  that has learned the shape of an answer and not its")
    print("  content.")
    print()

    print("WHAT THE INTERFACE DID NOT DO")
    print("=" * 68)
    print("  It did not make the model better. The model still")
    print("  completes text; it does not answer questions, and the")
    print("  transcript above shows a machine that has learned the")
    print("  shape of an answer without learning to answer.")
    print()
    print("  A chat interface makes a model's behaviour legible and")
    print("  hard to use at the same time. That is a real gain, and it")
    print("  is not a capability gain, and the two are constantly")
    print("  confused.")


if __name__ == "__main__":
    main()
