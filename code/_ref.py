"""Shared plumbing for Parts IV and V of The Raw Model.

The book has one model. Chapters 1 to 12 built it; this file is the
place it lives from here on, so that the serving code, the retrieval
code and the agent code all talk to the same weights.

Three things are here:

1. The training recipe of Listing 8.1, reproduced exactly. Calling
   train_base() gives back the model of Chapter 8, bit for bit, and the
   listing checks that it does by landing on the same loss.

2. ServingModel: the transformer of Chapter 7 written out again, this
   time so that it can keep a KV cache. nn.MultiheadAttention will not
   hand you its keys and values, and a serving stack without them is a
   serving stack that recomputes the whole prefix for every token. The
   two implementations are checked against each other.

3. A BM25 index and the chat dataset, because retrieval and the agent
   loop both need them.

Nothing here is a hidden dependency. Every line that matters is
quoted in the chapter that uses it.
"""
import math
import pathlib
import re
import sys

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "part1"))

from ch07_model import (  # noqa: E402
    Model, VOCAB, D_MODEL, N_HEADS, N_LAYERS, CONTEXT, D_FF,
)

DATA = ROOT / "data"
PLAIN = DATA / "plain.txt"
LAW = DATA / "law.txt"
CODE = DATA / "code.txt"

BATCH = 8
STEPS = 200
LR = 3e-3


# ----------------------------------------------------------------------
#  The corpus and the batches
# ----------------------------------------------------------------------

def load_bytes(path, limit=None):
    raw = pathlib.Path(path).read_bytes()
    if limit:
        raw = raw[:limit]
    return torch.tensor(list(raw), dtype=torch.long)


def lr_at(step, total, base):
    """Linear warm-up then cosine decay, the schedule of Listing 8.1."""
    warmup = max(1, total // 20)
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def batches(data, batch, ctx, generator):
    """Contiguous blocks of the corpus, drawn from the generator."""
    hi = data.numel() - ctx - 1
    starts = torch.randint(0, hi, (batch,), generator=generator)
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + 1 + ctx] for s in starts])
    return x, y


def train_base(steps=STEPS, lr=LR):
    """The run of Listing 8.1, reproduced exactly.

    The evaluation draws are repeated too. They consume the batch
    generator, so leaving them out would shift every later batch by one
    and land on a different model.
    """
    torch.manual_seed(0)
    torch.set_num_threads(1)
    data = load_bytes(PLAIN)
    gen = torch.Generator().manual_seed(0)
    last_eval = None
    # Listing 8.1 builds a Model() inside a print statement, to count
    # the parameters, and throws it away. That construction consumes
    # the global random number generator, so the model that is
    # actually trained is initialised from a later point in the
    # stream than it would otherwise be. The throwaway is repeated
    # here so that the weights are the weights of Chapter 8 and not
    # the weights of a nearly identical run.
    Model()
    model = Model()
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        x, y = batches(data, BATCH, CONTEXT, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == steps - 1:
            last_eval = evaluate(model, data, 4, gen)
    return model, last_eval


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
def evaluate(model, data, n_batches, gen):
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = batches(data, BATCH, CONTEXT, gen)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / n_batches


# ----------------------------------------------------------------------
#  The model again, with somewhere to put the keys and values
# ----------------------------------------------------------------------

class TinyBlock(torch.nn.Module):
    """The block of Chapter 7, with its dimensions lifted out.

    Chapter 7's model is fixed at sixty-four wide. A draft model and a
    student model have to be smaller than that, so the same block is
    written here with its shape as an argument. It is the same code.
    """

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = torch.nn.LayerNorm(d_model)
        self.attn = torch.nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = torch.nn.LayerNorm(d_model)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff),
            torch.nn.GELU(),
            torch.nn.Linear(d_ff, d_model),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyModel(torch.nn.Module):
    """The model of Chapter 7, with its dimensions lifted out."""

    def __init__(self, d_model=32, n_heads=2, n_layers=1,
                 context=CONTEXT, vocab=VOCAB):
        super().__init__()
        d_ff = 4 * d_model
        self.tok = torch.nn.Embedding(vocab, d_model)
        self.pos = torch.nn.Embedding(context, d_model)
        self.blocks = torch.nn.ModuleList(
            [TinyBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.context = context
        self.vocab = vocab
        self.reset_parameters()

    def reset_parameters(self):
        """The initialisation of Chapter 7, unchanged."""
        for m in self.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, torch.nn.Linear) and m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, torch.nn.LayerNorm):
                torch.nn.init.ones_(m.weight)
                torch.nn.init.zeros_(m.bias)
        scale = 1.0 / math.sqrt(2 * len(self.blocks))
        for name, p in self.named_parameters():
            if name.endswith("attn.out_proj.weight") or name.endswith("mlp.2.weight"):
                with torch.no_grad():
                    p.mul_(scale)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))[None, :, :]
        mask = ~torch.tril(torch.ones(T, T, dtype=torch.bool))
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            targets[:, 1:].reshape(-1))
        return logits, loss


def train_model(model, data, steps=STEPS, lr=LR, seed=0, batch=BATCH,
                ctx=CONTEXT, eval_every=25):
    """The training loop of Listing 8.1, for any model of this family."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    last = None
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        x, y = batches(data, batch, ctx, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if eval_every and (step % eval_every == 0 or step == steps - 1):
            last = evaluate(model, data, 4, gen)
    return model, last


class ServingModel:
    """The transformer of Chapter 7, written out so it can cache.

    The weights are the trained weights; the arithmetic is the same
    arithmetic, done with the keys and values kept instead of thrown
    away. A forward pass over a prefix of length T recomputes T
    attention rows; a cached pass over one new token computes one.
    """

    def __init__(self, module):
        self.m = module
        blk0 = module.blocks[0]
        self.n_layers = len(module.blocks)
        self.d_model = blk0.ln1.normalized_shape[0]
        self.n_heads = blk0.attn.num_heads
        self.head_dim = self.d_model // self.n_heads
        self.context = module.pos.num_embeddings
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def new_cache(self, batch=1):
        return {"k": [None] * self.n_layers,
                "v": [None] * self.n_layers, "len": 0}

    def forward(self, idx, cache=None):
        B, T = idx.shape
        m = self.m
        past = 0 if cache is None else cache["len"]
        if past + T > self.context:
            raise ValueError(
                "context length exceeded: %d tokens past %d, the model has %d"
                % (past, T, self.context))
        x = m.tok(idx) + m.pos(torch.arange(past, past + T))[None, :, :]
        for li, blk in enumerate(m.blocks):
            h = blk.ln1(x)
            qkv = F.linear(h, blk.attn.in_proj_weight, blk.attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            shape = (B, T, self.n_heads, self.head_dim)
            q = q.view(shape).transpose(1, 2)
            k = k.view(shape).transpose(1, 2)
            v = v.view(shape).transpose(1, 2)
            if cache is not None:
                if cache["k"][li] is not None:
                    k = torch.cat([cache["k"][li], k], dim=2)
                    v = torch.cat([cache["v"][li], v], dim=2)
                cache["k"][li] = k
                cache["v"][li] = v
            scores = (q @ k.transpose(-2, -1)) * self.scale
            qpos = torch.arange(past, past + T)[:, None]
            kpos = torch.arange(k.shape[2])[None, :]
            scores = scores.masked_fill(kpos > qpos, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out = probs @ v
            out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
            x = x + blk.attn.out_proj(out)
            x = x + blk.mlp(blk.ln2(x))
        logits = m.head(m.ln_f(x))
        if cache is not None:
            cache["len"] = past + T
        return logits

    def truncate(self, cache, length):
        """Throw away the tail of the cache.

        Speculative decoding needs this: the target checks several
        proposed tokens in one pass, and if it disagrees with the
        draft at the third one, the fourth has to go back out of the
        cache.
        """
        for li in range(self.n_layers):
            if cache["k"][li] is not None:
                cache["k"][li] = cache["k"][li][:, :, :length, :].contiguous()
                cache["v"][li] = cache["v"][li][:, :, :length, :].contiguous()
        cache["len"] = length

    def cache_bytes(self, cache):
        """The bytes the cache is holding, measured from the tensors."""
        total = 0
        for li in range(N_LAYERS):
            for side in ("k", "v"):
                if cache[side][li] is not None:
                    total += cache[side][li].numel() * cache[side][li].element_size()
        return total


# ----------------------------------------------------------------------
#  Text: sentences, a BM25 index, and the chat dataset
# ----------------------------------------------------------------------

def sentences(text):
    """Split text into sentences, deterministically."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 30:
            continue
        for piece in re.split(r"(?<=[.!?])\s+", line):
            piece = piece.strip()
            if 40 <= len(piece) <= 220:
                out.append(piece)
    return out


WORD = re.compile(r"[a-z0-9]+")


def tokenise_words(text):
    return WORD.findall(text.lower())


class BM25:
    """Okapi BM25, the ranking function behind most lexical search.

    Score(D, Q) = sum over query terms q of
        IDF(q) * f(q,D) * (k1 + 1) / (f(q,D) + k1 * (1 - b + b * dl/avgdl))
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = list(docs)
        self.terms = [tokenise_words(d) for d in self.docs]
        self.lengths = [len(t) for t in self.terms]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0
        self.freqs = []
        for terms in self.terms:
            counts = {}
            for t in terms:
                counts[t] = counts.get(t, 0) + 1
            self.freqs.append(counts)
        df = {}
        for counts in self.freqs:
            for t in counts:
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {}
        for t, d in df.items():
            self.idf[t] = math.log(1 + (n - d + 0.5) / (d + 0.5))

    def score(self, query, index):
        counts = self.freqs[index]
        dl = self.lengths[index]
        total = 0.0
        for t in tokenise_words(query):
            f = counts.get(t, 0)
            if not f:
                continue
            idf = self.idf.get(t, 0.0)
            total += idf * f * (self.k1 + 1) / (
                f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0)))
        return total

    def search(self, query, k=5):
        scores = [self.score(query, i) for i in range(len(self.docs))]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [(self.docs[i], scores[i]) for i in order[:k]]


def chat_rows(limit=400, maxlen=56):
    """Instruction pairs cut out of the corpus.

    The corpus is the author's own prose about lunar resources. Each
    sentence is cut in half at a word boundary: the first half is the
    prompt, the second half is the response. The model is therefore
    fine-tuned to continue a half-written sentence in the register of
    the corpus, which is the most a model this size can be asked for.

    Pairs longer than the context are dropped. A pair that does not
    fit would be truncated, and a truncated pair has no response left
    in it, so the mask would cover nothing and the loss would be
    divided by nothing.
    """
    rows = []
    for s in sentences(PLAIN.read_text(encoding="utf-8", errors="replace")):
        words = s.split()
        if len(words) < 10:
            continue
        prompt = "user: " + " ".join(words[:4]) + "\nmodel:"
        room = maxlen - len(prompt.encode())
        answer = []
        size = 0
        for w in words[4:]:
            if size + len(w) + 1 > room - 1:
                break
            answer.append(w)
            size += len(w) + 1
        if len(answer) < 3:
            continue
        rows.append((prompt, " " + " ".join(answer)))
        if len(rows) >= limit:
            break
    return rows


def clone_model(base):
    """A fresh model with the same shape as the one given."""
    if isinstance(base, TinyModel):
        return TinyModel(base.d_model, base.n_heads, base.n_layers,
                         base.context, base.vocab)
    return Model()


def train_chat(base, rows, steps=400, lr=3e-3, seed=3):
    """Supervised fine-tuning with the loss masked to the response.

    The normalisation is the one from Chapter 10: divide by the number
    of response tokens, not the number of sequence tokens.
    """
    torch.manual_seed(seed)
    model = clone_model(base)
    model.load_state_dict(base.state_dict())
    model.train()
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        idx = torch.randint(0, len(rows), (BATCH,), generator=gen)
        batch = [rows[int(i)] for i in idx]
        ids, mask = collate(batch)
        loss = sft_loss(model, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def encode_pair(prompt, response, maxlen=CONTEXT):
    p = list(prompt.encode())
    r = list(response.encode())
    ids = (p + r)[:maxlen]
    mask = ([0] * len(p) + [1] * len(r))[:maxlen]
    while len(ids) < maxlen:
        ids.append(0)
        mask.append(0)
    return ids, mask


def collate(rows):
    enc = [encode_pair(p, r) for p, r in rows]
    return (torch.tensor([e[0] for e in enc], dtype=torch.long),
            torch.tensor([e[1] for e in enc], dtype=torch.long))


def sft_loss(model, ids, mask):
    logits, _ = model(ids)
    pred = logits[:, :-1, :]
    target = ids[:, 1:]
    m = mask[:, 1:].float()
    token_loss = F.cross_entropy(
        pred.reshape(-1, VOCAB), target.reshape(-1), reduction="none")
    token_loss = token_loss.view(target.shape)
    per_row = (token_loss * m).sum(dim=1)
    return (per_row / m.sum(dim=1).clamp(min=1.0)).mean()
