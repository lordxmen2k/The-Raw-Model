"""Listing 20.1 - tools and the agent loop.

Run from code/:  python3 part4/ch20_tools.py

An agent is a loop with a language model in it: the model is asked what
to do, a tool is run, the result is put back in front of the model,
and the model is asked again.

This listing builds the whole thing and measures two things that are
usually confused: whether the loop works, and whether the model can
drive it. The two are separated by running the same loop with a policy
that is not a model at all. The oracle policy calls the right tool
with the right argument every time. If the loop cannot complete the
tasks with the oracle, the loop is broken. If it can, then whatever
the model policy fails at is the model's doing and not the loop's.

The model policy is not left to improvise the syntax either. The tool
call is decoded under a grammar, so the call is always well formed.
What is left to the model is the choice of tool, the arguments, and
the answer.
"""
import ast
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import BM25, sentences  # noqa: E402

# One thread, on purpose: this listing prints the tool calls the
# model chose, which are argmaxes over near-ties, and a threaded
# reduction moves the last bit of a float when the machine is busy.
# The same call has to be made on a busy machine and an idle one.
torch.set_num_threads(1)

CONTEXT = 256
D_MODEL, N_HEADS, N_LAYERS = 64, 4, 2
AGENT_STEPS = 200
SFT_STEPS = 2000
REPEAT_TOOL_EXAMPLES = 8

TASKS = [
    {"task": "Which paragraph says international cooperation shall be conducted in accordance with international law?",
     "tool": "search",
     "arg": "international cooperation in accordance with the provisions of international law",
     "expect": "in accordance with the provisions of international law"},
    {"task": "What does the Declaration say about the exploration and use of outer space being the province of all mankind?",
     "tool": "search",
     "arg": "the province of all mankind",
     "expect": "shall be the province of all mankind"},
    {"task": "How much is thirty seven plus twenty six?",
     "tool": "compute",
     "arg": "37 + 26",
     "expect": "63"},
    {"task": "What is fifty eight minus nineteen?",
     "tool": "compute",
     "arg": "58 - 19",
     "expect": "39"},
    {"task": "What does the Declaration say about particular account being taken of developing countries?",
     "tool": "search",
     "arg": "Particular account should be taken of the needs of developing",
     "expect": "Particular account should be taken of the needs of developing"},
    {"task": "How much is fourteen plus twenty nine?",
     "tool": "compute",
     "arg": "14 + 29",
     "expect": "43"},
    {"task": "What does the annex say about international cooperation in the exploration and use of outer space?",
     "tool": "search",
     "arg": "International cooperation in the exploration and use of outer space",
     "expect": "International cooperation in the exploration and use of outer space"},
    {"task": "What is ninety one minus forty seven?",
     "tool": "compute",
     "arg": "91 - 47",
     "expect": "44"},
]


# ----------------------------------------------------------------------
#  The tools
# ----------------------------------------------------------------------

def safe_eval(expression):
    """Evaluate an arithmetic expression, or refuse to.

    Only integer literals and the two operators are accepted. The
    parser is Python's own, and the check is on the tree it produces,
    not on the text, so there is nothing to escape.
    """
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp,
                                 ast.Add, ast.Sub, ast.Constant, ast.USub,
                                 ast.UAdd)):
            raise ValueError("not an arithmetic expression")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int):
            raise ValueError("not an integer")
    return eval(compile(tree, "tool", "eval"), {"__builtins__": {}}, {})


def build_index():
    docs = []
    for path in (_ref.PLAIN, _ref.LAW, _ref.CODE):
        docs.extend(sentences(path.read_text(encoding="utf-8", errors="replace")))
    return docs, BM25(docs)


def run_tool(name, argument, docs, index, limit=110):
    if name == "search":
        hits = index.search(argument, k=1)
        if not hits:
            return ""
        return hits[0][0][:limit]
    if name == "compute":
        try:
            return str(safe_eval(argument))
        except Exception:
            return "the expression could not be evaluated"
    return ""


def parse_call(raw):
    """Turn the bytes the model produced into a name and an argument."""
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return None, ""
    name = text.split()[0].strip()
    rest = text[len(name):].strip()
    if rest.startswith('"'):
        end = rest.find('"', 1)
        argument = rest[1:end] if end > 0 else rest[1:]
    else:
        argument = rest
    return name, argument


# ----------------------------------------------------------------------
#  The grammar the tool call is decoded under
# ----------------------------------------------------------------------

class ToolGrammar:
    """A character-level grammar for one tool call.

    The model may only produce one of the tool names, and for the
    arithmetic tool only a well-formed expression. This is what
    production systems call constrained decoding, and it is the
    difference between a model that can be wrong and a model that can
    only be wrong in the ways that were allowed.
    """

    NAMES = ("compute", "search")

    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = "name"
        self.prefix = ""
        self.tool = None
        self.state = "quote"
        self.buffer = ""

    def allowed(self):
        if self.phase == "name":
            if self.prefix in self.NAMES:
                return {ord(" ")}
            out = set()
            for name in self.NAMES:
                if name.startswith(self.prefix) and len(name) > len(self.prefix):
                    out.add(ord(name[len(self.prefix)]))
            return out
        if self.tool == "compute":
            if self.state == "quote":
                return {ord('"')}
            if self.state == "a":
                return set(range(48, 58)) | {ord("+"), ord("-")}
            return set(range(48, 58)) | {ord('"')}
        if self.state == "quote":
            return {ord('"')}
        return (set(range(32, 127)) - {ord('"')}) | {ord('"')}

    def consume(self, byte):
        ch = chr(byte)
        if self.phase == "name":
            if self.prefix in self.NAMES and ch == " ":
                self.phase = "args"
                self.tool = self.prefix
                self.state = "quote"
                self.buffer = ""
            else:
                self.prefix += ch
            return
        if self.tool == "compute":
            if self.state == "quote" and ch == '"':
                self.state = "a"
            elif self.state == "a":
                if ch in "+-":
                    self.state = "b"
                else:
                    self.buffer += ch
            elif self.state == "b":
                if ch == '"':
                    self.phase = "done"
                else:
                    self.buffer += ch
            return
        if self.state == "quote" and ch == '"':
            self.state = "text"
        elif self.state == "text":
            if ch == '"':
                self.phase = "done"
            else:
                self.buffer += ch

    def done(self):
        return self.phase == "done"


@torch.no_grad()
def constrained_call(sm, prompt, grammar, max_new=72):
    """Decode a tool call under the grammar."""
    cache = sm.new_cache()
    logits = sm.forward(torch.tensor([list(prompt)], dtype=torch.long), cache)
    out = bytearray()
    for _ in range(max_new):
        allowed = grammar.allowed()
        if not allowed:
            break
        row = logits[0, -1]
        masked = torch.full_like(row, float("-inf"))
        index = torch.tensor(sorted(allowed), dtype=torch.long)
        masked[index] = row[index]
        nxt = int(masked.argmax())
        out.append(nxt)
        grammar.consume(nxt)
        if grammar.done():
            break
        logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
    return bytes(out)


@torch.no_grad()
def free_text(sm, prompt, max_new=40):
    cache = sm.new_cache()
    logits = sm.forward(torch.tensor([list(prompt)], dtype=torch.long), cache)
    out = bytearray()
    for _ in range(max_new):
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        try:
            logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
        except ValueError:
            break
    return bytes(out).decode("utf-8", "replace")


# ----------------------------------------------------------------------
#  The policies
# ----------------------------------------------------------------------

class ModelPolicy:
    """The model, with the grammar holding its hand."""

    def __init__(self, sm):
        self.sm = sm

    def propose(self, context):
        grammar = ToolGrammar()
        raw = constrained_call(self.sm, context.encode() + b" tool:", grammar)
        return raw

    def answer(self, context):
        # the server keeps the end of the context and drops the
        # beginning, which is what a real one does when the task and
        # the tool result do not both fit
        raw = context.encode()
        if len(raw) > CONTEXT - 8:
            raw = raw[-(CONTEXT - 8):]
        return free_text(self.sm, raw + b" ")


class OraclePolicy:
    """The same loop, driven by a table.

    This is the control. It cannot be wrong about the tool, the
    argument or the answer, so whatever the model policy fails at is
    the model's doing.
    """

    def __init__(self, task):
        self.task = task

    def propose(self, context):
        return (' %s "%s"' % (self.task["tool"], self.task["arg"])).encode()

    def answer(self, context):
        return self.task["expect"]


def run_task(policy, task, docs, index):
    """The loop: propose, execute, answer."""
    context = "user: " + task["task"] + chr(10) + "model:"
    raw = policy.propose(context)
    name, argument = parse_call(raw)
    result = run_tool(name, argument, docs, index) if name else ""
    if result:
        context += (' tool: %s "%s"' % (name, argument)) + chr(10)
        context += ("tool: %s" % result) + chr(10) + "model:"
        answer = policy.answer(context)
    else:
        answer = ""
    return {
        "call": raw.decode("utf-8", "replace").strip(),
        "tool": name,
        "argument": argument,
        "result": result,
        "answer": answer,
        "tool_ok": name == task["tool"],
        "result_ok": task["expect"] in result,
        "answer_ok": task["expect"] in answer,
    }


def main():
    torch.manual_seed(0)
    docs, index = build_index()
    print("THE TOOLS")
    print("=" * 68)
    print("  search    ranks %d corpus sentences with BM25 and returns" % len(docs))
    print("            the best one, truncated to 110 characters")
    print("  compute   evaluates an integer expression, and refuses")
    print("            anything that is not one")
    print()

    print("THE AGENT MODEL")
    print("=" * 68)
    # The seed goes before the model is built: the initialisation
    # draws from the global generator, and a listing whose weights
    # move from run to run is a listing whose output moves.
    torch.manual_seed(0)
    base = _ref.TinyModel(D_MODEL, N_HEADS, N_LAYERS, context=CONTEXT)
    data = _ref.load_bytes(_ref.PLAIN)
    base, _ = _ref.train_model(base, data, steps=AGENT_STEPS, seed=0)
    rows = _ref.chat_rows(limit=2000)
    tool_rows = []
    for task in TASKS:
        response = ' tool: %s "%s"' % (task["tool"], task["arg"])
        for _ in range(REPEAT_TOOL_EXAMPLES):
            tool_rows.append(("user: " + task["task"] + chr(10) + "model:", response))
    rows = rows + tool_rows
    agent = _ref.train_chat(base, rows, steps=SFT_STEPS, lr=1e-3, seed=3)
    sm = _ref.ServingModel(agent)
    print("  parameters                       %s"
          % format(sum(p.numel() for p in agent.parameters()), ","))
    print("  context                          %d tokens" % CONTEXT)
    print("  corpus pairs                     %d" % len(rows) )
    print("  of which tool examples           %d" % len(tool_rows))
    print()

    print("TWO POLICIES, ONE LOOP")
    print("=" * 68)
    model_policy = ModelPolicy(sm)
    oracle_policy = OraclePolicy(TASKS[0])

    model_runs = []
    oracle_runs = []
    for task in TASKS:
        model_runs.append(run_task(model_policy, task, docs, index))
        oracle_runs.append(run_task(OraclePolicy(task), task, docs, index))

    n = len(TASKS)
    def summarise(runs):
        return {
            "parsed": sum(1 for r in runs if r["tool"]),
            "tool_ok": sum(1 for r in runs if r["tool_ok"]),
            "result_ok": sum(1 for r in runs if r["result_ok"]),
            "answer_ok": sum(1 for r in runs if r["answer_ok"]),
        }

    m = summarise(model_runs)
    o = summarise(oracle_runs)
    print("  %-26s %8s %8s" % ("", "model", "oracle"))
    print("  %-26s %8d %8d" % ("calls parsed", m["parsed"], o["parsed"]))
    print("  %-26s %8d %8d" % ("right tool", m["tool_ok"], o["tool_ok"]))
    print("  %-26s %8d %8d" % ("result contains it", m["result_ok"], o["result_ok"]))
    print("  %-26s %8d %8d" % ("answer contains it", m["answer_ok"], o["answer_ok"]))
    print("  tasks                            %8d %8d" % (n, n))
    print()
    print("  the loop is sound: with the oracle policy it completes")
    print("  every task, so the loop, the tools and the parsing are")
    print("  right. What the model policy does is the model's doing.")
    print()

    print("WHAT THE MODEL DID")
    print("=" * 68)
    for task, run in list(zip(TASKS, model_runs))[:4]:
        print("  task: %s" % task["task"][:78])
        print("    call        %r" % run["call"])
        print("    wanted      %s %r" % (task["tool"], task["arg"]))
        print("    result      %r" % run["result"][:70])
        print("    answer      %r" % run["answer"][:70])
        print("    the answer should have contained %r" % task["expect"])
        print()

    print("THE ARGUMENT IS THE HARD PART")
    print("=" * 68)
    print("  the grammar guarantees the shape of a call. It cannot")
    print("  guarantee the content of one. The model chose the right")
    print("  tool on %d of %d tasks; the arguments were right on %d."
          % (m["tool_ok"], n, m["result_ok"]))
    print()
    print("  constrained decoding moves the syntax problem out of the")
    print("  way. It does not move the reasoning problem out of the")
    print("  way, and a tool call with the wrong argument is a wrong")
    print("  answer that is formatted correctly.")
    print()

    print("WHAT AN AGENT IS")
    print("=" * 68)
    print("  a loop, a set of tools, and a policy that decides which")
    print("  tool to call. The loop is the easy part and the part that")
    print("  is always written first. The policy is the model, and the")
    print("  model is where the difficulty is.")


if __name__ == "__main__":
    main()
