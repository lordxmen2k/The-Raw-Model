#!/usr/bin/env python3
"""Fix the two defects the first run of ch03 exposed."""
import pathlib

p = pathlib.Path("/workspace/ai-handbook/code/part0/ch03_autodiff.py")
t = p.read_text(encoding="utf-8")

# 1. 1 / v was unsupported: int.__truediv__ does not defer to Value.
old = '''    def __truediv__(self, other):
        return self * (other ** -1)
'''
new = '''    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        """1 / x, where the 1 arrives first. Without this, "1 / v" raises."""
        return (other ** -1) * self
'''
assert old in t
t = t.replace(old, new)

# 2. tanh(16.0) is 1.0 to float precision, so its derivative is 0 and the
#    worked example printed zeros that read like a bug rather than a fact.
old2 = '''    a = Value(3.0)
    b = Value(4.0)
    c = a * b'''
new2 = '''    a = Value(0.7)
    b = Value(1.3)
    c = a * b'''
assert old2 in t
t = t.replace(old2, new2)

old3 = '''    print("  check: d/da of tanh(a*b+a) = (1-t^2)*(b+1) = %.6f"
          % ((1 - e.data ** 2) * (b.data + 1)))'''
new3 = '''    print("  check: d/da of tanh(a*b+a) = (1-t^2)*(b+1) = %.6f"
          % ((1 - e.data ** 2) * (b.data + 1)))
    print()
    print("  note the saturation: tanh'(x) is (1 - tanh(x)^2), and tanh(16)")
    print("  is 1.0 to float precision, so the gradient is 0. A saturating")
    print("  activation in a deep network kills the signal. This is the")
    print("  reason the first published transformer used ReLU and why")
    print("  LayerNorm was needed before pre-norm blocks worked at all.")'''
assert old3 in t
t = t.replace(old3, new3)

old4 = '''    print("  the same model, in one line of numpy, gives the same answer")
    print("  after the same number of steps. The engine is not slow; it is")
    print("  just explicit about every step.")'''
new4 = '''    print("  A framework does exactly this. The difference is that a")
    print("  framework multiplies matrices, calls BLAS, and runs on a GPU.")'''
assert old4 in t
t = t.replace(old4, new4)

p.write_text(t, encoding="utf-8")
print("ch03 patched")

# ch04: encoding was O(merges * n) with a list.index lookup per merge.
q = pathlib.Path("/workspace/ai-handbook/code/part0/ch04_tokenizer.py")
s = q.read_text(encoding="utf-8")
old5 = '''    def _encode_symbols(self, ids):
        out = list(ids)
        for a, b in self.merges:
            merged = []
            i = 0
            while i < len(out):
                if i < len(out) - 1 and out[i] == a and out[i + 1] == b:
                    merged.append(256 + self.merges.index((a, b)))
                    i += 2
                else:
                    merged.append(out[i])
                    i += 1
            out = merged
        return out'''
new5 = '''    def _encode_symbols(self, ids):
        out = list(ids)
        for a, b, new_id in self._merge_table():
            merged = []
            i = 0
            while i < len(out):
                if i < len(out) - 1 and out[i] == a and out[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(out[i])
                    i += 1
            out = merged
        return out

    def _merge_table(self):
        """(left, right, new_id) for each merge, in order."""
        if getattr(self, "_table", None) is None:
            self._table = [(a, b, 256 + i)
                           for i, (a, b) in enumerate(self.merges)]
        return self._table'''
assert old5 in s
s = s.replace(old5, new5)
s = s.replace('''        self.merges = []          # list of (left_id, right_id) -> new_id
        self.inv = {i: bytes([i]) for i in range(256)}''',
'''        self.merges = []          # list of (left_id, right_id) -> new_id
        self.inv = {i: bytes([i]) for i in range(256)}
        self._table = None''')
q.write_text(s, encoding="utf-8")
print("ch04 patched")
