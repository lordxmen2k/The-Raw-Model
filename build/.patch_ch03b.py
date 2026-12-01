#!/usr/bin/env python3
import pathlib
p = pathlib.Path("/workspace/ai-handbook/code/part0/ch03_autodiff.py")
t = p.read_text(encoding="utf-8")
old = '''    def __rtruediv__(self, other):
        """1 / x, where the 1 arrives first. Without this, "1 / v" raises."""
        return (other ** -1) * self
'''
new = '''    def __rtruediv__(self, other):
        """other / self, where other arrives first. "1 / v" needs this."""
        return Value(other) * (self ** -1)
'''
assert old in t
p.write_text(t.replace(old, new), encoding="utf-8")
print("patched")
