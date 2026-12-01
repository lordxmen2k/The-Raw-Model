#!/usr/bin/env python3
import pathlib
p = pathlib.Path("/workspace/ai-handbook/code/part0/ch03_autodiff.py")
t = p.read_text(encoding="utf-8")
old = '''    def __neg__(self):
        return self * -1.0
'''
new = '''    def __radd__(self, other):
        """0 + value, so that the builtin sum() works on a list of them."""
        return self + other

    def __neg__(self):
        return self * -1.0
'''
assert old in t
p.write_text(t.replace(old, new), encoding="utf-8")
print("patched")
