#!/usr/bin/env python3
import pathlib
p = pathlib.Path("/workspace/ai-handbook/code/part0/ch03_autodiff.py")
t = p.read_text(encoding="utf-8")

old = '''    # Four points; learn the target y = sum of inputs.
    inputs = [[2.0, 3.0], [3.0, -1.0], [1.0, 1.0], [4.0, 0.5]]
    targets = [5.0, 2.0, 2.0, 4.5]'''
new = '''    # Four points; learn the target y = sum of inputs. The targets are
    # kept inside (-1, 1) because tanh cannot leave that range, and a toy
    # task the network cannot represent teaches the wrong lesson.
    inputs = [[0.4, 0.6], [0.6, -0.2], [0.2, 0.2], [0.8, 0.1]]
    targets = [1.0, 0.4, 0.4, 0.9]'''
assert old in t
t = t.replace(old, new)

old2 = '''    for step in range(41):
        l = loss()
        if step % 10 == 0:
            print("  %4d   %.6f" % (step, l.data))
        l.backward()
        for p in params:
            p.data -= 0.05 * p.grad
            p.grad = 0.0'''
new2 = '''    for step in range(301):
        l = loss()
        if step % 50 == 0:
            print("  %4d   %.6f" % (step, l.data))
        l.backward()
        for p in params:
            p.data -= 0.05 * p.grad
            p.grad = 0.0'''
assert old2 in t
t = t.replace(old2, new2)

old3 = '''    print("  It does not do matrix multiplication, so it does not use the")
    print("  BLAS libraries, so it does not use a GPU. That is the whole")
    print("  difference between this and a framework, and it is a")
    print("  difference of about four orders of magnitude in speed.")
    print("  Everything else -- the tape, the closure per operation, the")
    print("  reverse topological order -- is the same design.")'''
new3 = '''    print("  It does not do matrix multiplication, so it does not call")
    print("  BLAS, so it does not use a GPU. That is the whole difference")
    print("  between this and a framework, and it is a difference in speed")
    print("  large enough to matter and small enough to be measured.")
    print("  Everything else -- the tape, the closure per operation, the")
    print("  reverse topological order -- is the same design.")'''
assert old3 in t
t = t.replace(old3, new3)
p.write_text(t, encoding="utf-8")
print("ch03 patched")
