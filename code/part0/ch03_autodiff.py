"""Listing 3.1 — an automatic differentiation engine, written by hand.

Run from code/:  python3 part0/ch03_autodiff.py

No PyTorch here. Every gradient in this listing is produced by a closure
that was written by the person who wrote the forward pass. The engine is
about a hundred lines, and it is the same design PyTorch, JAX and
micrograd all use: a tape of operations, and a backward pass that walks it
in reverse calling each operation's own derivative rule.

The point of building it is not that you will use this in production. The
point is that afterwards, when a gradient is wrong, you know which of the
three places it can be wrong: the forward pass, the derivative rule, or the
order of the backward pass.
"""
import math
import random


class Value:
    """A number that remembers how it was made."""

    __slots__ = ("data", "grad", "_backward", "_prev", "_op")

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return "Value(%.6f, grad=%.6f)" % (self.data, self.grad)

    # ---- helpers ---------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data

        out._backward = _backward
        return out

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), "**%s" % power)

        def _backward():
            self.grad += out.grad * power * (self.data ** (power - 1))

        out._backward = _backward
        return out

    def __radd__(self, other):
        """0 + value, so that the builtin sum() works on a list of them."""
        return self + other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        """other / self, where other arrives first. "1 / v" needs this."""
        return Value(other) * (self ** -1)

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.grad * out.data

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += out.grad * (1 - t * t)

        out._backward = _backward
        return out

    def sum(self):
        out = Value(self.data, (self,), "sum")

        def _backward():
            self.grad += out.grad

        out._backward = _backward
        return out

    # ---- the backward pass ------------------------------------------------
    def backward(self):
        """Walk the tape in reverse topological order."""
        topo, seen = [], set()

        def build(v):
            if v in seen:
                return
            seen.add(v)
            for c in v._prev:
                build(c)
            topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def gradient_check(fn, x, eps=1e-6):
    """Compare the analytic gradient with a finite difference."""
    x.grad = 0.0
    out = fn(x)
    out.backward()
    analytic = x.grad
    numeric = (fn(x + eps).data - fn(x - eps).data) / (2 * eps)
    return analytic, numeric


# ---------------------------------------------------------------------------
# A tiny multilayer perceptron on the same engine.
# ---------------------------------------------------------------------------
class Neuron:
    def __init__(self, nin, rng):
        self.w = [Value(rng.uniform(-1, 1), ()) for _ in range(nin)]
        self.b = Value(0.0, ())

    def __call__(self, x):
        total = self.b
        for wi, xi in zip(self.w, x):
            total = total + wi * xi
        return total.tanh()


class Layer:
    def __init__(self, nin, nout, rng):
        self.neurons = [Neuron(nin, rng) for _ in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]


class MLP:
    def __init__(self, nin, layers, rng):
        self.layers = [Layer(nin, layers[0], rng)]
        for a, b in zip(layers, layers[1:]):
            self.layers.append(Layer(a, b, rng))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        for layer in self.layers:
            for neuron in layer.neurons:
                yield from neuron.w
                yield neuron.b


def main():
    print("A TAPE OF OPERATIONS")
    print("=" * 68)
    a = Value(0.7)
    b = Value(1.3)
    c = a * b
    print("  c = a * b  ->  %s   op=%s" % (c, c._op))
    d = c + a
    e = d.tanh()
    print("  e = tanh(d)->  %s   op=%s" % (e, e._op))
    e.backward()
    print("  after backward: da=%.6f  db=%.6f" % (a.grad, b.grad))
    print("  check: d/da of tanh(a*b+a) = (1-t^2)*(b+1) = %.6f"
          % ((1 - e.data ** 2) * (b.data + 1)))
    print()
    print("  note the saturation: tanh'(x) is (1 - tanh(x)^2), and tanh(16)")
    print("  is 1.0 to float precision, so the gradient is 0. A saturating")
    print("  activation in a deep network kills the signal. This is the")
    print("  reason the first published transformer used ReLU and why")
    print("  LayerNorm was needed before pre-norm blocks worked at all.")

    print()
    print("THE GRADIENT CHECK IS THE POINT")
    print("=" * 68)
    x = Value(1.7)
    for name, fn in [
        ("x*x", lambda v: v * v),
        ("exp(x)", lambda v: v.exp()),
        ("log(x)", lambda v: v.log()),
        ("tanh(x)", lambda v: v.tanh()),
        ("x*x*x + 1/x", lambda v: v * v * v + 1 / v),
    ]:
        an, num = gradient_check(fn, x)
        rel = abs(an - num) / max(1e-9, abs(num))
        print("  %-12s analytic %+.8f   numeric %+.8f   rel err %.2e"
              % (name, an, num, rel))

    print()
    print("TRAINING A NEURON ON THE ENGINE")
    print("=" * 68)
    rng = random.Random(42)

    # Four points; learn the target y = sum of inputs. The targets are
    # kept inside (-1, 1) because tanh cannot leave that range, and a toy
    # task the network cannot represent teaches the wrong lesson.
    inputs = [[0.4, 0.6], [0.6, -0.2], [0.2, 0.2], [0.8, 0.1]]
    targets = [1.0, 0.4, 0.4, 0.9]

    model = MLP(2, [4, 1], rng)
    params = list(model.parameters())
    print("  parameters: %d" % len(params))

    def loss():
        preds = [model([Value(v) for v in x])[0] for x in inputs]
        errs = [(p - Value(t)) ** 2 for p, t in zip(preds, targets)]
        return sum(e.sum() for e in errs) / len(errs)

    print("  step   loss        (target mean squared error)")
    for step in range(301):
        l = loss()
        if step % 50 == 0:
            print("  %4d   %.6f" % (step, l.data))
        l.backward()
        for p in params:
            p.data -= 0.05 * p.grad
            p.grad = 0.0

    print()
    print("  A framework does exactly this. The difference is that a")
    print("  framework multiplies matrices, calls BLAS, and runs on a GPU.")

    print()
    print("WHAT THE ENGINE DOES NOT DO")
    print("=" * 68)
    print("  It does not do matrix multiplication, so it does not call")
    print("  BLAS, so it does not use a GPU. That is the whole difference")
    print("  between this and a framework, and it is a difference in speed")
    print("  large enough to matter and small enough to be measured.")
    print("  Everything else -- the tape, the closure per operation, the")
    print("  reverse topological order -- is the same design.")


if __name__ == "__main__":
    main()
