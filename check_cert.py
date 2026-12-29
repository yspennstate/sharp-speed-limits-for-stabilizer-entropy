"""Test the proof of the one-variable inequality behind the rate bound for even orders (pure Python).

g(x) = cos^{2a} x + sin^{2a} x, x* the maximiser of g'/(1+g), lam its maximum.  The claim is
g'(x) <= lam (g(x) + g(x - x*)) for every x.  Proof under test: with s = cot x the difference is sin^{2a} x * Q(s),
Q(s) = lam (1 + s^{2a} + (sin x* + s cos x*)^{2a} + |cos x* - s sin x*|^{2a}) - 2a (s - s^{2a-1}),
which is convex on s >= 0 and has a double zero at s = cot x*.
"""
import math


def g(x, a):
    return abs(math.cos(x)) ** (2 * a) + abs(math.sin(x)) ** (2 * a)


def dg(x, a):
    c, s = math.cos(x), math.sin(x)
    return 2 * a * (abs(s) ** (2 * a - 2) - abs(c) ** (2 * a - 2)) * s * c


def best(a):
    lo, hi = math.pi / 4, math.pi / 2
    f = lambda x: dg(x, a) / (1 + g(x, a))
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (m1, hi) if f(m1) < f(m2) else (lo, m2)
    return lo, f(lo)


def q(s, a, xs, lam):
    c, sn = math.cos(xs), math.sin(xs)
    return lam * (1 + s ** (2 * a) + (sn + s * c) ** (2 * a) + abs(c - s * sn) ** (2 * a)) - 2 * a * (s - s ** (2 * a - 1))


for a in (1.2, 1.5, 2, 3, 4, 6, 8, 10, 16, 30):
    xs, lam = best(a)
    worst = max(dg(x, a) - lam * (g(x, a) + g(x - xs, a)) for x in (math.pi * k / 40000 for k in range(20001)))
    identity = max(abs(lam * (g(x, a) + g(x - xs, a)) - dg(x, a) - math.sin(x) ** (2 * a) * q(math.cos(x) / math.sin(x), a, xs, lam))
                   for x in (0.3 + 0.01 * k for k in range(120)))
    ss = [k / 2000 for k in range(1, 4000)]
    vals = [q(s, a, xs, lam) for s in ss]
    second = min(vals[i - 1] - 2 * vals[i] + vals[i + 1] for i in range(1, len(vals) - 1))
    print("alpha", a, "x*", round(xs, 6), "rate", round(lam, 6), "max excess %.1e" % worst, "identity %.1e" % identity,
          "Q(cot x*) %.1e" % q(math.cos(xs) / math.sin(xs), a, xs, lam), "min Q %.1e" % min(vals),
          "min second difference %.1e" % second)
