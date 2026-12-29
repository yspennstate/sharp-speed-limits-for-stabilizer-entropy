"""Does the order-two speed limit hold for the magic of a region?  (pure Python, hill climbing)

A region A, one term h R_A (x) S_B reaching outside.  Then rho_A' = -i h [R, rho_plus - rho_minus] with rho_plus,
rho_minus >= 0 adding up to rho_A, and every such pair occurs.  M2 = -ln(sum <P>^4 / sum <P>^2) over strings on A.
Question: is |dM2/dt| <= (2/sqrt3)|h|, as for a term inside A?
"""
import math
import random

BOUND = 2 / math.sqrt(3)


def strings(n):
    return [(x, z) for x in range(2 ** n) for z in range(2 ** n)]


def entries(x, z, d):
    """P = i^{x.z} X^x Z^z: nonzero entries (row, column, value)."""
    ph = (1, 1j, -1, -1j)[bin(x & z).count("1") % 4]
    return [(b ^ x, b, ph * (-1 if bin(z & b).count("1") % 2 else 1)) for b in range(d)]


def rate(A, B, R, P, d):
    plus = [[sum(A[i][k] * A[j][k].conjugate() for k in range(d)) for j in range(d)] for i in range(d)]
    minus = [[sum(B[i][k] * B[j][k].conjugate() for k in range(d)) for j in range(d)] for i in range(d)]
    tr = sum((plus[i][i] + minus[i][i]).real for i in range(d))
    four = two = dfour = dtwo = 0.0
    x0, z0 = R
    for s, ent in P:
        v = sum(val * (plus[c][r] + minus[c][r]) for r, c, val in ent).real / tr
        four += v ** 4
        two += v ** 2
        if (bin(x0 & s[1]).count("1") + bin(z0 & s[0]).count("1")) % 2:
            # d<P> = -i tr(P [R, delta]) = -i tr([P, R] delta) = -2i tr(P R delta) when they anticommute
            re = entries(x0, z0, d)
            Rm = {(r, c): val for r, c, val in re}
            prod = {}
            for r, c, val in ent:
                for (r2, c2), val2 in Rm.items():
                    if r2 == c:
                        prod[(r, c2)] = prod.get((r, c2), 0) + val * val2
            dv = (-2j * sum(val * (plus[c][r] - minus[c][r]) for (r, c), val in prod.items())).real / tr
            dfour += 4 * v ** 3 * dv
            dtwo += 2 * v * dv
    return abs(dtwo / two - dfour / four)


def rand(d, scale=1.0):
    return [[complex(random.gauss(0, scale), random.gauss(0, scale)) for _ in range(d)] for _ in range(d)]


def add(M, N, t):
    return [[a + t * b for a, b in zip(u, v)] for u, v in zip(M, N)]


def search(n, starts, steps, seed):
    random.seed(seed)
    d = 2 ** n
    P = [(s, entries(s[0], s[1], d)) for s in strings(n)]
    best = 0.0
    for k in range(starts):
        R = random.choice(strings(n)[1:])
        A, B = rand(d), rand(d)
        if k % 2:  # start near pure states
            for M in (A, B):
                for row in M:
                    for j in range(1, d):
                        row[j] *= 0.05
        val, step = rate(A, B, R, P, d), 0.5
        for _ in range(steps):
            A2, B2 = add(A, rand(d), step), add(B, rand(d), step)
            v2 = rate(A2, B2, R, P, d)
            if v2 > val:
                A, B, val = A2, B2, v2
                step = min(1.0, step * 1.5)
            else:
                step = max(1e-4, step * 0.98)
        best = max(best, val)
        print("n", n, "start", k, "value %.6f best %.6f bound %.6f" % (val, best, BOUND), flush=True)
    return best


def one_qubit_formula(grid=1500):
    """sup over the disk of 2 sqrt(tan^2 + (1-r^2) rad^2) for one qubit with <Z>=0."""
    top, where = 0.0, None
    for i in range(1, grid + 1):
        r = i / grid
        for j in range(0, grid // 4 + 1):
            phi = math.pi / 4 * j / (grid // 4)
            c = (3 + math.cos(4 * phi)) / 4
            tan = r ** 3 * math.sin(4 * phi) / (1 + r ** 4 * c)
            rad = 2 * r / (1 + r * r) - 4 * r ** 3 * c / (1 + r ** 4 * c)
            v = 2 * math.sqrt(tan * tan + (1 - r * r) * rad * rad)
            if v > top:
                top, where = v, (r, phi)
    return top, where


if __name__ == "__main__":
    print("one qubit, closed form: sup %.9f at r, phi = %s; bound %.9f" % (*one_qubit_formula(), BOUND), flush=True)
    search(1, 12, 2500, 1)
    search(2, 10, 3000, 2)
