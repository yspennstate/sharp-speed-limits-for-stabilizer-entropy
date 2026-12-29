"""Is sum_P chi(R,P) <P>^(2a) >= <R>^2 sum_P <P>^(2a) for pure states?  Minimise the difference over states."""
import math
import numpy as np
from check_magic_lib import commute_table, expect, random_state, strings, rng

for alpha in (1.5, 2.0, 3.0, 4.0, 6.0):
    low = math.inf
    for n in (1, 2, 3):
        P = strings(n)
        T = commute_table(P)

        def value(v, r):
            v = v / np.linalg.norm(v)
            e = expect(P, v)
            m = np.abs(e) ** (2 * alpha)
            return float(np.dot(T[r], m) / m.sum() - e[r] ** 2)

        for r in sorted({1, 3 * 4 ** (n - 1)}):
            for start in range(20):
                v = random_state(2 ** n)
                best, step = value(v, r), 0.5
                while step > 2e-3:
                    moved = False
                    for _ in range(25):
                        u = v + step * random_state(2 ** n)
                        val = value(u, r)
                        if val < best:
                            v, best, moved = u / np.linalg.norm(u), val, True
                    if not moved:
                        step /= 2
                low = min(low, best)
    print("alpha =", alpha, "min of (signed escort fraction - <R>^2):", round(low, 6), flush=True)
