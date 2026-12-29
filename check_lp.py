"""Upper bound on the Renyi-alpha rate from the half-weight inequality at every phase, as a linear program.

g(x) = cos^(2a) x + sin^(2a) x.  For a probability-like weight mu of the pair angles the bound is
  (2/(a-1)) |int g'(x) dmu| / (max_phi int g(x+phi) dmu + int g dmu).
One point mass gives the one-qubit value max 2|g'|/((a-1)(1+g)).
"""
import numpy as np
from scipy.optimize import linprog

for a in (2, 3, 4, 6, 8):
    n = 720
    x = np.arange(n) * (np.pi / 2) / n
    g = np.cos(x) ** (2 * a) + np.sin(x) ** (2 * a)
    dg = 2 * a * (np.sin(x) ** (2 * a - 1) * np.cos(x) - np.cos(x) ** (2 * a - 1) * np.sin(x))
    fine = np.linspace(0, np.pi / 2, 200001)
    gf = np.cos(fine) ** (2 * a) + np.sin(fine) ** (2 * a)
    dgf = 2 * a * (np.sin(fine) ** (2 * a - 1) * np.cos(fine) - np.cos(fine) ** (2 * a - 1) * np.sin(fine))
    one = np.max(2 * np.abs(dgf) / ((a - 1) * (1 + gf)))
    shifted = np.array([np.roll(g, -k) for k in range(n)])
    # variables mu_0..mu_{n-1}, M.  maximise (2/(a-1)) dg.mu  with g.mu + M = 1,  shifted.mu <= M
    c = np.append(-(2 / (a - 1)) * dg, 0.0)
    A_ub = np.hstack([shifted, -np.ones((n, 1))])
    A_eq = np.append(g, 1.0)[None, :]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0], bounds=[(0, None)] * (n + 1),
                  method="highs")
    support = np.flatnonzero(res.x[:n] > 1e-8)
    print("alpha =", a, "one qubit", round(float(one), 6), "linear program", round(float(-res.fun), 6),
          "support points", len(support), flush=True)
