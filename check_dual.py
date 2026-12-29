"""Single-shift certificate: (2/(a-1)) |g'(x)| <= K (g(x) + g(x - x0)), with x0 the maximiser of g'/(1+g)."""
import numpy as np

x = np.linspace(0, np.pi / 2, 2000001)
for a in (2, 3, 4, 6, 8, 10, 16, 30):
    c, s = np.cos(x), np.sin(x)
    g = c ** (2 * a) + s ** (2 * a)
    dg = 2 * a * (s ** (2 * a - 1) * c - c ** (2 * a - 1) * s)
    r = 2 * dg / ((a - 1) * (1 + g))
    i = int(np.argmax(r))
    K, x0 = r[i], x[i]
    g0 = np.cos(x - x0) ** (2 * a) + np.sin(x - x0) ** (2 * a)
    gap = 2 * np.abs(dg) / (a - 1) - K * (g + g0)
    gap_signed = 2 * dg / (a - 1) - K * (g + g0)
    print(f"alpha={a:3d} K={K:.9f} x0={x0:.6f} max signed excess={gap_signed.max():.2e} max excess of |g'|={gap.max():.2e}")
