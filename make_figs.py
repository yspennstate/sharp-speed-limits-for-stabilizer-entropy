"""Write figs/*.tex (one complete figure with caption per file) and numbers.json with the quoted numbers.

Everything is exact state-vector arithmetic on at most 8 qubits.  Run: python make_figs.py
"""
import json
import math
import os

import numpy as np

from magic import (C2, LAMBDA, all_to_all, apply_h, apply_string, bit, entanglement, evolution, ising, magic, matrix,
                   one_norm, popcount, product_state, random_local, random_state, squares, variance_sum, xxz, y_star)

os.makedirs("figs", exist_ok=True)
rng = np.random.default_rng(7)
numbers = {}


def coords(x, y):
    return " ".join(f"({a:.5g},{b:.5g})" for a, b in zip(x, y))


def fig(name, body, caption):
    with open(f"figs/{name}.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("\\begin{figure}[htbp]\\centering\n" + body + "\n\\caption{" + caption + "}\\label{fig:" + name
                + "}\\end{figure}\n")


def axis(opts, plots, legend=None, env="axis"):
    base = "width=0.82\\linewidth,height=0.45\\linewidth,"
    text = "\\begin{tikzpicture}\n\\begin{" + env + "}[" + base + opts + "]\n"
    for style, x, y in plots:
        text += "\\addplot[" + style + "] coordinates {" + coords(x, y) + "};\n"
    if legend:
        text += "\\legend{" + legend + "}\n"
    return text + "\\end{" + env + "}\n\\end{tikzpicture}"


BLUE, RED, BLACK = "thick,blue", "thick,red", "thick,black"
DASH = "thick,dashed,black"


def gfun(x, a):
    return np.cos(x) ** (2 * a) + np.sin(x) ** (2 * a)


def dg(x, a):
    c, s = np.cos(x), np.sin(x)
    return 2 * a * (s ** (2 * a - 1) * c - c ** (2 * a - 1) * s)


def constant(a):
    x = np.linspace(0, np.pi / 2, 400001)
    r = 2 * np.abs(dg(x, a)) / ((a - 1) * (1 + gfun(x, a)))
    i = int(np.argmax(r))
    return float(r[i]), float(x[i])


# 1 schematic
fig("pairs", r"""\begin{tikzpicture}[s/.style={draw,rounded corners,minimum width=20mm,minimum height=7mm,font=\small}]
\node[s] (a) at (0,1.6) {$\langle Q\rangle$};
\node[s] (b) at (4,1.6) {$\langle iRQ\rangle$};
\draw[<->,thick] (a) -- node[above]{\small rotate at rate $2h$} (b);
\node[s] (c) at (0,0) {$\langle I\rangle=1$};
\node[s] (d) at (4,0) {$\langle R\rangle$};
\node[font=\small] at (8,1.6) {strings which anticommute with $R$};
\node[font=\small] at (8,0) {strings which commute with $R$: frozen};
\end{tikzpicture}""",
    "What one term $hR$ of the Hamiltonian does to the expectation values of Pauli strings. A string $Q$ which "
    "anticommutes with $R$ rotates into $iRQ$. A string which commutes with $R$ does not move.")

# 2 laplace
y = np.linspace(0, 6, 241)
fig("laplace", axis("xlabel={$y$},ylabel={$y/\\cosh y$},ymin=0", [(BLUE, y, y / np.cosh(y))]),
    f"The function behind the constant of the Shannon speed limit. Its maximum $\\lambda={LAMBDA:.6f}$ sits at "
    f"$y={y_star():.6f}$.")

# 3 one qubit
t = np.linspace(0, 1.6, 321)
c2, s2 = np.cos(2 * t) ** 2, np.sin(2 * t) ** 2


def H2(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


fig("onequbit", axis("xlabel={$ht$},ylabel={magic},ymin=0,legend pos=north west",
                     [(BLUE, t, H2(c2) / 2), (RED, t, -np.log((1 + c2 ** 2 + s2 ** 2) / 2))], "$M_1$,$M_2$"),
    "Magic of one qubit which starts in an eigenstate of $X$ and evolves under $H=hZ$. It rises, falls and returns: "
    "no rate can be kept for ever by one qubit.")

# 4 rates against the pair angle
x = np.linspace(0, np.pi / 2, 400)
plots = []
for a, st in ((2, BLUE), (4, RED), (8, BLACK)):
    plots.append((st, x, -2 * dg(x, a) / ((a - 1) * (1 + gfun(x, a)))))
fig("angles", axis("xlabel={angle $x$ of the moving pair},ylabel={$\\dot M_\\alpha/h$},legend pos=north west",
                   plots, "$\\alpha=2$,$\\alpha=4$,$\\alpha=8$"),
    "The rate of one qubit on the equator as a function of its angle. The largest value of each curve is the "
    "constant $c_\\alpha$.")

# 5 constants against the order
al = np.linspace(1.05, 16, 240)
ev = list(range(2, 17))
fig("constants", axis("xlabel={$\\alpha$},ylabel={constant},ymin=0,legend pos=north east",
                      [(BLUE, al, [constant(a)[0] for a in al]),
                       ("only marks,mark=*,red", ev, [constant(a)[0] for a in ev]),
                       ("only marks,mark=square*,black", [1], [2 * LAMBDA])],
                      "one qubit,integer $\\alpha$,$2\\lambda$ (Shannon)"),
    "The one qubit constants $c_\\alpha$. At $\\alpha=1$ the value $2\\lambda$ is the exact sharp constant.")
numbers["constants"] = {str(a): constant(a)[0] for a in ev}

# 6 certificate
plots = []
for a, st in ((2, BLUE), (4, RED), (8, BLACK)):
    K, x0 = constant(a)
    xs = np.linspace(0, np.pi / 2, 1001)
    xmax = xs[np.argmax(2 * dg(xs, a) / ((a - 1) * (1 + gfun(xs, a))))]
    plots.append((st, xs, K * (gfun(xs, a) + gfun(xs - xmax, a)) - 2 * dg(xs, a) / (a - 1)))
fig("certificate", axis("xlabel={$x$},ylabel={right side minus left side},ymin=0,legend style={at={(0.5,1.03)},anchor=south,legend columns=-1}",
                        plots, "$\\alpha=2$,$\\alpha=4$,$\\alpha=8$"),
    "The inequality of \\cref{eq:cert}. The difference of the two sides is nowhere negative and touches zero at the "
    "optimal angle.")

# 7 frozen weight against the lower bound
R_bit = bit(3, 0)
pts = []
for k in range(400):
    psi = random_state(3, rng)
    if k % 2:
        psi = product_state([(rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)) for _ in range(3)])
    a0, a1 = psi[:4], psi[4:]
    F = W = 0.0
    z = 0j
    idx = np.arange(4)
    for xm in range(4):
        for zm in range(4):
            Pa = apply_string(xm, zm, a0)
            Pb = apply_string(xm, zm, a1)
            m0 = np.vdot(a0, Pa).real + np.vdot(a1, Pb).real
            mz = np.vdot(a0, Pa).real - np.vdot(a1, Pb).real
            C = np.vdot(a0, Pb)
            F += m0 ** 4 + mz ** 4
            W += (2 * abs(C)) ** 4
            z += (2 * C) ** 4
    pts.append(((3 * W + abs(z)) / 4 / (F + W), F / (F + W)))
pts = np.array(pts)
fig("frozen", axis("xlabel={$(3W+|z|)/4$},ylabel={frozen sum $F$},legend pos=south east",
                   [("only marks,mark=*,mark size=0.8pt,blue", pts[:, 0], pts[:, 1]), (DASH, [0, 0.55], [0, 0.55])],
                   "states,equality"),
    "\\Cref{lem:frozen} on 400 states of three qubits, random and product. Here $W$ is the sum of the fourth powers "
    "of the sizes of the moving pairs and $z$ the same sum with a phase $4\\theta$; both are divided by $F+W$. "
    "Every state lies on or above the line.")
numbers["frozen_min_gap"] = float(np.min(pts[:, 1] - pts[:, 0]))

# 8 and 9 histograms of rate over bound
r1, r2 = [], []
for k in range(1500):
    n = 3
    terms = random_local(n, int(rng.integers(1, 6)), rng)
    psi = random_state(n, rng) if k % 2 else list(evolution(random_local(n, 4, rng), product_state([(0, 0)] * n),
                                                           [rng.uniform(0, 1)]))[0]
    r1.append(abs(magic(psi, 1, terms)[1]) / (2 * LAMBDA * variance_sum(terms, psi)))
    r2.append(abs(magic(psi, 2, terms)[1]) / (C2 * one_norm(terms)))
for name, data, label, cap in (("hist2", r2, "$|\\dot M_2|\\big/(\\tfrac{2}{\\sqrt3}\\|h\\|_1)$", "Rényi order two"),
                               ("hist1", r1, "$|\\dot M_1|\\big/(2\\lambda\\sum|h_a|\\,\\mathrm{Var}P_a)$", "Shannon")):
    counts, edges = np.histogram(data, bins=30, range=(0, 1))
    fig(name, axis("ybar interval,xtick={0,0.2,0.4,0.6,0.8,1},x tick label as interval=false,xlabel={" + label + "},ylabel={cases},ymin=0,xmin=0,xmax=1",
                   [("fill=blue!40,draw=blue", edges, list(counts) + [0])]),
        f"Rate divided by its bound in 1500 random cases on three qubits ({cap}). The largest ratio found is "
        f"{max(data):.3f}.")
    numbers["max_" + name] = float(max(data))

# 10 maximum over states found by optimisation
best = []
for line in open("check_sharp.out", encoding="utf-8"):
    if line.startswith("alpha=2"):
        best.append((int(line.split("n =")[1].split()[0]), float(line.split()[-1])))
fig("optimum", axis("xlabel={qubits},ylabel={largest $\\dot M_2/h$ found},ymin=1,ymax=1.5,xtick={1,2,3,4},"
                    "legend pos=north east",
                    [("only marks,mark=*,mark size=3pt,blue", [b[0] for b in best], [b[1] for b in best]),
                     (DASH, [1, 4], [C2, C2]), ("thick,dotted,red", [1, 4], [math.sqrt(2)] * 2)],
                    "numerical maximum,$2/\\sqrt3$,$\\sqrt2$"),
    "Maximising the rate over all states, for a single Pauli string with coefficient $h$. Adding qubits does not "
    "help. The dotted line is the weaker bound which follows without \\cref{lem:frozen}.")

# 11 independent qubits
plots = []
tt = np.linspace(0, 0.8, 81)
for n, st in ((1, BLUE), (4, RED), (8, BLACK)):
    terms = [(1.0, 0, bit(n, q)) for q in range(n)]
    psi0 = product_state([(math.pi / 2, 2 * 0.0)] * n)
    plots.append((st, tt, [magic(p, 2) / n for p in evolution(terms, psi0, tt)]))
plots.append((DASH, [0, 0.8], [0, 0.8 * C2]))
fig("product", axis("xlabel={$ht$},ylabel={$M_2/n$},ymin=0,ymax=0.5,legend pos=north east",
                    plots, "$n=1$,$n=4$,$n=8$,slope $2/\\sqrt3$"),
    "Independent qubits under $H=h\\sum Z$. The three curves coincide. Their steepest slope is the bound.")

# quenches
n = 8
tq = np.linspace(0, 4, 121)
psi0 = product_state([(0, 0)] * n)


def quench(terms, psi0, times):
    M2, R2, M1, V = [], [], [], []
    for p in evolution(terms, psi0, times):
        a, b = magic(p, 2, terms)
        M2.append(a)
        R2.append(b)
        M1.append(magic(p, 1))
        V.append(variance_sum(terms, p))
    return map(np.array, (M2, R2, M1, V))


terms = ising(n)
M2, R2, M1, V = quench(terms, psi0, tq)
L = one_norm(terms)
integral = np.concatenate([[0], np.cumsum((V[1:] + V[:-1]) / 2 * np.diff(tq))])
haar2 = math.log(2 ** n + 3) - math.log(4)
fig("ising", axis("xlabel={$t$},ylabel={$M_2$},ymin=0,ymax=6,legend style={at={(0.5,1.03)},anchor=south,legend columns=-1}",
                  [(BLUE, tq, M2), (DASH, [0, 6 / (C2 * L)], [0, 6]), ("thick,dotted,red", [0, 4], [haar2] * 2)],
                  "Ising chain,bound $\\tfrac{2}{\\sqrt3}\\|h\\|_1t$,value of a random state"),
    "A quench of the Ising chain with transverse and longitudinal fields, 8 qubits, started with all spins up.")
fig("isingrate", axis("xlabel={$t$},ylabel={$\\dot M_2/\\|h\\|_1$},legend pos=north east",
                      [(BLUE, tq, R2 / L), (DASH, [0, 4], [C2, C2])], "Ising chain,$2/\\sqrt3$"),
    "The rate in the same quench. It stays far below the bound, which is reached only when every term meets its "
    "pairs at the same angle.")
fig("isingshannon", axis("xlabel={$t$},ylabel={$M_1$},ymin=0,legend style={at={(0.5,1.03)},anchor=south,legend columns=-1}",
                         [(BLUE, tq, M1), (DASH, tq, 2 * LAMBDA * integral)],
                         "$M_1(t)$,$2\\lambda\\int_0^t\\sum|h_a|\\mathrm{Var}P_a$"),
    "The Shannon speed limit integrated along the same quench. It uses the variances, which can be measured.")
fig("variances", axis("xlabel={$t$},ylabel={$\\sum|h_a|\\mathrm{Var}P_a\\,/\\,\\|h\\|_1$},ymin=0,ymax=1",
                      [(BLUE, tq, V / L)]),
    "The fraction of the total strength which is able to create magic along the quench. Terms of which the state is "
    "an eigenstate contribute nothing.")

for name, terms, psi_i, label, cap in (
        ("xxz", xxz(n), product_state([(0.3 + math.pi * (q % 2), 0) for q in range(n)]), "XXZ chain",
         "The XXZ chain, with couplings $XX+YY+\\tfrac12ZZ$ between neighbours, started in a tilted alternating state."),
        ("alltoall", all_to_all(n), psi0, "all to all",
         "An Ising model with couplings $2/n$ between all pairs and a transverse field.")):
    M2x, R2x, _, _ = quench(terms, psi_i, tq)
    L = one_norm(terms)
    fig(name, axis("xlabel={$t$},ylabel={$M_2$},ymin=0,ymax=6,legend pos=south east",
                   [(BLUE, tq, M2x), (DASH, [0, 6 / (C2 * L)], [M2x[0], M2x[0] + 6])], label + ",bound"),
        cap + " Eight qubits.")

plots = []
for st in (BLUE, RED, BLACK):
    terms = random_local(n, 24, rng)
    _, R, _, _ = quench(terms, psi0, tq[::2])
    plots.append((st, tq[::2], R / one_norm(terms)))
plots.append((DASH, [0, 4], [C2, C2]))
fig("randomh", axis("xlabel={$t$},ylabel={$\\dot M_2/\\|h\\|_1$},legend pos=north east", plots,
                    "sample 1,sample 2,sample 3,$2/\\sqrt3$"),
    "Three Hamiltonians of 24 random two qubit Pauli terms with Gaussian coefficients, 8 qubits.")

# 19 initial rate against the tilt of the start
tilt = np.linspace(0, np.pi, 61)
terms = ising(6)
vals1 = [abs(magic(product_state([(a, 0.6)] * 6), 2, terms)[1]) / one_norm(terms) for a in tilt]
fig("tilt", axis("xlabel={tilt of the start from the $z$ axis},ylabel={$|\\dot M_2|/\\|h\\|_1$},ymin=0",
                 [(BLUE, tilt, vals1)]),
    "The rate at the start of a quench of the Ising chain (6 qubits) as a function of the product state chosen as "
    "start, with azimuth $0.6$.")

# 20 time to reach half the random value
ns, times, bounds = [], [], []
for m in range(3, 9):
    terms = ising(m)
    target = (math.log(2 ** m + 3) - math.log(4)) / 2
    fine = np.linspace(0, 4, 801)
    for tt_, p in zip(fine, evolution(terms, product_state([(0, 0)] * m), fine)):
        if magic(p, 2) >= target:
            ns.append(m)
            times.append(tt_)
            bounds.append(target / (C2 * one_norm(terms)))
            break
fig("timeto", axis("xlabel={qubits},ylabel={time},ymin=0,legend pos=north west",
                   [("thick,mark=*,blue", ns, times), ("thick,mark=*,dashed,black", ns, bounds)],
                   "Ising chain,lower bound"),
    "The time at which the Ising quench first reaches half the magic of a random state, and the lower bound which "
    "\\cref{thm:two} gives for it. Both depend weakly on the size.")
numbers["time_ratio"] = [float(a / b) for a, b in zip(times, bounds)]


# 21 and 22 operators
def operator_entropy(O, P, terms, n, times, alpha=2):
    w, V = np.linalg.eigh(matrix(terms, n))
    d = 2 ** n
    O0 = V.conj().T @ O @ V
    out = []
    idx = np.arange(d)
    flip = idx[None, :] ^ idx[:, None]
    from magic import hadamard
    for t in times:
        ph = np.exp(1j * w * t)
        Ot = V @ (ph[:, None] * O0 * ph.conj()[None, :]) @ V.conj().T
        c = hadamard(Ot[idx[None, :], flip]) / d
        p = np.abs(c) ** 2
        p = p / p.sum()
        out.append(math.log(np.sum(p ** alpha)) / (1 - alpha))
    return np.array(out)


def max_row(terms, n):
    d = 2 ** n
    idx = np.arange(d)
    total = np.zeros((d, d))
    for h, x, z in terms:
        total += abs(h) * ((popcount(x & idx)[None, :] * 0 + popcount(idx[:, None] & z) + popcount(idx[None, :] & x)) & 1)
    return float(total.max())


m = 6
terms = ising(m)
X3 = matrix([(1.0, bit(m, 2), 0)], m)
tt = np.linspace(0, 4, 121)
S = operator_entropy(X3, None, terms, m, tt)
JH = max_row(terms, m)
rate_b = 4 / math.sqrt(2) * JH
fig("operator", axis("xlabel={$t$},ylabel={$S_2$ of $X_3(t)$},ymin=0,ymax=8,legend pos=south east",
                     [(BLUE, tt, S), (DASH, [0, 8 / rate_b], [0, 8])], "Ising chain,bound"),
    "Operator stabilizer entropy of a single spin operator in the Ising chain of 6 qubits.")
numbers["ising_J"] = JH
m = 4
terms = [(1.0, 0, bit(m, q)) for q in range(m)]
XX = matrix([(1.0, (1 << m) - 1, 0)], m)
tt = np.linspace(0, 0.8, 161)
fig("opproduct", axis("xlabel={$ht$},ylabel={$S_2$},ymin=0,legend pos=south east",
                      [(BLUE, tt, operator_entropy(XX, None, terms, m, tt)),
                       (DASH, [0, 0.8], [0, 0.8 * 4 / math.sqrt(2) * m])], "$X^{\\otimes4}(t)$,bound"),
    "For operators the bound is attained with any number of qubits: the product $X^{\\otimes4}$ under "
    "$H=h\\sum Z$.")

# 23 one rotation
th = np.linspace(0, np.pi / 4, 80)
gain1 = -np.log((1 + np.cos(2 * th) ** 4 + np.sin(2 * th) ** 4) / 2)
K, x0 = constant(2)
rot = []
for a in th:
    xs = np.linspace(0, np.pi / 2, 721)
    f = lambda u: -np.log((1 + np.cos(u) ** 4 + np.sin(u) ** 4) / 2)
    rot.append(np.max(f(xs + 2 * a) - f(xs)))
fig("rotation", axis("xlabel={rotation angle $\\int h\\,dt$},ylabel={gain of $M_2$},ymin=0,ymax=0.9,"
                     "legend pos=north west",
                     [(BLUE, th, gain1), (RED, th, rot), (DASH, th, C2 * th)],
                     "from a stabilizer state,best one qubit start,bound"),
    "One Pauli rotation. Starting from a stabilizer state the gain is well below the bound. A start which already "
    "has magic does better.")

# 24 gain per unit angle
th = np.linspace(0.02, 1.55, 200)
sus2 = 2 * -np.log((1 + np.cos(th) ** 4 + np.sin(th) ** 4) / 2) / th
sus1 = H2(np.cos(th) ** 2) / th
numbers["single_use_2"] = float(np.max(sus2))
numbers["single_use_1"] = float(np.max(sus1))
numbers["single_use_2_angle"] = float(th[np.argmax(sus2)])
fig("singleuse", axis("xlabel={angle $x=2\\int h\\,dt$ spent on a fresh qubit},ylabel={magic per unit strength},ymin=0,"
                      "ymax=1.6,legend pos=north east",
                      [(BLUE, th, sus1), (RED, th, sus2), ("thick,dashed,blue", [0, 1.55], [2 * LAMBDA] * 2),
                       ("thick,dashed,red", [0, 1.55], [C2] * 2)],
                      "$M_1$,$M_2$,$2\\lambda$,$2/\\sqrt3$"),
    "What one gets by rotating each fresh qubit once and leaving it. The best angle gives "
    f"{numbers['single_use_1']:.3f} for $M_1$ and {numbers['single_use_2']:.3f} for $M_2$ per unit of "
    "$\\int|h|$, below the sharp instantaneous rates.")

# 25 rate against entanglement
ent, rate = [], []
m = 6
for k in range(700):
    psi = product_state([(rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)) for _ in range(m)])
    depth = k % 14
    for _ in range(depth):
        for p in evolution(random_local(m, 3, rng), psi, [0.6]):
            psi = p
    ent.append(entanglement(psi))
    rate.append(max(abs(magic(psi, 2, [(1.0, 0, bit(m, q))])[1]) for q in range(m)))
fig("entangle", axis("xlabel={half chain entanglement entropy},ylabel={best single spin $|\\dot M_2|/h$},ymin=0,"
                     "ymax=1.3",
                     [("only marks,mark=*,mark size=0.8pt,blue", ent, rate), (DASH, [0, 2], [C2, C2])]),
    "700 states of 6 qubits with growing entanglement. For each, the fastest of the rotations $hZ_q$. "
    "Entanglement does not help, and typical entangled states create magic very slowly.")


# 26 random Clifford gates and rotations
def clifford_layer(psi, m):
    d = len(psi)
    idx = np.arange(d)
    Had = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    S = np.diag([1, 1j])
    for q in range(m):
        g = [np.eye(2), Had, S, Had @ S, S @ Had, Had @ S @ Had][rng.integers(6)]
        v = psi.reshape(2 ** q, 2, -1)
        psi = np.einsum("ab,xby->xay", g, v).reshape(d)
    order = rng.permutation(m)
    for a, b in zip(order[::2], order[1::2]):
        mask_a, mask_b = bit(m, a), bit(m, b)
        new = psi.copy()
        sel = (idx & mask_a) != 0
        new[idx[sel]] = psi[idx[sel] ^ mask_b]
        psi = new
    return psi


m = 8
x_best = numbers["single_use_2_angle"]
plots = []
for angle, st, lab in ((x_best, BLUE, "best"), (math.pi / 4, RED, "T gates")):
    total = np.zeros(61)
    runs = []
    for sample in range(4):
        psi = product_state([(0, 0)] * m)
        run = np.zeros(61)
        for k in range(1, 61):
            for _ in range(3):
                psi = clifford_layer(psi, m)
            psi = (psi - 0 * psi) * math.cos(angle / 2) - 1j * math.sin(angle / 2) * apply_string(0, bit(m, 0), psi)
            run[k] = magic(psi, 2)
            total[k] += run[k] / 4
        runs.append(run)
    ks = np.arange(61)
    numbers["circuit_spread_" + lab] = float(np.max(np.abs(np.array(runs) - total)))
    plots.append((st, ks * angle / 2, total))
    numbers["circuit_first_slope_" + lab] = float(total[4] / (4 * angle / 2))
plots.append((DASH, [0, 7], [0, 7 * C2]))
fig("circuit", axis("xlabel={total angle $\\int|h|\\,dt$},ylabel={$M_2$},ymin=0,ymax=6,xmin=0,xmax=25,"
                    "legend pos=south east", plots,
                    "rotations at the best angle,T gates,slope $2/\\sqrt3$"),
    "Random Clifford gates with one rotation after every three layers, 8 qubits, mean of 4 runs. The Clifford gates "
    "are free. Magic grows at first at the single use rate and then saturates. Single runs differ from the mean by at most 0.6.")

with open("numbers.json", "w", encoding="utf-8") as f:
    json.dump(numbers, f, indent=1)
print(json.dumps(numbers))
