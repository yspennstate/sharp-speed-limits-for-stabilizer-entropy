"""Speed limit for stabilizer entropy: checks on small systems (natural logarithms).

Claims tested, for H = sum_a h_a P_a and a pure state, Xi_P = <P>^2 / 2^n, M_alpha = S_alpha(Xi) - n log 2:
  (A) |dM_1/dt| <= 2 lambda sum_a |h_a| (1 - <P_a>^2)
  (B) |dM_2/dt| <= sqrt(2) sum_a |h_a|
  (C) Heisenberg operators: |dS_alpha/dt| <= 4 Lambda(1/alpha - 1) J,  J = max_P sum_{a: {P_a,P}=0} |h_a|
  (D) sum_P chi(R,P) |<P>|^(2 alpha) >= 0  (chi = +1 if R and P commute, -1 if not)
"""
import math
import numpy as np

rng = np.random.default_rng(1)
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def strings(n):
    out = [np.eye(1, dtype=complex)]
    for _ in range(n):
        out = [np.kron(a, b) for a in out for b in (I2, X, Y, Z)]
    return np.array(out)


def commute_table(P):
    d = P.shape[1]
    prod = np.einsum("aij,bjk->abik", P, P, optimize=True)
    diff = np.abs(prod - np.swapaxes(prod, 0, 1)).sum(axis=(2, 3))
    return np.where(diff < 1e-9, 1, -1)


def y_tanh():
    y = 1.0
    for _ in range(60):
        y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
    return y


LAM = y_tanh() / math.cosh(y_tanh())


def Lambda(z):
    z = abs(z)
    if z < 1e-12:
        return LAM
    ys = np.linspace(1e-6, 30, 300001)
    return float(np.max(np.sinh(z * ys) / (z * np.cosh(ys))))


def expect(P, psi):
    return np.real(np.einsum("i,aij,j->a", psi.conj(), P, psi, optimize=True))


def entropy(p, alpha):
    p = p[p > 1e-300]
    if alpha == 1:
        return float(-np.sum(p * np.log(p)))
    return float(math.log(np.sum(p ** alpha)) / (1 - alpha))


def evolve(H, psi, dt):
    w, V = np.linalg.eigh(H)
    return V @ (np.exp(-1j * w * dt) * (V.conj().T @ psi))


def random_state(d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


def rates(P, table, idx, h, psi, alpha, dt=1e-6):
    d = len(psi)
    H = np.tensordot(h, P[idx], 1)
    a = entropy(expect(P, evolve(H, psi, -dt)) ** 2 / d, alpha)
    b = entropy(expect(P, evolve(H, psi, dt)) ** 2 / d, alpha)
    return (b - a) / (2 * dt)


worst = {"A": 0.0, "B": 0.0, "C": 0.0}
for n in (1, 2, 3, 4):
    P = strings(n)
    T = commute_table(P)
    d = 2 ** n
    for trial in range(150):
        k = int(rng.integers(1, min(8, len(P) - 1) + 1))
        idx = rng.choice(np.arange(1, len(P)), size=k, replace=False)
        h = rng.normal(size=k)
        psi = random_state(d)
        if trial % 2:  # states with little magic: a product state evolved briefly
            psi = np.eye(d)[0].astype(complex)
            psi = evolve(np.tensordot(rng.normal(size=k), P[idx], 1), psi, rng.uniform(0, 1))
        ev = expect(P, psi)
        boundA = 2 * LAM * np.sum(np.abs(h) * (1 - ev[idx] ** 2))
        if boundA > 1e-9:
            worst["A"] = max(worst["A"], abs(rates(P, T, idx, h, psi, 1)) / boundA)
        worst["B"] = max(worst["B"], abs(rates(P, T, idx, h, psi, 2)) / (math.sqrt(2) * np.abs(h).sum()))
        # operator: a random Hermitian operator, coefficients c_P
        c = rng.normal(size=len(P))
        c /= np.linalg.norm(c)
        O = np.tensordot(c, P, 1) / math.sqrt(d)
        H = np.tensordot(h, P[idx], 1)
        w, V = np.linalg.eigh(H)
        J = max(np.sum(np.abs(h)[T[idx, p] < 0]) for p in range(len(P)))
        for alpha in (1, 2, 3):
            vals = []
            for dt in (-1e-6, 1e-6):
                U = (V * np.exp(1j * w * dt)) @ V.conj().T
                Ot = U @ O @ U.conj().T
                cc = np.real(np.einsum("aij,ji->a", P, Ot, optimize=True)) / math.sqrt(d)
                vals.append(entropy(cc ** 2, alpha))
            rate = abs(vals[1] - vals[0]) / 2e-6
            if J > 0:
                worst["C"] = max(worst["C"], rate / (4 * Lambda(1 / alpha - 1) * J))
    print("n =", n, {key: round(val, 4) for key, val in worst.items()}, flush=True)

# sharpness: independent qubits
print("Lambda(1/2) =", Lambda(0.5), "1/sqrt2 =", 1 / math.sqrt(2), "lambda =", LAM)
ys = y_tanh()
for n in (1, 3):
    P = strings(n)
    T = commute_table(P)
    idx = np.array([3 * 4 ** (n - 1 - q) for q in range(n)])  # Z on qubit q
    h = rng.uniform(0.3, 1.5, size=n)
    theta = math.atan(math.exp(-ys))
    psi = np.eye(1, dtype=complex)[0]
    bloch = rng.uniform(0.4, 2.7, size=n)
    for q in range(n):
        psi = np.kron(psi, np.array([math.cos(bloch[q] / 2), np.exp(1j * theta) * math.sin(bloch[q] / 2)]))
    bound = 2 * LAM * np.sum(h * np.sin(bloch) ** 2)
    print("states, n =", n, "ratio to bound (A):", abs(rates(P, T, idx, h, psi, 1)) / bound)
best = 0.0
P = strings(1)
T = commute_table(P)
for ang in np.linspace(0, math.pi / 2, 4001):
    psi = np.array([1, np.exp(1j * ang)]) / math.sqrt(2)
    best = max(best, abs(rates(P, T, np.array([3]), np.array([1.0]), psi, 2)))
print("one qubit, max dM_2/dt / h =", best, "2/sqrt3 =", 2 / math.sqrt(3))

# (D): minimise the signed sum over states, by random search and local descent
for alpha in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
    low = math.inf
    for n in (2, 3):
        P = strings(n)
        T = commute_table(P)
        d = 2 ** n

        def value(v, r):
            v = v / np.linalg.norm(v)
            m = np.abs(expect(P, v)) ** (2 * alpha)
            return float(np.dot(T[r], m) / m.sum())

        for r in (1, 3 * 4 ** (n - 1)):
            for start in range(12):
                v = random_state(d)
                best_v, step = value(v, r), 0.5
                while step > 2e-3:
                    moved = False
                    for _ in range(25):
                        u = v + step * random_state(d)
                        val = value(u, r)
                        if val < best_v:
                            v, best_v, moved = u / np.linalg.norm(u), val, True
                    if not moved:
                        step /= 2
                low = min(low, best_v)
    print("alpha =", alpha, "smallest signed escort sum found:", round(low, 6), flush=True)
