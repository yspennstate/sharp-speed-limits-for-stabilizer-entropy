# Sharp speed limits for stabilizer entropy

The paper is `sharp-speed-limits-for-stabilizer-entropy.tex` / `sharp-speed-limits-for-stabilizer-entropy.pdf`; figure files are in `figs/`.

## Abstract

The stabilizer Rényi entropy measures how far a state is from those that a classical computer can follow cheaply. We bound how fast a Hamiltonian H=Σ_ah_aP_a, written in Pauli strings, can change it. For every pure state and any number of qubits, we prove that the entropy of order two changes at a rate of at most (2/√3)Σ_a|h_a|, and the Shannon version at most 2λΣ_a|h_a| Var(P_a), where λ=0.6627... is the largest value of y/cosh y. Every integer order above two has its own sharp constant as well. All these constants are attained by independent qubits, so neither entanglement nor interaction helps to create magic faster than rotating single qubits. The magic of a region, or of a system coupled to an environment, also has a speed limit at integer orders from two on, which does not grow with the size of the region. For Heisenberg operators we give the sharp bound at every order α≥1/2. Whether the largest rate can be kept up over long times is open: rotating fresh qubits reaches about 71 per cent of it.

## Programs

Python 3 (numpy, scipy). Saved output is in the `.out` files.

- `check_cert.py`: Test the proof of the one-variable inequality behind the rate bound for even orders (pure Python).
- `check_dual.py`: Single-shift certificate: (2/(a-1)) |g'(x)| <= K (g(x) + g(x - x0)), with x0 the maximiser of g'/(1+g).
- `check_lp.py`: Upper bound on the Renyi-alpha rate from the half-weight inequality at every phase, as a linear program.
- `check_magic.py`: Speed limit for stabilizer entropy: checks on small systems (natural logarithms).
- `check_magic_lib.py`: Helpers shared by the checks (cut from check_magic.py).
- `check_odd.py`: Every integer order (pure Python): the sign lemma and the rate bound, on random states and Hamiltonians.
- `check_region.py`: Does the order-two speed limit hold for the magic of a region? (pure Python, hill climbing)
- `check_region2.py`: Independent check of the two-qubit region rate above 2/sqrt3: finite differences of the actual evolution.
- `check_region3.py`: Test the two facts behind the region bound (pure Python).
- `check_sharp.py`: Largest |dM_alpha/dt| for H = one Pauli string with coefficient 1, over pure states of n qubits.
- `check_var.py`: Is sum_P chi(R,P) <P>^(2a) >= <R>^2 sum_P <P>^(2a) for pure states? Minimise the difference over states.
- `magic.py`: Exact stabilizer entropy and its time derivative for Pauli Hamiltonians on a few qubits (natural logarithms).
- `make_figs.py`: Write figs/*.tex (one complete figure with caption per file) and numbers.json with the quoted numbers.
