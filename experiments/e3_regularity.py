"""E3 - Hilbert function of the top-degree (homogeneous) part of FSP systems.

Z(t) = Z0 + sum_a t_a K_a with K_a uniform; the top-degree forms are
q_ij(t) = (K(t) eta K(t)^T)_ij, i <= j, with K(t) = sum_a t_a K_a, D = M variables.
For a regular sequence of M quadrics in M variables HF(d) = binom(M, d).
We compare: 2T regime (m <= n/2), the orthogonal case m = n, and random MQ.
"""
import itertools, math, os, sys
import numpy as np

def rank_mod(A, p):
    A = A.copy() % p
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0: continue
        piv = r + nz[0]
        if piv != r: A[[r, piv]] = A[[piv, r]]
        A[r] = (A[r] * pow(int(A[r, c]), -1, p)) % p
        idx = np.nonzero(A[r + 1:, c])[0] + r + 1
        if idx.size:
            A[idx] = (A[idx] - np.outer(A[idx, c], A[r])) % p
        r += 1
    return r

def monomials(D, d):
    return list(itertools.combinations_with_replacement(range(D), d))

def hilbert(forms, D, dmax, p):
    """forms: list of dicts {(a,b): coeff} with a<=b. Returns [HF(0..dmax)]."""
    out = []
    for d in range(dmax + 1):
        mons = monomials(D, d); index = {mo: i for i, mo in enumerate(mons)}
        if d < 2: out.append(len(mons)); continue
        mult = monomials(D, d - 2)
        A = np.zeros((len(mult) * len(forms), len(mons)), dtype=np.int64)
        row = 0
        for f in forms:
            for mu in mult:
                for (a, b), c in f.items():
                    A[row, index[tuple(sorted(mu + (a, b)))]] += c
                row += 1
        out.append(len(mons) - rank_mod(A, p))
    return out

def fsp_forms(m, n, eta, D, p, rng):
    K = rng.integers(0, p, size=(D, m, n), dtype=np.int64)
    forms = []
    for i in range(m):
        for j in range(i, m):
            f = {}
            for a in range(D):
                for b in range(a, D):
                    c = int(K[a, i] @ eta @ K[b, j]) + (int(K[b, i] @ eta @ K[a, j]) if a != b else 0)
                    f[(a, b)] = c % p
            forms.append(f)
    return forms

def random_forms(M, D, p, rng):
    return [{(a, b): int(rng.integers(0, p)) for a in range(D) for b in range(a, D)} for _ in range(M)]

def hyp(n):
    h = n // 2; e = np.zeros((n, n), dtype=np.int64)
    for i in range(h): e[i, i + h] = e[i + h, i] = 1
    return e

def main():
    p = 31
    rng = np.random.default_rng(2026)
    cases = [("2T  m=2 n=4 split", 2, 4, hyp(4), 4), ("2T  m=3 n=6 split", 3, 6, hyp(6), 7),
             ("2T  m=3 n=7 Eucl.", 3, 7, np.eye(7, dtype=np.int64), 7), ("2T  m=4 n=8 split", 4, 8, hyp(8), 5),
             ("2T  m=4 n=9 Eucl.", 4, 9, np.eye(9, dtype=np.int64), 5),
             ("orth m=n=3 Eucl.", 3, 3, np.eye(3, dtype=np.int64), 9), ("orth m=n=4 Eucl.", 4, 4, np.eye(4, dtype=np.int64), 5),
             ("mid m=3 n=4 Eucl. (m>n/2)", 3, 4, np.eye(4, dtype=np.int64), 9)]
    if len(sys.argv) > 1: p = int(sys.argv[1])
    print(f"field F_{p}", flush=True)
    for name, m, n, eta, dmax in cases:
        M = m * (m + 1) // 2
        reg = [math.comb(M, d) for d in range(dmax + 1)]
        hf = hilbert(fsp_forms(m, n, eta, M, p, rng), M, dmax, p)
        hr = hilbert(random_forms(M, M, p, rng), M, dmax, p)
        print(f"{name:27s} M=D={M:2d}  HF={hf}")
        print(f"{'':27s}   random MQ={hr}")
        print(f"{'':27s}   binom(M,d)={reg}   regular: {hf == reg}")

if __name__ == '__main__':
    main()
