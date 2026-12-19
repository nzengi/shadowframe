"""E6 - does an FSP system stay semi-regular after guessing variables?

The hybrid-attack estimate in the paper ASSUMES that fixing g of the D = M unknowns
leaves a semi-regular system (M quadrics in D-g unknowns).  Here we test it on the
top-degree parts: restrict the M Gram quadrics to a random (D-g)-dimensional subspace
and compare the Hilbert function with (i) a random quadratic system of the same shape
and (ii) the semi-regular prediction [ (1-z^2)^M / (1-z)^(D-g) ]_+ .
"""
import math, sys
import numpy as np
from e3_regularity import hilbert, rank_mod

def hyp(n):
    h = n // 2; e = np.zeros((n, n), dtype=np.int64)
    for i in range(h): e[i, i + h] = e[i + h, i] = 1
    return e

def predicted(M, v, dmax):
    out = []
    for d in range(dmax + 1):
        c = sum((-1) ** k * math.comb(M, k) * math.comb(v - 1 + d - 2 * k, d - 2 * k)
                for k in range(d // 2 + 1))
        if c <= 0: out.append(0); break
        out.append(c)
    return out

def gram_forms(m, n, eta, v, p, rng):
    """top-degree parts on a random v-dimensional subspace of F^{m x n}."""
    K = rng.integers(0, p, size=(v, m, n), dtype=np.int64)
    forms = []
    for i in range(m):
        for j in range(i, m):
            f = {}
            for a in range(v):
                for b in range(a, v):
                    c = int(K[a, i] @ eta @ K[b, j]) + (int(K[b, i] @ eta @ K[a, j]) if a != b else 0)
                    f[(a, b)] = c % p
            forms.append(f)
    return forms

def rand_forms(M, v, p, rng):
    return [{(a, b): int(rng.integers(0, p)) for a in range(v) for b in range(a, v)} for _ in range(M)]

def trim(h):
    out = []
    for x in h:
        out.append(x)
        if x == 0: break
    return out

if __name__ == "__main__":
    p = 31; rng = np.random.default_rng(7)
    cases = [(3, 6, 1), (3, 6, 2), (4, 8, 1), (4, 8, 2), (4, 8, 3), (4, 8, 4), (5, 10, 6), (5, 10, 7), (5, 10, 8)]
    bad = 0
    for m, n, g in cases:
        M = m * (m + 1) // 2; v = M - g
        pred = predicted(M, v, 12); dmax = len(pred) - 1
        hs = trim(hilbert(gram_forms(m, n, hyp(n), v, p, rng), v, dmax, p))
        hr = trim(hilbert(rand_forms(M, v, p, rng), v, dmax, p))
        ok = hs == pred and hr == pred
        bad += not ok
        print(f"m={m} n={n} M={M} guessed g={g} -> {v} unknowns (n {'<' if n < M else '>='} D)")
        print(f"   FSP       {hs}\n   random    {hr}\n   predicted {pred}   {'MATCH' if ok else 'DIFFERENT'}", flush=True)
    print("all cases semi-regular" if not bad else f"{bad} case(s) deviate")
