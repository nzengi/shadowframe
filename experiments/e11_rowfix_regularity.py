"""E11 - is the system left by the row-fixing attack semi-regular?

The row-fixing estimate assumes that after fixing the first row x of the frame the
remaining (m-1)m/2 quadrics in D - n - (m-1) unknowns are semi-regular.  Top-degree
parts: K has first row 0 and x . k_i = 0 for the other rows (x = e_1: one column of K
vanishes); we restrict to a random subspace of the right dimension (n = 2m, split form).
"""
import numpy as np
from e3_regularity import hilbert, hyp
from e6_specialisation import predicted, trim

def forms(m, v, p, rng):
    n, h = 2 * m, m
    eta = hyp(n)
    K = rng.integers(0, p, size=(v, m, n), dtype=np.int64)
    K[:, 0, :] = 0
    K[:, :, h] = 0
    out = []
    for i in range(1, m):
        for j in range(i, m):
            f = {}
            for a in range(v):
                for b in range(a, v):
                    c = int(K[a, i] @ eta @ K[b, j]) + (int(K[b, i] @ eta @ K[a, j]) if a != b else 0)
                    f[(a, b)] = c % p
            out.append(f)
    return out

if __name__ == "__main__":
    p = 31; rng = np.random.default_rng(11); bad = 0
    for m in (5, 6, 7, 8):
        D = m * (m + 1) // 2; n = 2 * m
        v = D - n - (m - 1); Q = (m - 1) * m // 2
        pred = predicted(Q, v, 12)
        hs = trim(hilbert(forms(m, v, p, rng), v, len(pred) - 1, p))
        ok = hs == pred; bad += not ok
        print(f"m={m} n={n}: after fixing one row, {Q} quadrics in {v} unknowns")
        print(f"   measured  {hs}\n   predicted {pred}   {'MATCH' if ok else 'DIFFERENT'}", flush=True)
    print("all cases semi-regular" if not bad else f"{bad} case(s) deviate")
