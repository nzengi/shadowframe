"""E10 - collisions of the syndrome map Z -> H vec(Z) on V_G in polynomial time (n >= 2m).

A commitment Com(Z) = H vec(Z) on frames with Gram matrix G is binding only if it is hard
to find Z != Z' in V_G with H vec(Z - Z') = 0.  It is not.  Pick ANY Delta != 0 in ker H
and write Z = Y - Delta/2, Z' = Y + Delta/2.  Then
    Gram(Z) = Gram(Z') = G   <=>   Y eta Delta^T is skew   and   Gram(Y) = G - Gram(Delta)/4.
These conditions are triangular: row y_i must satisfy
    y_i . delta_i = 0,   y_i . delta_j = - y_j . delta_i  (j < i),   y_i . y_j = G'_ij  (j < i)
(2i - 1 linear equations in n unknowns) and ONE quadratic equation y_i . y_i = G'_ii.
For n >= 2m every row has at least one free direction, and a quadratic equation on a
line is solved directly.  No search beyond a few restarts.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import matvec, rank, solve_affine, unvec, vec
from sf.frames import XOF, bil, gram, hyperbolic, identity, zero


def collide(q, m, n, eta, G, H, xof, restarts=200):
    """Returns (Z, Z2, tries) with Z != Z2 in V_G and H vec(Z) = H vec(Z2)."""
    _, ker = solve_affine(H, [0] * len(H), q)
    inv2, inv4 = pow(2, -1, q), pow(4, -1, q)
    ex = lambda v: [sum(eta[a][b] * v[b] for b in range(n)) % q for a in range(n)]   # eta v^T
    for attempt in range(1, restarts + 1):
        dv = [0] * (m * n)
        for b in ker:                                           # random Delta in ker H
            c = xof.elem()
            if c: dv = [(a + c * e) % q for a, e in zip(dv, b)]
        D = unvec(dv, m, n)
        if not any(dv): continue
        GD = gram(D, eta, q)
        Gp = [[(G[i][j] - inv4 * GD[i][j]) % q for j in range(m)] for i in range(m)]
        Y, ok = [], True
        for i in range(m):
            A = [ex(D[i])] + [ex(D[j]) for j in range(i)] + [ex(Y[j]) for j in range(i)]
            b = [0] + [(-bil(Y[j], D[i], eta, q)) % q for j in range(i)] + [Gp[i][j] for j in range(i)]
            sol = solve_affine(A, b, q)
            if sol is None or not sol[1]: ok = False; break
            p, N = sol
            for v in N[1:]:                                     # random point of the affine space
                c = xof.elem()
                if c: p = [(a + c * e) % q for a, e in zip(p, v)]
            v = N[0]                                            # solve the quadratic on a line
            a2, b1, c0 = bil(v, v, eta, q), 2 * bil(p, v, eta, q) % q, (bil(p, p, eta, q) - Gp[i][i]) % q
            s = next((s for s in range(q) if (a2 * s * s + b1 * s + c0) % q == 0), None)
            if s is None: ok = False; break
            Y.append([(a + s * e) % q for a, e in zip(p, v)])
        if not ok: continue
        Z = [[(y - inv2 * d) % q for y, d in zip(ry, rd)] for ry, rd in zip(Y, D)]
        Z2 = [[(y + inv2 * d) % q for y, d in zip(ry, rd)] for ry, rd in zip(Y, D)]
        if rank(Z, q) == m and rank(Z2, q) == m:
            return Z, Z2, attempt
    raise RuntimeError("no collision found")


if __name__ == "__main__":
    cases = [("isotropic, D = M (signature parameters)", 251, 9, 18, None, 45),
             ("isotropic, D = M (signature parameters)", 31, 10, 20, None, 55),
             ("isotropic, hiding-size kernel D = 2M", 251, 9, 18, None, 90),
             ("isotropic, n > 2m", 31, 6, 16, None, 21),
             ("Stiefel G = I, Euclidean form", 31, 5, 11, "I", 15)]
    for name, q, m, n, kind, D in cases:
        eta = hyperbolic(n) if kind is None else identity(n)
        G = zero(m) if kind is None else identity(m)
        r = m * n - D
        tt, tries = 0.0, 0
        for s in range(3):
            x = XOF(b"e10-%d-%d-%d-%d" % (q, m, n, s), q)
            H = x.matrix(r, m * n)
            t0 = time.time()
            Z, Z2, a = collide(q, m, n, eta, G, H, x)
            tt += time.time() - t0; tries += a
            assert Z != Z2 and gram(Z, eta, q) == G and gram(Z2, eta, q) == G
            assert matvec(H, vec(Z), q) == matvec(H, vec(Z2), q)
        print(f"{name:42s} q={q} m={m} n={n} r={r}: 3/3 collisions, "
              f"{tt/3:.2f}s and {tries/3:.1f} attempts on average", flush=True)
    print("the syndrome map on V_G is not collision resistant for n >= 2m  OK")
