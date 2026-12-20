"""E7 - guessing points of the secret Lagrangian (n = 2m, G = 0, split form).

The row space U of an isotropic m-frame in the split space of dimension 2m is a
maximal totally isotropic subspace, so U meets EVERY fixed subspace T of dimension
m + j in dimension >= j.  An attacker can therefore guess a j-dimensional isotropic
subspace W of T (about q^(jm - j(j+1)/2) candidates) and impose  x . z_i(t) = 0  for
x in W, i = 1..m : these are jm LINEAR equations on the D = M unknowns.
A generic hybrid step with the same number of guessed field elements removes only
jm - j(j+1)/2 unknowns.  The price: on the guessed subspace the M Gram quadrics cut
out a variety of codimension only M - j(j+1)/2.

Part A measures the Hilbert function of the top-degree parts after the guess and
compares the first degree d with HF(d) = 0 against the generic hybrid step of equal
guessing cost.  Part B runs the attack on a toy instance.
"""
import itertools, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e3_regularity import hilbert, hyp
from e6_specialisation import predicted, trim


def guessed_forms(m, j, v, p, rng):
    """Gram quadrics on a random v-dim subspace of {K : K eta x_i^T = 0, i <= j},
    with x_i = e_i (isotropic, mutually orthogonal): columns h+1..h+j of K vanish."""
    n, h = 2 * m, m
    eta = hyp(n)
    K = rng.integers(0, p, size=(v, m, n), dtype=np.int64)
    K[:, :, h:h + j] = 0
    forms = []
    for i in range(m):
        for jj in range(i, m):
            f = {}
            for a in range(v):
                for b in range(a, v):
                    c = int(K[a, i] @ eta @ K[b, jj]) + (int(K[b, i] @ eta @ K[a, jj]) if a != b else 0)
                    f[(a, b)] = c % p
            forms.append(f)
    return forms


def first_zero(h):
    return h.index(0) if 0 in h else None


def part_a():
    p = 31
    rng = np.random.default_rng(77)
    print(f"Part A: Hilbert functions after guessing j points of the Lagrangian (F_{p})")
    print("  d0 = first degree with HF = 0 (the degree an XL/Groebner solver must reach)\n")
    #        m  j  dmax
    cases = [(4, 1, 6), (5, 1, 6), (5, 2, 4), (6, 1, 4), (6, 2, 5), (6, 3, 3), (7, 2, 4), (7, 3, 3), (8, 3, 3)]
    rows = []
    for m, j, dmax in cases:
        M = D = m * (m + 1) // 2
        g = j * m - j * (j + 1) // 2          # guessed field elements
        v = D - j * m                         # unknowns left after the Lagrangian guess
        vg = D - g                            # unknowns left after a generic guess of g elements
        if v <= 0:
            continue
        hs = trim(hilbert(guessed_forms(m, j, v, p, rng), v, dmax, p))
        lo = predicted(M, v, 30)                              # M semi-regular quadrics, v unknowns
        hi = predicted(M - j * (j + 1) // 2, v, 30)           # M - j(j+1)/2 quadrics, v unknowns
        gen = predicted(M, vg, 30)                            # generic hybrid of equal guessing cost
        d0 = first_zero(hs)
        print(f"m={m} n={2*m} M={M}  j={j}: guess {g} elements -> {v} unknowns "
              f"(generic hybrid: {vg} unknowns)")
        print(f"   after Lagrangian guess   HF = {hs}" + ("" if d0 is not None else "  (not yet 0)"))
        print(f"   semi-regular, {M:2d} quadrics / {v} unknowns : {lo}")
        print(f"   semi-regular, {M - j*(j+1)//2:2d} quadrics / {v} unknowns : {hi}")
        print(f"   generic hybrid, {M:2d} quadrics / {vg} unknowns: d0 = {first_zero(gen)}", flush=True)
        same = hs == lo[:len(hs)]
        print(f"   agrees with the semi-regular series of {M} quadrics in {v} unknowns"
              f"{'' if d0 is not None else ' up to the degree computed'}: {same}", flush=True)
        rows.append((m, j, g, v, vg, hs, d0, first_zero(lo), first_zero(hi), first_zero(gen), same))
    print("\n m  j  guess  unknowns  d0(measured)  d0(M quadrics)  d0(M-j(j+1)/2)  | generic: unknowns d0")
    for m, j, g, v, vg, hs, d0, dl, dh, dg, same in rows:
        print(f"{m:2d} {j:2d}  {g:4d}  {v:7d}  {('>%d' % (len(hs) - 1)) if d0 is None else str(d0):>11s}  {dl:13d}  {dh:14d}  | {vg:16d} {dg:3d}")
    print("all cases agree with M semi-regular quadrics in D - jm unknowns:", all(r[-1] for r in rows))
    return rows


def part_b():
    from sf.field import matvec, solve_affine, unvec, vec, rank
    from sf.frames import XOF, bil, gram, hyperbolic, sample_frame, zero
    q, m = 3, 4
    n = 2 * m
    eta, G = hyperbolic(n), zero(m)
    M = m * (m + 1) // 2
    r = m * n - M
    x = XOF(b"e4-instance", q)                 # the instance of experiment E4
    Z = sample_frame(G, eta, q, x)
    H = x.matrix(r, m * n)
    y = matvec(H, vec(Z), q)
    z0, N = solve_affine(H, y, q)
    D = len(N)

    def frame_of(t):
        v = list(z0)
        for c, b in zip(t, N):
            if c: v = [(a + c * e) % q for a, e in zip(v, b)]
        return unvec(v, m, n)

    def good(Zc): return rank(Zc, q) == m and gram(Zc, eta, q) == G

    exh = {tuple(vec(frame_of(t))) for t in itertools.product(range(q), repeat=D) if good(frame_of(t))}
    # T = span(e_1..e_{m+1}); guess a projective isotropic point x of T; x . z_i(t) = 0 for all i
    t0 = time.time()
    guesses = lin_ok = cand = 0
    found = set()
    for xg in itertools.product(range(q), repeat=m + 1):
        nz = next((c for c in xg if c), None)
        if nz != 1:                             # one representative per projective point
            continue
        xv = list(xg) + [0] * (n - m - 1)
        if bil(xv, xv, eta, q) != 0:
            continue
        guesses += 1
        ex = [sum(eta[i][jj] * xv[jj] for jj in range(n)) % q for i in range(n)]
        A = [[sum(bv[i * n + c] * ex[c] for c in range(n)) % q for bv in N] for i in range(m)]
        b = [(-sum(z0[i * n + c] * ex[c] for c in range(n))) % q for i in range(m)]
        sol = solve_affine(A, b, q)
        if sol is None:
            continue
        lin_ok += 1
        tp, ker = sol
        for coeffs in itertools.product(range(q), repeat=len(ker)):
            t = list(tp)
            for c, kv in zip(coeffs, ker):
                if c: t = [(a + c * e) % q for a, e in zip(t, kv)]
            cand += 1
            Zc = frame_of(t)
            if good(Zc): found.add(tuple(vec(Zc)))
    print(f"\nPart B: toy instance q={q} m={m} n={n}, D={D}: exhaustive search {q**D} candidates, "
          f"{len(exh)} solution(s)")
    print(f"  Lagrangian-point guess: {guesses} isotropic points of T, {lin_ok} consistent, "
          f"{cand} candidates examined in total, {len(found)} solution(s), {time.time()-t0:.1f}s")
    assert found == exh and tuple(vec(Z)) in found
    print("  recovers exactly the exhaustive solution set  OK")


if __name__ == "__main__":
    part_a()
    part_b()
