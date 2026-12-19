"""E4 - the row-fixing attack on a toy FSP instance, against exhaustive search.

Guessing one row x of the secret frame turns n coordinate equations AND the m-1
orthogonality relations x eta z_i^T = G_1i into LINEAR equations on the solution
coordinates t. Toy: q = 3, m = 4, n = 8, split form, isotropic (G = 0), D = M = 10.
"""
import itertools, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import matvec, solve_affine, unvec, vec, transpose, matmul, rank
from sf.frames import XOF, bil, gram, hyperbolic, sample_frame, zero

q, m, n = 3, 4, 8
eta, G = hyperbolic(n), zero(m)
M = m * (m + 1) // 2
r = m * n - M
x = XOF(b"e4-instance", q)
Z = sample_frame(G, eta, q, x)
H = x.matrix(r, m * n)
y = matvec(H, vec(Z), q)
z0, N = solve_affine(H, y, q)
D = len(N)
print(f"instance: q={q} m={m} n={n} r={r}, solution space dimension D={D}")

def frame_of(t):
    v = list(z0)
    for c, b in zip(t, N):
        if c: v = [(a + c * e) % q for a, e in zip(v, b)]
    return unvec(v, m, n)

def good(Zc): return rank(Zc, q) == m and gram(Zc, eta, q) == G

t0 = time.time()
exh = {tuple(vec(frame_of(t))) for t in itertools.product(range(q), repeat=D) if good(frame_of(t))}
print(f"exhaustive search: {q**D} candidates, {len(exh)} solution(s), {time.time()-t0:.1f}s")

# row-fixing: row 1 of Z(t) is z0[0:n] + sum_a t_a N_a[0:n]
t0 = time.time()
guesses = lin_ok = 0; found = set()
A1 = transpose([b[:n] for b in N])                      # n x D
for xg in itertools.product(range(q), repeat=n):
    if not any(xg) or bil(xg, xg, eta, q) != 0: continue
    guesses += 1
    A = [list(row) for row in A1]; b = [(xg[c] - z0[c]) % q for c in range(n)]
    ex = [sum(eta[i][j] * xg[j] for j in range(n)) % q for i in range(n)]      # eta x^T
    for i in range(1, m):                                # x eta z_i(t)^T = 0 : linear in t
        A.append([sum(bv[i * n + c] * ex[c] for c in range(n)) % q for bv in N])
        b.append((-sum(z0[i * n + c] * ex[c] for c in range(n))) % q)
    sol = solve_affine(A, b, q)
    if sol is None: continue
    lin_ok += 1
    t_part, ker = sol
    for coeffs in itertools.product(range(q), repeat=len(ker)):
        t = list(t_part)
        for c, kv in zip(coeffs, ker):
            if c: t = [(a + c * e) % q for a, e in zip(t, kv)]
        Zc = frame_of(t)
        if good(Zc): found.add(tuple(vec(Zc)))
print(f"row-fixing: {guesses} isotropic guesses (vs {q**D}), {lin_ok} survive the linear test, "
      f"{len(found)} solution(s), {time.time()-t0:.1f}s")
assert found == exh and tuple(vec(Z)) in found
print("row-fixing recovers exactly the exhaustive solution set  OK")
