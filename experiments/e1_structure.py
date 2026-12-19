"""E1 - structure checks by exhaustive enumeration at toy sizes.
 (a) Witt transitivity: the full-rank frames with a given Gram matrix form ONE O(n,eta)-orbit.
 (b) counting formula for isotropic frames in the split form.
 (c) the row-by-row sampler is uniform on O(n,eta).
 (d) Casimir matching  tr((eta L)^2) = -2 det(Z eta Z^T),  L = Z^T J Z   (m = 2).
"""
import itertools, os, random, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import identity, matmul, rank, transpose
from sf.frames import XOF, bil, gram, hyperbolic, sample_isometry

def T(M): return tuple(tuple(r) for r in M)

def group(eta, q):
    n = len(eta)
    gens = []
    for v in itertools.product(range(q), repeat=n):
        nv = bil(v, v, eta, q)
        if nv == 0: continue
        inv = pow(nv, -1, q)
        ev = [sum(eta[i][j] * v[j] for j in range(n)) % q for i in range(n)]  # eta v^T
        # reflection acting on row vectors: x -> x - 2 (x.v)/(v.v) v
        gens.append(T([[((1 if i == j else 0) - 2 * inv * ev[i] * v[j]) % q for j in range(n)] for i in range(n)]))
    gens = list(set(gens))
    seen = {T(identity(n))}; frontier = list(seen)
    while frontier:
        nxt = []
        for g in frontier:
            for s in gens:
                h = T(matmul(g, s, q))
                if h not in seen: seen.add(h); nxt.append(h)
        frontier = nxt
    return seen

def check(name, eta, q, m, expected_order):
    n = len(eta)
    Gp = group(eta, q)
    assert len(Gp) == expected_order, (len(Gp), expected_order)
    assert all(matmul(matmul(g, eta, q), transpose(g), q) == eta for g in random.sample(sorted(Gp), 50))
    classes = defaultdict(list)
    for flat in itertools.product(range(q), repeat=m * n):
        Z = [list(flat[i * n:(i + 1) * n]) for i in range(m)]
        if rank(Z, q) == m: classes[T(gram(Z, eta, q))].append(T(Z))
    for G, frames in classes.items():
        orbit = {T(matmul(frames[0], g, q)) for g in Gp}
        assert orbit == set(frames), "fibre is not a single orbit"
    print(f"{name}: |O|={len(Gp)}, {len(classes)} Gram classes of full-rank {m}-frames, each a single orbit  OK")
    return Gp, classes

q = 3
Gp, cl = check("split form n=4, q=3, m=2", hyperbolic(4), q, 2, 1152)
nu = 2
for m in (1, 2):
    formula = 1
    for i in range(m): formula *= q**i * (q**(nu - i) - 1) * (q**(nu - i - 1) + 1)
    if m == 2: assert len(cl[((0, 0), (0, 0))]) == formula
    print(f"  isotropic {m}-frames, formula = {formula}" + ("  (matches enumeration)" if m == 2 else ""))
check("Euclidean form n=3, q=5, m=2", identity(3), 5, 2, 240)
check("Euclidean form n=3, q=5, m=3", identity(3), 5, 3, 240)

# (c) sampler uniformity on O(4, split) over F_3
N = 1152 * 60
cnt = Counter(T(sample_isometry(hyperbolic(4), 3, XOF(i.to_bytes(8, "little"), 3))) for i in range(N))
assert set(cnt) == Gp
chi2 = sum((c - 60) ** 2 / 60 for c in cnt.values())
print(f"sampler: all 1152 isometries hit; chi^2 = {chi2:.1f} on 1151 d.o.f. (expected ~1151 +- 48)")
assert abs(chi2 - 1151) < 5 * 48

# (d) Casimir matching
rnd = random.Random(1)
for q, n in ((31, 6), (101, 8), (7, 4)):
    eta = hyperbolic(n); J = [[0, 1], [q - 1, 0]]
    for _ in range(200):
        Z = [[rnd.randrange(q) for _ in range(n)] for _ in range(2)]
        L = matmul(matmul(transpose(Z), J, q), Z, q)
        eL = matmul(eta, L, q); sq = matmul(eL, eL, q)
        G = gram(Z, eta, q)
        assert sum(sq[i][i] for i in range(n)) % q == (-2 * (G[0][0] * G[1][1] - G[0][1] ** 2)) % q
print("Casimir matching tr((eta L)^2) = -2 det Gram  OK")
