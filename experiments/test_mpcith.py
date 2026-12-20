"""Tests for the shared-isometry protocol (sf/mpcith.py): completeness, tamper
resistance, wrong-witness rejection, the seed tree, the compact frame encoding,
and a statistical check of the honest-verifier simulator at a tiny size."""
import collections, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import identity, matmul, matvec, vec
from sf.frames import XOF, gram, hyperbolic, sample_frame, zero
from sf.mpcith import (MPCParams, keygen, sign, verify, tree_leaves, tree_path, tree_rebuild,
                       real_round_view, simulate_round, recompute_round)
from sf.protocol import H_from_seed, SEED


def run(name, q, m, n, eta, G, rounds, N):
    M = m * (m + 1) // 2
    pp = MPCParams(q, m, n, eta, G, m * n - M, rounds, N, name)
    t = time.time(); pk, Z = keygen(pp); tk = time.time() - t
    msg = b"two-time shadows, shared isometry"
    t = time.time(); sig = sign(pp, pk, Z, msg); ts = time.time() - t
    t = time.time(); ok = verify(pp, pk, msg, sig); tv = time.time() - t
    assert ok, "honest signature rejected"
    assert not verify(pp, pk, msg + b"!", sig), "message tamper accepted"
    step = max(1, len(sig) // 97)
    for pos in range(0, len(sig), step):
        bad = bytearray(sig); bad[pos] ^= 1
        assert not verify(pp, pk, msg, bytes(bad)), f"bit flip at {pos} accepted"
    Z2 = sample_frame(G, eta, q, XOF(os.urandom(16), q))        # right Gram, wrong syndrome
    assert not verify(pp, pk, msg, sign(pp, pk, Z2, msg)), "wrong witness accepted"
    print(f"{name:26s} q={q} m={m} n={n} N={N} rounds={rounds} compact={pp.compress} "
          f"|sig|={len(sig)}B  sign {ts:.1f}s verify {tv:.1f}s  OK", flush=True)


# seed tree: the opened leaves are exactly the committed ones
pp = MPCParams(31, 2, 4, hyperbolic(4), zero(2), 5, 1, 16)
salt, root = os.urandom(2 * SEED), os.urandom(SEED)
leaves = tree_leaves(pp, salt, 3, root)
for a in range(16):
    got = tree_rebuild(pp, salt, 3, tree_path(pp, salt, 3, root, a), a)
    assert got[a] is None and all(got[i] == leaves[i] for i in range(16) if i != a)
print("seed tree OK")

# compact encoding round-trips and always decodes to an isotropic frame
pp = MPCParams(31, 4, 8, hyperbolic(8), zero(4), 22, 1, 2)
cnt = 0
for k in range(60):
    Zk = sample_frame(pp.G, pp.eta, 31, XOF(b"enc%d" % k, 31))
    try:
        b = pp.enc_frame(Zk)
    except ValueError:
        continue
    cnt += 1
    assert len(b) == pp.zsz == 23 and pp.dec_frame(b) == Zk
for k in range(60):                                             # arbitrary bytes decode to V_0 or fail
    x = XOF(b"junk%d" % k, 31)
    data = bytes([k % 2]) + bytes(x.vector(22))
    try:
        Zd = pp.dec_frame(data)
    except ValueError:
        continue
    assert gram(Zd, pp.eta, 31) == zero(4)
print(f"compact frame encoding OK ({cnt}/60 frames encodable in one of the two charts)")

run("isotropic m=2 n=4", 31, 2, 4, hyperbolic(4), zero(2), 6, 8)
run("isotropic m=4 n=8", 31, 4, 8, hyperbolic(8), zero(4), 4, 16)
run("isotropic m=3 n=8 (n>2m)", 31, 3, 8, hyperbolic(8), zero(3), 4, 8)
run("Stiefel m=3 n=7", 31, 3, 7, identity(7), identity(3), 4, 8)

# simulator: a simulated round is accepted by the verifier's recomputation, and the
# joint law of (Z0, s_alpha) matches the real one (tiny size, chi-square).
q, m, n, N = 3, 1, 4, 4
pp = MPCParams(q, m, n, hyperbolic(n), zero(m), m * n - 1, 1, N)
assert not pp.compress
pk, Z = keygen(pp)
H = H_from_seed(pp, pk[0])
kappa, alpha, T = 2, 1, 6000
sim = simulate_round(pp, pk, kappa, alpha)
coms, u, _ = recompute_round(pp, H, pk[1], sim["salt"], 0, kappa, alpha, sim["z0b"], sim["s_alpha"],
                             sim["path"], sim["com_alpha"])
assert u == sim["u"] and coms == sim["coms"]
real, simc = collections.Counter(), collections.Counter()
for _ in range(T):
    Z0, sa = real_round_view(pp, pk, Z, kappa, alpha)
    real[(tuple(Z0[0]), tuple(sa[0][:1]))] += 1
    s = simulate_round(pp, pk, kappa, alpha)
    simc[(tuple(s["Z0"][0]), tuple(s["s_alpha"][0][:1]))] += 1
cells = set(real) | set(simc)
iso = sum(1 for a in range(q ** n) if any(v := [(a // q ** k) % q for k in range(n)])
          and (v[0] * v[2] + v[1] * v[3]) % q == 0)
assert len(cells) == iso * q, (len(cells), iso * q)
exp = T / len(cells)
chi_r = sum((real[c] - exp) ** 2 / exp for c in cells)
chi_s = sum((simc[c] - exp) ** 2 / exp for c in cells)
dof = len(cells) - 1
print(f"HVZK check: {len(cells)} cells, chi2 real {chi_r:.1f}, simulated {chi_s:.1f} (dof {dof})")
assert chi_r < dof + 5 * (2 * dof) ** 0.5 and chi_s < dof + 5 * (2 * dof) ** 0.5
print("all shared-isometry tests passed")
