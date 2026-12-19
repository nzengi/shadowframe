"""Completeness / tamper tests for the FSP signature at toy and mid sizes."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.frames import hyperbolic, zero, gram, XOF, sample_frame, sample_isometry
from sf.field import identity, matmul, transpose, rank
from sf.protocol import Params, keygen, sign, verify

def run(name, q, m, n, eta, G, rounds):
    M = m * (m + 1) // 2
    pp = Params(q, m, n, eta, G, m * n - M, rounds, name)
    t = time.time(); pk, Z = keygen(pp); tk = time.time() - t
    assert gram(Z, eta, q) == G and rank(Z, q) == m
    msg = b"two-time shadows"
    t = time.time(); sig = sign(pp, pk, Z, msg); ts = time.time() - t
    t = time.time(); ok = verify(pp, pk, msg, sig); tv = time.time() - t
    assert ok, "honest signature rejected"
    assert not verify(pp, pk, msg + b"!", sig), "wrong message accepted"
    bad = 0
    for pos in range(70, len(sig), max(1, len(sig) // 40)):
        s2 = bytearray(sig); s2[pos] ^= 1
        bad += verify(pp, pk, msg, bytes(s2))
    assert bad == 0, "tampered signature accepted"
    # a frame with the right Gram but wrong syndrome must not verify
    Z2 = sample_frame(G, eta, q, XOF(os.urandom(16), q))
    assert not verify(pp, pk, msg, sign(pp, pk, Z2, msg)), "wrong witness accepted"
    print(f"{name:28s} q={q} m={m} n={n} r={pp.r} rounds={rounds} |sig|={len(sig)}B "
          f"keygen {tk:.2f}s sign {ts:.2f}s verify {tv:.2f}s  OK")

# isotropic ("2T") frames: Gram = 0 in the split form
run("isotropic toy", 7, 2, 6, hyperbolic(6), zero(2), 24)
run("isotropic m=4 n=8", 31, 4, 8, hyperbolic(8), zero(4), 32)
# orthonormal frames (Stiefel) and the full orthogonal group
run("Stiefel m=3 n=7", 31, 3, 7, identity(7), identity(3), 32)
run("orthogonal n=5", 31, 5, 5, identity(5), identity(5), 32)
# isometry sampler sanity
q = 31; eta = hyperbolic(10); B = sample_isometry(eta, q, XOF(b"x", q))
assert matmul(matmul(B, eta, q), transpose(B), q) == eta
print("all protocol tests passed")
