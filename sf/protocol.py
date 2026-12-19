"""Isometry-masked 5-pass identification for the Frame Syndrome Problem (FSP)
and its Fiat-Shamir signature.

FSP instance : (eta, G, H, y);  witness : frame Z with
        Z eta Z^T = G   and   H vec(Z) = y.

One round (soundness error (q+1)/2q):
  P: B <- O(n,eta) from seed_B,  R' <- F^{m x n} from seed_R,  R = R' B^{-1},
     Z' = Z B,  c1 = Com(seed_B, H vec R),  c2 = Com(seed_R, Z')
  V: alpha <- F_q
  P: W = R' + alpha Z'
  V: b <- {0,1}
  b = 0: P reveals seed_B.   V checks c1 = Com(seed_B, H vec(W B^{-1}) - alpha y)
  b = 1: P reveals seed_R, Z'. V checks Gram(Z') = G, rank Z' = m,
         c2 = Com(seed_R, Z'),  W = R' + alpha Z'.
"""
import hashlib
import os

from .field import inverse, mat_add, mat_scale, matmul, matvec, vec
from .frames import XOF, gram, is_frame_with_gram, isometry_inverse, sample_frame, sample_isometry

SEED = 16
DIG = 32


class Params:
    def __init__(self, q, m, n, eta, G, r, rounds, name=""):
        self.q, self.m, self.n, self.eta, self.G, self.r, self.rounds = q, m, n, eta, G, r, rounds
        self.eta_inv = inverse(eta, q)
        self.name = name
        self.ebytes = 1 if q <= 256 else 2

    def enc(self, M):
        return b"".join(int(x).to_bytes(self.ebytes, "little") for row in M for x in row)

    def encv(self, v):
        return b"".join(int(x).to_bytes(self.ebytes, "little") for x in v)

    def dec(self, data, rows, cols):
        e = self.ebytes
        if len(data) != rows * cols * e:
            raise ValueError("bad length")
        vals = [int.from_bytes(data[i:i + e], "little") for i in range(0, len(data), e)]
        if any(v >= self.q for v in vals):
            raise ValueError("non-canonical element")
        return [vals[i * cols:(i + 1) * cols] for i in range(rows)]


def H_from_seed(pp, seed):
    return XOF(b"H" + seed, pp.q).matrix(pp.r, pp.m * pp.n)


def keygen(pp, rng=os.urandom):
    seed_H, seed_Z = rng(SEED), rng(2 * SEED)
    Z = sample_frame(pp.G, pp.eta, pp.q, XOF(b"Z" + seed_Z, pp.q))
    y = matvec(H_from_seed(pp, seed_H), vec(Z), pp.q)
    return (seed_H, y), Z


def _com(salt, i, tag, seed, payload):
    return hashlib.shake_256(salt + i.to_bytes(4, "little") + tag + seed + payload).digest(DIG)


def _alphas(pp, h0):
    return XOF(b"alpha" + h0, pp.q).vector(pp.rounds)


def _bits(pp, h1):
    stream = hashlib.shake_256(b"bits" + h1).digest((pp.rounds + 7) // 8)
    return [(stream[i // 8] >> (i % 8)) & 1 for i in range(pp.rounds)]


def _mask(pp, seed_B, seed_R):
    B = sample_isometry(pp.eta, pp.q, XOF(b"B" + seed_B, pp.q))
    Rp = XOF(b"R" + seed_R, pp.q).matrix(pp.m, pp.n)
    return B, Rp


def sign(pp, pk, Z, msg: bytes, rng=os.urandom):
    seed_H, y = pk
    q = pp.q
    H = H_from_seed(pp, seed_H)
    salt = rng(2 * SEED)
    st, coms = [], []
    for i in range(pp.rounds):
        seed_B, seed_R = rng(SEED), rng(SEED)
        B, Rp = _mask(pp, seed_B, seed_R)
        Binv = isometry_inverse(B, pp.eta, pp.eta_inv, q)
        R = matmul(Rp, Binv, q)
        Zp = matmul(Z, B, q)
        c1 = _com(salt, i, b"1", seed_B, pp.encv(matvec(H, vec(R), q)))
        c2 = _com(salt, i, b"2", seed_R, pp.enc(Zp))
        st.append((seed_B, seed_R, Rp, Zp))
        coms.append((c1, c2))
    pkb = seed_H + pp.encv(y)
    h0 = hashlib.shake_256(b"h0" + salt + pkb + msg + b"".join(a + b for a, b in coms)).digest(DIG)
    alphas = _alphas(pp, h0)
    Ws = [mat_add(Rp, mat_scale(a, Zp, q), q) for a, (_, _, Rp, Zp) in zip(alphas, st)]
    h1 = hashlib.shake_256(b"h1" + h0 + b"".join(pp.enc(W) for W in Ws)).digest(DIG)
    bits = _bits(pp, h1)
    resp = []
    for i, b in enumerate(bits):
        seed_B, seed_R, Rp, Zp = st[i]
        if b == 0:
            resp.append(seed_B + pp.enc(Ws[i]) + coms[i][1])
        else:
            resp.append(seed_R + pp.enc(Zp) + coms[i][0])
    return salt + h0 + h1 + b"".join(resp)


def verify(pp, pk, msg: bytes, sig: bytes) -> bool:
    seed_H, y = pk
    q, m, n = pp.q, pp.m, pp.n
    H = H_from_seed(pp, seed_H)
    msz = m * n * pp.ebytes
    rsz = SEED + msz + DIG
    if len(sig) != 2 * SEED + 2 * DIG + pp.rounds * rsz:
        return False
    salt, h0, h1 = sig[:2 * SEED], sig[2 * SEED:2 * SEED + DIG], sig[2 * SEED + DIG:2 * SEED + 2 * DIG]
    body = sig[2 * SEED + 2 * DIG:]
    alphas, bits = _alphas(pp, h0), _bits(pp, h1)
    coms, Ws = [], []
    try:
        for i in range(pp.rounds):
            chunk = body[i * rsz:(i + 1) * rsz]
            seed, M, other = chunk[:SEED], pp.dec(chunk[SEED:SEED + msz], m, n), chunk[SEED + msz:]
            a = alphas[i]
            if bits[i] == 0:
                W = M
                B = sample_isometry(pp.eta, q, XOF(b"B" + seed, q))
                T = matmul(W, isometry_inverse(B, pp.eta, pp.eta_inv, q), q)
                s = [(u - a * v) % q for u, v in zip(matvec(H, vec(T), q), y)]
                coms.append((_com(salt, i, b"1", seed, pp.encv(s)), other))
            else:
                Zp = M
                if not is_frame_with_gram(Zp, pp.G, pp.eta, q):
                    return False
                Rp = XOF(b"R" + seed, q).matrix(m, n)
                W = mat_add(Rp, mat_scale(a, Zp, q), q)
                coms.append((other, _com(salt, i, b"2", seed, pp.enc(Zp))))
            Ws.append(W)
    except ValueError:
        return False
    pkb = seed_H + pp.encv(y)
    if hashlib.shake_256(b"h0" + salt + pkb + msg + b"".join(a + b for a, b in coms)).digest(DIG) != h0:
        return False
    return hashlib.shake_256(b"h1" + h0 + b"".join(pp.enc(W) for W in Ws)).digest(DIG) == h1


def simulate_round(pp, pk, alpha, b, rng=os.urandom):
    """Honest-verifier simulator for one round: needs only the public key."""
    seed_H, y = pk
    q = pp.q
    H = H_from_seed(pp, seed_H)
    salt = rng(2 * SEED)
    if b == 0:
        seed_B = rng(SEED)
        W = XOF(b"W" + rng(SEED), q).matrix(pp.m, pp.n)
        B = sample_isometry(pp.eta, q, XOF(b"B" + seed_B, q))
        T = matmul(W, isometry_inverse(B, pp.eta, pp.eta_inv, q), q)
        s = [(u - alpha * v) % q for u, v in zip(matvec(H, vec(T), q), y)]
        return dict(c1=_com(salt, 0, b"1", seed_B, pp.encv(s)), c2=rng(DIG), W=W, seed_B=seed_B)
    seed_R = rng(SEED)
    Zp = sample_frame(pp.G, pp.eta, q, XOF(b"S" + rng(SEED), q))
    Rp = XOF(b"R" + seed_R, q).matrix(pp.m, pp.n)
    W = mat_add(Rp, mat_scale(alpha, Zp, q), q)
    return dict(c1=rng(DIG), c2=_com(salt, 0, b"2", seed_R, pp.enc(Zp)), W=W, seed_R=seed_R, Zp=Zp)
