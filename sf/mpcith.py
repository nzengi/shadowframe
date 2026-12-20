"""Shared-isometry proof of knowledge for the Frame Syndrome Problem (FSP)
and its Fiat-Shamir signature.

The isometry that carries a public-looking frame Z0 to the witness Z is split
multiplicatively into N factors, B = B_1 B_2 ... B_N, each expanded from the leaf
of a seed tree; all but one factor are opened.

One round (soundness error 1/q + 1/N - 1/(qN)):
  P: seeds sd_1..sd_N (tree),  (B_i, V_i) <- sd_i,  com_i = Com(sd_i),
     Z0 = Z (B_1...B_N)^{-1},  V = sum_i V_i B_{i+1}...B_N,  u = H vec(V).
     Sends Z0, com_1..com_N, u (inside a hash).
  V: kappa <- F_q
  P: s_0 = kappa Z0,  s_i = s_{i-1} B_i + V_i.   Sends a hash of s_1..s_N.
  V: alpha <- {1..N}
  P: opens all seeds except sd_alpha, sends s_alpha and com_alpha.
  V: checks Z0 in V_G, recomputes s_i for i != alpha, and checks
     H vec(s_N) - kappa y = u   together with both hashes.

For G = 0 in the split form with n = 2m, Z0 = A [I | S] with S skew-symmetric, so Z0
is sent as (A, S) and a chart bit: mn - M field elements instead of mn.
"""
import hashlib
import os

from .field import inverse, mat_add, mat_scale, matmul, matvec, vec
from .frames import XOF, hyperbolic, is_frame_with_gram, isometry_inverse, sample_isometry
from .protocol import DIG, SEED, H_from_seed, Params


class MPCParams(Params):
    def __init__(self, q, m, n, eta, G, r, rounds, N, name=""):
        super().__init__(q, m, n, eta, G, r, rounds, name)
        assert N >= 2 and N & (N - 1) == 0 and N <= 65536
        self.N, self.depth = N, N.bit_length() - 1
        self.compress = (n == 2 * m and eta == hyperbolic(n) and all(not g for row in G for g in row))
        M = m * (m + 1) // 2
        self.zsz = (1 + (m * n - M) * self.ebytes) if self.compress else m * n * self.ebytes
        self.msz = m * n * self.ebytes
        self.rsz = self.zsz + self.msz + self.depth * SEED + DIG

    # --- compact encoding of an isotropic frame -------------------------------------
    # Lagrangians of the split space form two families. Those of one family that are
    # transversal to {u = 0} are the row spaces of [I | S], S skew; the other family is
    # reached by the reflection sigma that swaps the coordinates u_1 and v_1.  So
    # Z = A [I | S] sigma^f with a chart bit f: one byte and mn - M field elements.
    def _swap(self, Z):
        m = self.m
        out = [list(r) for r in Z]
        for r in out:
            r[0], r[m] = r[m], r[0]
        return out

    def enc_frame(self, Z):
        if not self.compress:
            return self.enc(Z)
        m, q = self.m, self.q
        for f in (0, 1):
            Zc = self._swap(Z) if f else Z
            A = [row[:m] for row in Zc]
            try:
                S = matmul(inverse(A, q), [row[m:] for row in Zc], q)
            except ValueError:
                continue
            return bytes([f]) + self.enc(A) + self.encv([S[i][j] for i in range(m) for j in range(i + 1, m)])
        raise ValueError("frame in neither chart")

    def dec_frame(self, data):
        """Returns a frame in V_G or raises ValueError."""
        m, n, q, e = self.m, self.n, self.q, self.ebytes
        if not self.compress:
            Z = self.dec(data, m, n)
            if not is_frame_with_gram(Z, self.G, self.eta, q):
                raise ValueError("not in V_G")
            return Z
        f, data = data[0], data[1:]
        if f > 1:
            raise ValueError("bad chart")
        A = self.dec(data[:m * m * e], m, m)
        up = self.dec(data[m * m * e:], 1, m * (m - 1) // 2)[0]
        inverse(A, q)                                             # rank m, else ValueError
        S = [[0] * m for _ in range(m)]
        it = iter(up)
        for i in range(m):
            for j in range(i + 1, m):
                S[i][j] = next(it)
                S[j][i] = (-S[i][j]) % q
        Z = [ra + rp for ra, rp in zip(A, matmul(A, S, q))]
        return self._swap(Z) if f else Z


# --- seed tree (heap numbering: root 1, children 2i and 2i+1) ----------------------
def _children(salt, e, node, seed):
    d = hashlib.shake_256(b"tree" + salt + e.to_bytes(4, "little") + node.to_bytes(4, "little") + seed).digest(2 * SEED)
    return d[:SEED], d[SEED:]


def tree_leaves(pp, salt, e, root):
    level = [root]
    for depth in range(pp.depth):
        nxt = []
        for k, s in enumerate(level):
            nxt.extend(_children(salt, e, (1 << depth) + k, s))
        level = nxt
    return level


def tree_path(pp, salt, e, root, alpha):
    """Sibling seeds along the path to leaf alpha (0-based), top to bottom."""
    path, node, seed = [], 1, root
    for depth in range(pp.depth):
        left, right = _children(salt, e, node, seed)
        bit = (alpha >> (pp.depth - 1 - depth)) & 1
        path.append(left if bit else right)
        seed = right if bit else left
        node = 2 * node + bit
    return path


def tree_rebuild(pp, salt, e, path, alpha):
    """All leaf seeds except leaf alpha, as a list with None at position alpha."""
    out = [None] * pp.N
    node = 1
    for depth in range(pp.depth):
        bit = (alpha >> (pp.depth - 1 - depth)) & 1
        sib = 2 * node + (1 - bit)
        level, nodes = [path[depth]], [sib]                       # expand the sibling subtree
        for dd in range(depth + 1, pp.depth):
            nl, nn = [], []
            for s, nd in zip(level, nodes):
                a, b = _children(salt, e, nd, s)
                nl += [a, b]
                nn += [2 * nd, 2 * nd + 1]
            level, nodes = nl, nn
        for s, nd in zip(level, nodes):
            out[nd - pp.N] = s
        node = 2 * node + bit
    return out


def _party(pp, salt, seed):
    B = sample_isometry(pp.eta, pp.q, XOF(b"B" + salt + seed, pp.q))
    V = XOF(b"V" + salt + seed, pp.q).matrix(pp.m, pp.n)
    return B, V


def _com(salt, e, i, seed):
    return hashlib.shake_256(b"com" + salt + e.to_bytes(4, "little") + i.to_bytes(4, "little") + seed).digest(DIG)


def _kappas(pp, h0):
    return XOF(b"kappa" + h0, pp.q).vector(pp.rounds)


def _alphas(pp, h1):
    stream = hashlib.shake_256(b"alpha" + h1).digest(2 * pp.rounds)
    return [int.from_bytes(stream[2 * i:2 * i + 2], "little") & (pp.N - 1) for i in range(pp.rounds)]


def keygen(pp, rng=os.urandom):
    from .protocol import keygen as kg
    return kg(pp, rng)


def commit_round(pp, H, Z, salt, e, rng=os.urandom):
    """First message of one round. Returns the prover state."""
    q = pp.q
    while True:
        root = rng(SEED)
        seeds = tree_leaves(pp, salt, e, root)
        parties = [_party(pp, salt, s) for s in seeds]
        P = parties[0][0]
        V = parties[0][1]
        for B, Vi in parties[1:]:
            P = matmul(P, B, q)
            V = mat_add(matmul(V, B, q), Vi, q)
        Z0 = matmul(Z, isometry_inverse(P, pp.eta, pp.eta_inv, q), q)
        try:
            z0b = pp.enc_frame(Z0)
        except ValueError:                                        # in neither chart: fresh seeds
            continue
        coms = [_com(salt, e, i, s) for i, s in enumerate(seeds)]
        u = matvec(H, vec(V), q)
        return dict(root=root, seeds=seeds, parties=parties, Z0=Z0, z0b=z0b, coms=coms, u=u)


def chain(pp, st, kappa):
    q = pp.q
    s = mat_scale(kappa, st["Z0"], q)
    out = []
    for B, V in st["parties"]:
        s = mat_add(matmul(s, B, q), V, q)
        out.append(s)
    return out


def recompute_round(pp, H, y, salt, e, kappa, alpha, z0b, s_alpha, path, com_alpha):
    """Verifier's view of one round: (commitments, u, [s_1..s_N]). Raises ValueError."""
    q = pp.q
    Z0 = pp.dec_frame(z0b)
    seeds = tree_rebuild(pp, salt, e, path, alpha)
    coms, ss = [], []
    s = mat_scale(kappa, Z0, q)
    for i, sd in enumerate(seeds):
        if i == alpha:
            coms.append(com_alpha)
            s = s_alpha
        else:
            coms.append(_com(salt, e, i, sd))
            B, V = _party(pp, salt, sd)
            s = mat_add(matmul(s, B, q), V, q)
        ss.append(s)
    u = [(a - kappa * b) % q for a, b in zip(matvec(H, vec(ss[-1]), q), y)]
    return coms, u, ss


def _h0(pp, salt, pkb, msg, rounds):
    h = hashlib.shake_256(b"m0" + salt + pkb + msg)
    for z0b, coms, u in rounds:
        h.update(z0b + b"".join(coms) + pp.encv(u))
    return h.digest(DIG)


def _h1(pp, h0, chains):
    h = hashlib.shake_256(b"m1" + h0)
    for ss in chains:
        for s in ss:
            h.update(pp.enc(s))
    return h.digest(DIG)


def sign(pp, pk, Z, msg: bytes, rng=os.urandom):
    seed_H, y = pk
    H = H_from_seed(pp, seed_H)
    salt = rng(2 * SEED)
    sts = [commit_round(pp, H, Z, salt, e, rng) for e in range(pp.rounds)]
    pkb = seed_H + pp.encv(y)
    h0 = _h0(pp, salt, pkb, msg, [(st["z0b"], st["coms"], st["u"]) for st in sts])
    chains = [chain(pp, st, k) for st, k in zip(sts, _kappas(pp, h0))]
    h1 = _h1(pp, h0, chains)
    resp = []
    for e, (st, ss, a) in enumerate(zip(sts, chains, _alphas(pp, h1))):
        resp.append(st["z0b"] + pp.enc(ss[a]) + b"".join(tree_path(pp, salt, e, st["root"], a)) + st["coms"][a])
    return salt + h0 + h1 + b"".join(resp)


def verify(pp, pk, msg: bytes, sig: bytes) -> bool:
    seed_H, y = pk
    H = H_from_seed(pp, seed_H)
    if len(sig) != 2 * SEED + 2 * DIG + pp.rounds * pp.rsz:
        return False
    salt, h0, h1 = sig[:2 * SEED], sig[2 * SEED:2 * SEED + DIG], sig[2 * SEED + DIG:2 * SEED + 2 * DIG]
    body = sig[2 * SEED + 2 * DIG:]
    kappas, alphas = _kappas(pp, h0), _alphas(pp, h1)
    first, chains = [], []
    try:
        for e in range(pp.rounds):
            c = body[e * pp.rsz:(e + 1) * pp.rsz]
            z0b, c = c[:pp.zsz], c[pp.zsz:]
            s_alpha, c = pp.dec(c[:pp.msz], pp.m, pp.n), c[pp.msz:]
            path = [c[k * SEED:(k + 1) * SEED] for k in range(pp.depth)]
            com_alpha = c[pp.depth * SEED:]
            coms, u, ss = recompute_round(pp, H, y, salt, e, kappas[e], alphas[e], z0b, s_alpha, path, com_alpha)
            first.append((z0b, coms, u))
            chains.append(ss)
    except ValueError:
        return False
    pkb = seed_H + pp.encv(y)
    return _h0(pp, salt, pkb, msg, first) == h0 and _h1(pp, h0, chains) == h1


def real_round_view(pp, pk, Z, kappa, alpha, rng=os.urandom):
    """What an honest verifier sees in one round, for fixed challenges: (Z0, s_alpha)."""
    H = H_from_seed(pp, pk[0])
    st = commit_round(pp, H, Z, b"\0" * (2 * SEED), 0, rng)
    return st["Z0"], chain(pp, st, kappa)[alpha]


def simulate_round(pp, pk, kappa, alpha, rng=os.urandom):
    """Honest-verifier simulator for one round: uses only the public key.

    Z0 is uniform in V_G (with invertible left block when the compact encoding is on),
    the opened seeds are honest, s_alpha is uniform, and u is DEFINED by the
    verification equation.  Returns a transcript that recompute_round accepts.
    """
    from .frames import sample_frame
    seed_H, y = pk
    H = H_from_seed(pp, seed_H)
    salt, e = rng(2 * SEED), 0
    while True:
        Z0 = sample_frame(pp.G, pp.eta, pp.q, XOF(b"S" + rng(SEED), pp.q))
        try:
            z0b = pp.enc_frame(Z0)
            break
        except ValueError:
            continue
    root = rng(SEED)
    path = tree_path(pp, salt, e, root, alpha)
    s_alpha = XOF(b"W" + rng(SEED), pp.q).matrix(pp.m, pp.n)
    com_alpha = rng(DIG)
    coms, u, ss = recompute_round(pp, H, y, salt, e, kappa, alpha, z0b, s_alpha, path, com_alpha)
    return dict(salt=salt, z0b=z0b, Z0=Z0, s_alpha=s_alpha, path=path, com_alpha=com_alpha, coms=coms, u=u)
