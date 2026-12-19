"""Frames in a quadratic space (F_q^n, eta) and their Gram shadows.

A *frame* is a full-row-rank Z in F_q^{m x n}. Its Gram matrix is
Gram(Z) = Z eta Z^T  (the finite-field analogue of the 2T constraint triplet
(X.X, X.P, P.P) when m = 2).  The isometry group O(n, eta) acts on the right
and preserves Gram; by Witt's theorem it is transitive on the frames with a
given Gram matrix.
"""
import hashlib

from .field import identity, matmul, rank, solve_affine, transpose


class XOF:
    """Deterministic stream of uniform elements of F_q from a seed (SHAKE-256)."""

    def __init__(self, seed: bytes, q: int):
        assert 2 < q < 65536
        self.seed, self.q = seed, q
        self.nbytes = 1 if q <= 256 else 2
        self.bound = (256 ** self.nbytes // q) * q
        self.ctr, self.buf, self.pos = 0, b"", 0

    def _refill(self):
        self.buf = hashlib.shake_256(self.seed + self.ctr.to_bytes(8, "little")).digest(4096)
        self.ctr += 1
        self.pos = 0

    def elem(self) -> int:
        while True:
            if self.pos + self.nbytes > len(self.buf):
                self._refill()
            v = int.from_bytes(self.buf[self.pos:self.pos + self.nbytes], "little")
            self.pos += self.nbytes
            if v < self.bound:
                return v % self.q

    def vector(self, n):
        return [self.elem() for _ in range(n)]

    def matrix(self, m, n):
        return [self.vector(n) for _ in range(m)]


def hyperbolic(n):
    """eta = [[0, I], [I, 0]] : the split form of Witt index n/2."""
    assert n % 2 == 0
    h = n // 2
    return [[1 if (j == i + h or i == j + h) else 0 for j in range(n)] for i in range(n)]


def bil(x, y, eta, q):
    return sum(xi * sum(e * yj for e, yj in zip(row, y)) for xi, row in zip(x, eta)) % q


def gram(Z, eta, q):
    return matmul(matmul(Z, eta, q), transpose(Z), q)


def sample_frame(G, eta, q, xof, max_tries=100000):
    """Uniform full-rank frame Z with Z eta Z^T = G, drawn row by row.

    Row i is uniform in the affine space {x : x eta z_j^T = G[i][j], j < i},
    and is accepted iff x eta x^T = G[i][i] and x is independent of the earlier
    rows.  By Witt's theorem the number of completions of a partial frame
    depends only on its Gram matrix, so the result is exactly uniform.
    """
    m, n = len(G), len(eta)
    Z = []
    for i in range(m):
        A = matmul(Z, eta, q) if Z else []
        sol = solve_affine(A, [G[i][j] for j in range(i)], q, nvars=n)
        if sol is None:
            raise ValueError("Gram matrix not representable")
        x0, N = sol
        for _ in range(max_tries):
            x = list(x0)
            for v in N:
                c = xof.elem()
                if c:
                    x = [(a + c * b) % q for a, b in zip(x, v)]
            if bil(x, x, eta, q) != G[i][i] % q:
                continue
            if rank(Z + [x], q) != i + 1:
                continue
            Z.append(x)
            break
        else:
            raise ValueError("Gram matrix not representable (row %d)" % i)
    return Z


def sample_isometry(eta, q, xof):
    """Uniform B in O(n, eta) = {B : B eta B^T = eta}."""
    return sample_frame(eta, eta, q, xof)


def isometry_inverse(B, eta, eta_inv, q):
    """B^{-1} = eta B^T eta^{-1} for B in O(n, eta)."""
    return matmul(matmul(eta, transpose(B), q), eta_inv, q)


def is_frame_with_gram(Z, G, eta, q):
    return rank(Z, q) == len(Z) and gram(Z, eta, q) == [[g % q for g in r] for r in G]


def zero(m):
    return [[0] * m for _ in range(m)]


__all__ = ["XOF", "hyperbolic", "bil", "gram", "sample_frame", "sample_isometry",
           "isometry_inverse", "is_frame_with_gram", "zero", "identity"]
