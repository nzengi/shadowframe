"""Dense linear algebra over a prime field F_q (q odd prime), pure Python.

Matrices are lists of rows; vectors are lists. Everything is reduced mod q.
This is reference code for a proof of concept: it is NOT constant time.
"""


def matmul(A, B, q):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) % q for col in Bt] for row in A]


def transpose(A):
    return [list(r) for r in zip(*A)]


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def mat_add(A, B, q):
    return [[(a + b) % q for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_scale(c, A, q):
    return [[(c * a) % q for a in r] for r in A]


def vec(A):
    """Row-major flattening."""
    return [a for r in A for a in r]


def unvec(v, m, n):
    return [list(v[i * n:(i + 1) * n]) for i in range(m)]


def matvec(A, v, q):
    return [sum(a * b for a, b in zip(row, v)) % q for row in A]


def rref(A, q, ncols=None):
    """Reduced row echelon form. Returns (R, pivot_columns).

    Only the first `ncols` columns are eligible as pivots (default: all), which
    lets the caller reduce an augmented matrix.
    """
    R = [list(r) for r in A]
    if not R:
        return R, []
    nc = len(R[0]) if ncols is None else ncols
    piv = []
    row = 0
    for c in range(nc):
        p = next((i for i in range(row, len(R)) if R[i][c] % q), None)
        if p is None:
            continue
        R[row], R[p] = R[p], R[row]
        iv = pow(R[row][c], -1, q)
        R[row] = [(x * iv) % q for x in R[row]]
        for i in range(len(R)):
            if i != row and R[i][c]:
                f = R[i][c]
                Rr = R[row]
                R[i] = [(x - f * y) % q for x, y in zip(R[i], Rr)]
        piv.append(c)
        row += 1
        if row == len(R):
            break
    return R, piv


def rank(A, q):
    return len(rref(A, q)[1])


def solve_affine(A, b, q, nvars=None):
    """Solve A x = b. Returns (x0, N) with N a basis of ker A, or None."""
    if not A:
        n = nvars
        return [0] * n, identity(n)
    n = len(A[0])
    aug = [list(r) + [bi % q] for r, bi in zip(A, b)]
    R, piv = rref(aug, q, ncols=n)
    for r in R[len(piv):]:
        if r[n] % q:
            return None
    x0 = [0] * n
    for i, c in enumerate(piv):
        x0[c] = R[i][n]
    free = [c for c in range(n) if c not in set(piv)]
    N = []
    for f in free:
        v = [0] * n
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = (-R[i][f]) % q
        N.append(v)
    return x0, N


def inverse(A, q):
    n = len(A)
    aug = [list(r) + e for r, e in zip(A, identity(n))]
    R, piv = rref(aug, q, ncols=n)
    if len(piv) != n:
        raise ValueError("singular matrix")
    return [r[n:] for r in R]
