"""E9 - a row-wise ("tensor-structured") syndrome makes FSP easy.

In protocols for the Permuted Kernel Problem a vector challenge is made possible by
giving every secret vector its own syndrome under ONE parity-check matrix.  The FSP
analogue is  H = I_m (x) Hbar :  Hbar z_i^T = y_i  for every row z_i of the frame.
Then z_i = c_i + t_i N with N a basis of K = ker Hbar (dimension k), and if K is
non-degenerate the Gram equations complete to a square:
      Gram(Z) = Gram(C_perp) + T' Gamma T'^T ,      Gamma = N eta N^T ,
where C_perp is the component of C orthogonal to K.  A solution is found by sampling
k rows of T' with a prescribed Gram matrix in the k-dimensional space (K, Gamma) and
solving linear equations for the others.  No search is involved.
"""
import itertools, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import inverse, mat_add, mat_scale, matmul, matvec, rank, solve_affine, transpose
from sf.frames import XOF, gram, hyperbolic, sample_frame, zero


def attack(q, m, n, eta, G, Hbar, Y, xof):
    """Y[i] = Hbar z_i^T.  Returns a frame Z' in V_G with the same row syndromes."""
    c0, N = solve_affine(Hbar, Y[0], q)
    C = [c0] + [solve_affine(Hbar, Y[i], q)[0] for i in range(1, m)]
    k = len(N)
    Gam = matmul(matmul(N, eta, q), transpose(N), q)
    Gi = inverse(Gam, q)                                          # K non-degenerate
    L = matmul(matmul(C, eta, q), transpose(N), q)                # m x k
    Cp = mat_add(C, matmul(mat_scale(q - 1, matmul(L, Gi, q), q), N, q), q)
    assert matmul(matmul(Cp, eta, q), transpose(N), q) == [[0] * k for _ in range(m)]
    G2 = mat_add(G, mat_scale(q - 1, gram(Cp, eta, q), q), q)     # target Gram of T'
    assert rank(G2, q) <= k
    for I in itertools.combinations(range(m), k):
        sub = [[G2[a][b] for b in I] for a in I]
        if rank(sub, q) == k:
            break
    else:
        raise ValueError("degenerate instance")
    TI = sample_frame(sub, Gam, q, xof)                           # k rows, Gram = sub
    Minv = inverse(matmul(Gam, transpose(TI), q), q)              # t Gam TI^T = G2[i][I]
    T = [matvec(transpose(Minv), [G2[i][b] for b in I], q) for i in range(m)]
    return mat_add(Cp, matmul(T, N, q), q)


if __name__ == "__main__":
    for q, m, n, k in ((31, 5, 10, 3), (251, 9, 18, 5), (251, 10, 20, 6)):
        eta, G = hyperbolic(n), zero(m)
        ok = 0
        t0 = time.time()
        trials = 5
        for s in range(trials):
            x = XOF(b"e9-%d-%d-%d" % (q, m, s), q)
            Z = sample_frame(G, eta, q, x)
            Hbar = x.matrix(n - k, n)
            Y = [matvec(Hbar, z, q) for z in Z]
            Z2 = attack(q, m, n, eta, G, Hbar, Y, x)
            good = (rank(Z2, q) == m and gram(Z2, eta, q) == G
                    and all(matvec(Hbar, z, q) == yv for z, yv in zip(Z2, Y)))
            ok += good
        print(f"q={q} m={m} n={n}, row syndromes of length {n-k} (D = mk = {m*k}, M = {m*(m+1)//2}): "
              f"{ok}/{trials} instances solved, {(time.time()-t0)/trials:.2f}s each")
        assert ok == trials
    print("row-wise syndromes are solved by completing the square  OK")
