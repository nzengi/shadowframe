"""E2 - the MQ -> FSP reduction, checked exhaustively.
MQ: p_i(t) = t^T S_i t + l_i.t + c_i, i=1..m, t in F_q^d.
FSP: n = 2(d+1+m), split form, G = 0, rows z_i(t) = (t, 1, e_i | S_i t + l_i, c_i, 0).
Claim: Gram(Z(t))_{ij} = p_i(t) + p_j(t), Z(t) has full rank; so Gram = 0 <=> p(t) = 0.
"""
import itertools, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sf.field import rank
from sf.frames import gram, hyperbolic
rnd = random.Random(7)
tot = sols = 0
for q, m, d in ((3, 2, 3), (5, 3, 2), (7, 2, 2), (5, 4, 3)):
    for _ in range(20):
        S = [[[rnd.randrange(q) for _ in range(d)] for _ in range(d)] for _ in range(m)]
        l = [[rnd.randrange(q) for _ in range(d)] for _ in range(m)]
        c = [rnd.randrange(q) for _ in range(m)]
        n = 2 * (d + 1 + m); eta = hyperbolic(n)
        for t in itertools.product(range(q), repeat=d):
            p = [(sum(t[a] * S[i][a][b] * t[b] for a in range(d) for b in range(d))
                  + sum(l[i][a] * t[a] for a in range(d)) + c[i]) % q for i in range(m)]
            Z = [list(t) + [1] + [int(i == k) for k in range(m)]
                 + [(sum(S[i][a][b] * t[b] for b in range(d)) + l[i][a]) % q for a in range(d)] + [c[i]] + [0] * m
                 for i in range(m)]
            G = gram(Z, eta, q)
            assert rank(Z, q) == m
            assert all(G[i][j] == (p[i] + p[j]) % q for i in range(m) for j in range(m))
            assert (all(x == 0 for r in G for x in r)) == (all(x == 0 for x in p))
            tot += 1; sols += all(x == 0 for x in p)
print(f"MQ -> FSP reduction verified on {tot} points ({sols} MQ solutions <-> isotropic frames)  OK")

# Compact version (n = 2m): add d+1 rows w_k(t) = (0, 0 | e_k, -tau_k 1_m), tau = (t, 1).
# They are affine in t, isotropic, orthogonal to each other and to every z_i(t), so
# Z'(t) = [Z(t); W(t)] has m' = m + d + 1 rows in F^{2m'}: a Lagrangian frame iff p(t) = 0.
tot = sols = 0
for q, m, d in ((3, 2, 3), (5, 3, 2), (7, 2, 2), (5, 4, 3)):
    for _ in range(20):
        S = [[[rnd.randrange(q) for _ in range(d)] for _ in range(d)] for _ in range(m)]
        l = [[rnd.randrange(q) for _ in range(d)] for _ in range(m)]
        c = [rnd.randrange(q) for _ in range(m)]
        h = d + 1 + m; n = 2 * h; eta = hyperbolic(n)
        for t in itertools.product(range(q), repeat=d):
            tau = list(t) + [1]
            p = [(sum(t[a] * S[i][a][b] * t[b] for a in range(d) for b in range(d))
                  + sum(l[i][a] * t[a] for a in range(d)) + c[i]) % q for i in range(m)]
            Z = [tau + [int(i == k) for k in range(m)]
                 + [(sum(S[i][a][b] * t[b] for b in range(d)) + l[i][a]) % q for a in range(d)] + [c[i]] + [0] * m
                 for i in range(m)]
            W = [[0] * h + [int(a == k) for a in range(d + 1)] + [(-tau[k]) % q] * m for k in range(d + 1)]
            Zc = Z + W
            G = gram(Zc, eta, q)
            assert len(Zc) == h and rank(Zc, q) == h
            assert all(G[i][j] == (p[i] + p[j]) % q for i in range(m) for j in range(m))
            assert all(G[i][j] == 0 for i in range(h) for j in range(m, h))
            assert (all(x == 0 for r in G for x in r)) == (all(x == 0 for x in p))
            tot += 1; sols += all(x == 0 for x in p)
print(f"compact reduction (n = 2m) verified on {tot} points ({sols} MQ solutions <-> Lagrangian frames)  OK")
