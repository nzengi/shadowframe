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
