"""E8 - parameters and sizes for the shared-isometry signature, and the attack
estimates of E5 extended by the Lagrangian guess of E7.

Signature (isotropic, split form, n = 2m, D = M), tau rounds, N parties:
    64 + 32 + tau * ( 1 + ceil((mn - M) b / 8)      Z0, compact
                        + ceil(mn b / 8)             s_alpha
                        + 16 log2 N + 32 )           seed path, com_alpha       bytes,
with b = ceil(log2 q).  Five-pass Fiat-Shamir: the forger of Kales and Zaverucha
guesses kappa in tau* rounds and alpha in the others, so tau must satisfy
    min_{tau*}  1 / Pr[Bin(tau, 1/q) >= tau*]  +  N^(tau - tau*)   >=  2^lambda.
All attack figures are ESTIMATES (log2 field multiplications) for a new problem.
"""
import math
from e5_estimator import mq_cost, direct_cost, rowfix_cost, kz_rounds


def lagrangian_cost(m, q):
    """guess a j-dim isotropic subspace of U cap T (q^(jm - j(j+1)/2) candidates): jm linear
    equations; E7: the M quadrics then behave as semi-regular in D - jm unknowns."""
    M = D = m * (m + 1) // 2
    best, arg = float("inf"), 0
    for j in range(0, m + 1):
        v = D - j * m
        c = (j * m - j * (j + 1) // 2) * math.log2(q) + (mq_cost(M, v, q) if v > 0 else 3 * math.log2(D))
        if c < best: best, arg = c, j
    return best, arg


def rounds_5pass(q, N, lam=128):
    tau = 1
    while True:
        pm = [math.comb(tau, k) * (1 / q) ** k * (1 - 1 / q) ** (tau - k) for k in range(tau + 1)]
        tail, best = 0.0, float("inf")
        for ts in range(tau, -1, -1):
            tail += pm[ts]
            if tail > 0:
                best = min(best, math.log2(1 / tail + float(N) ** (tau - ts)))
        if best >= lam: return tau
        tau += 1


def sig_shared(m, n, q, N, tau):
    b = math.ceil(math.log2(q)); M = m * (m + 1) // 2
    return 96 + tau * (1 + math.ceil((m * n - M) * b / 8) + math.ceil(m * n * b / 8) + 16 * int(math.log2(N)) + 32)


def sig_v2(m, n, q, tau):
    return 96 + tau * (48 + math.ceil(m * n * math.ceil(math.log2(q)) / 8))


def security(m, q):
    n = 2 * m
    d = direct_cost(m, q); rf, _ = rowfix_cost(m, n, q); lg, j = lagrangian_cost(m, q)
    return d, rf, lg, j


if __name__ == "__main__":
    print("attack estimates with the Lagrangian guess (n = 2m, G = 0):")
    print("  q    m   n    direct  row-fixing  Lagrangian(j)   min")
    for q, m in ((7, 12), (13, 11), (31, 10), (127, 9), (251, 9)):
        d, rf, lg, j = security(m, q)
        print(f"{q:4d}  {m:3d} {2*m:3d}   {d:6.1f}   {rf:6.1f}     {lg:6.1f} ({j})   {min(d, rf, lg):6.1f}")

    print("\nshared-isometry signature: smallest size with all estimates >= 128")
    print("   q    N    m   n   M   min-attack  tau   |sig| B   v2 |sig| B   ratio")
    rows = []
    for q in (31, 127, 251, 509, 1021, 4093, 65521):
        mm = next(m for m in range(4, 30) if min(security(m, q)[:3]) >= 128)
        sec = min(security(mm, q)[:3])
        for N in (32, 256, 4096):
            tau = rounds_5pass(q, N)
            s = sig_shared(mm, 2 * mm, q, N, tau)
            old = sig_v2(mm, 2 * mm, q, kz_rounds(q))
            rows.append((s, q, N, mm, tau, sec, old))
            print(f"{q:6d} {N:5d} {mm:3d} {2*mm:3d} {mm*(mm+1)//2:3d}    {sec:6.1f}   {tau:4d}   {s:7d}   {old:9d}   {old/s:5.2f}")
    s, q, N, mm, tau, sec, old = min(r for r in rows if r[2] <= 256)
    print(f"\nbest with N <= 256: q={q} N={N} m={mm} n={2*mm} tau={tau}: {s} B")
    s, q, N, mm, tau, sec, old = min(rows)
    print(f"best overall      : q={q} N={N} m={mm} n={2*mm} tau={tau}: {s} B")
