"""E5 - attack-cost estimates and signature sizes for FSP in the 2T regime (m <= n/2, D = M).

All figures are log2 of field multiplications under stated heuristics. They are
ESTIMATES for a new problem and are meant to be attacked, not trusted.
"""
import math
from functools import lru_cache

def dreg(M, v):
    """index of the first non-positive coefficient of (1-z^2)^M / (1-z)^v."""
    N = 4 * (M + v) + 10
    num = [0] * (N + 1)
    for k in range(min(M, N // 2) + 1):
        num[2 * k] = (-1) ** k * math.comb(M, k)
    for d in range(N + 1):
        c = sum(num[j] * math.comb(v - 1 + d - j, d - j) for j in range(d + 1)) if v > 0 else num[d]
        if c <= 0:
            return d
    return N

@lru_cache(None)
def mq_cost(M, v, q):
    """hybrid XL/Wiedemann on a semi-regular system of M quadrics in v unknowns over F_q."""
    if v <= 0: return 0.0
    best = v * math.log2(q)
    for g in range(v):
        w = v - g
        if M <= w: continue
        d = dreg(M, w)
        c = g * math.log2(q) + math.log2(3) + 2 * math.log2(math.comb(w + d, d)) + math.log2(math.comb(w + 2, 2))
        best = min(best, c)
    return best

def direct_cost(m, q, extra=0):
    M = m * (m + 1) // 2
    # square system (D = M): guess at least one variable to make it overdetermined
    return mq_cost(M, M, q)

def rowfix_cost(m, n, q):
    """fix k rows; each fixed row gives n + (m-k) linear equations on the D unknowns."""
    M = D = m * (m + 1) // 2
    best, arg = float("inf"), None
    for k in range(1, m + 1):
        guess = min(k * n - k * (k + 1) // 2, D) * math.log2(q)
        v = D - k * n - k * (m - k)
        rest = mq_cost((m - k) * (m - k + 1) // 2, v, q) if v > 0 else 3 * math.log2(max(D, 2))
        if guess + rest < best: best, arg = guess + rest, k
    return best, arg

def kz_rounds(q, lam=128):
    """rounds needed against the Kales-Zaverucha attack on 5-pass Fiat-Shamir."""
    tau = lam
    while True:
        best = float("inf")
        tail = 0.0
        pm = [math.comb(tau, k) * (1 / q) ** k * (1 - 1 / q) ** (tau - k) for k in range(tau + 1)]
        for ts in range(tau, -1, -1):
            tail += pm[ts]
            if tail > 0: best = min(best, 1 / tail + 2.0 ** (tau - ts))
        if math.log2(best) >= lam: return tau
        tau += 1

def sig_bytes(m, n, q, tau):
    elem_bits = math.ceil(math.log2(q))
    return 32 + 64 + tau * (16 + 32 + math.ceil(m * n * elem_bits / 8))

def row(m, n, q, lam=128):
    M = m * (m + 1) // 2
    d = direct_cost(m, q); rf, k = rowfix_cost(m, n, q); ex = M * math.log2(q)
    tau = kz_rounds(q, lam)
    return dict(m=m, n=n, q=q, M=M, direct=d, rowfix=rf, k=k, exh=ex, sec=min(d, rf, ex), tau=tau,
                sig=sig_bytes(m, n, q, tau), pk=16 + math.ceil((m * n - M) * math.ceil(math.log2(q)) / 8))

if __name__ == "__main__":
    print("sanity: dreg(M,M) = M+1 :", all(dreg(M, M) == M + 1 for M in range(2, 30)))
    for q in (7, 31, 127, 251): print(f"  Kales-Zaverucha rounds for 128 bits, q={q}: {kz_rounds(q)}")
    print("\nsmallest signatures with min(attack) >= 128 bits, 2T regime n >= 2m:")
    print(" q    m   n   M=D  direct rowfix(k) exhaust  rounds  |sig| B  |pk| B")
    for q in (7, 13, 31, 127, 251):
        best = None
        for m in range(4, 26):
            for n in range(2 * m, 2 * m + 40):
                e = row(m, n, q)
                if e["sec"] >= 128 and (best is None or e["sig"] < best["sig"]): best = e
        e = best
        print(f"{e['q']:3d}  {e['m']:3d} {e['n']:3d}  {e['M']:4d}  {e['direct']:6.1f} {e['rowfix']:6.1f}({e['k']}) {e['exh']:7.1f}"
              f"  {e['tau']:5d}  {e['sig']:7d}  {e['pk']:5d}")
    print("\nfixed illustrative sets:")
    for (m, n, q) in ((10, 20, 31), (11, 22, 31), (12, 24, 31), (10, 26, 31), (9, 18, 251), (10, 20, 251)):
        e = row(m, n, q)
        print(f"  m={m} n={n} q={q}: direct {e['direct']:.1f}, rowfix {e['rowfix']:.1f} (k={e['k']}), exhaustive {e['exh']:.1f},"
              f" rounds {e['tau']}, sig {e['sig']} B, pk {e['pk']} B")
