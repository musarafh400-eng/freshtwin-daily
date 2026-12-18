"""Daily price-and-lot model with random demand, within-period deterioration, display effect and all-units discounts.

Time unit: one period of length L (one day in the application).  Demand rate eps*D(p)*exp(k t) + beta*I(t); stock
deteriorates at rate lam; unmet demand is lost; stock left at L is removed with net value v.  The lot is
S = D(p) * Stil(L) * z, where z is the stocking factor.  Expectations over eps are sample averages over the support
points `eps` with weights `w` (an empirical distribution or a quadrature of a parametric one), so every result is exact
for that distribution.
"""
from dataclasses import dataclass, field, replace
import hashlib, weakref
import numpy as np

# ----------------------------------------------------------------------------------------------- elementary functions
def phi(a, x):
    """(e^{a x} - 1)/a, with the limit x as a -> 0."""
    a = np.asarray(a, float); x = np.asarray(x, float)
    small = np.abs(a * x) < 1e-8
    return np.where(small, x * (1 + a * x / 2), np.expm1(a * x) / np.where(small, 1.0, a))


def Mt(a, x):
    """int_0^x t e^{a t} dt = (e^{a x}(a x - 1) + 1)/a^2, with the limit x^2/2 as a -> 0."""
    a = np.asarray(a, float); x = np.asarray(x, float)
    small = np.abs(a * x) < 1e-5
    aa = np.where(small, 1.0, a)
    exact = (np.exp(aa * x) * (aa * x - 1) + 1) / aa ** 2
    series = x ** 2 / 2 + a * x ** 3 / 3 + a ** 2 * x ** 4 / 8
    return np.where(small, series, exact)


@dataclass
class SP:
    form: str = 'lin'                 # 'lin': D = a - b p ; 'iso': D = a p^-r
    a: float = 300.0
    b: float = 10.0
    r: float = 2.5
    k: float = -0.1                   # lot-age effect (per period)
    lam: float = 0.1                  # deterioration rate (per period)
    beta: float = 0.05                # display effect (per period)
    h0: float = 0.2                   # physical holding cost per unit and period
    i: float = 0.0005                 # capital charge per period (fraction of the purchase price)
    f: float = 0.1                    # increase of the holding cost rate with time in stock
    C4: float = 1.0                   # goodwill cost per lost unit
    v: float = 2.0                    # net value of a unit left at L
    K: float = 50.0                   # ordering cost per period
    L: float = 1.0                    # period length = saleable life
    breaks: tuple = (0.0, 120.0, 160.0, np.inf)
    costs: tuple = (10.0, 9.5, 9.0)
    plo: float = 12.0
    phi_: float = 28.0                # upper price limit p-bar
    Smax: float = np.inf
    eps: np.ndarray = field(default_factory=lambda: np.ones(1))
    w: np.ndarray = None

    @property
    def om(self): return self.lam + self.beta

    @property
    def s(self): return float(phi(self.k + self.om, self.L))       # Stil(L): lot per unit D(p) that lasts L when eps = 1

    def weights(self):
        return np.full(len(self.eps), 1.0 / len(self.eps)) if self.w is None else np.asarray(self.w, float)

    # demand and its inverse
    def D(self, p):
        p = np.asarray(p, float)
        return np.maximum(self.a - self.b * p, 0.0) if self.form == 'lin' else self.a * p ** (-self.r)

    def Dinv(self, y):
        """price at which D = y; for the linear form D^{-1}(y) = 0 for y >= a and a/b for y <= 0."""
        y = np.asarray(y, float)
        if self.form == 'lin':
            return np.clip((self.a - y) / self.b, 0.0, self.a / self.b)
        with np.errstate(divide='ignore'):
            return np.where(y > 0, (self.a / np.maximum(y, 1e-300)) ** (1 / self.r), np.inf)


# ------------------------------------------------------------------------------------------------ per-unit quantities
def Stil(P, t): return phi(P.k + P.om, t)


_GL = np.polynomial.legendre.leggauss(40)


def _quad(P, x, power):
    """int_0^x t^power e^{-om t} Stil(t) dt by Gauss-Legendre (used only when k + om is close to 0)."""
    x = np.asarray(x, float); u, w = _GL
    t = 0.5 * x[..., None] * (u + 1)
    return 0.5 * x * np.sum(w * t ** power * np.exp(-P.om * t) * Stil(P, t), axis=-1)


def Jf(P, x):
    """int_0^x e^{-om t} Stil(t) dt."""
    if abs(P.k + P.om) < 1e-6: return _quad(P, x, 0)
    return (phi(P.k, x) - phi(-P.om, x)) / (P.k + P.om)


def Mf(P, x):
    """int_0^x t e^{-om t} Stil(t) dt."""
    if abs(P.k + P.om) < 1e-6: return _quad(P, x, 1)
    return (Mt(P.k, x) - Mt(-P.om, x)) / (P.k + P.om)


def tau(P, z, eps):
    """stock-out time: Stil(tau) = (z/eps) Stil(L); +inf if stock never runs out."""
    g = P.k + P.om; y = z * P.s / np.maximum(eps, 1e-300)
    arg = 1 + g * y
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / g, np.inf) if abs(g) > 1e-12 else y
    return np.where(eps > 0, t, np.inf)


def per_unit(P, z, eps=None):
    """per-unit-of-D(p) quantities for stocking factor z and each shock in eps:
    I  = int_0^taubar I dt / D ;  M = int_0^taubar t I dt / D ;  R = leftover ; N = lost ; S = sold ; tb = taubar."""
    eps = P.eps if eps is None else np.asarray(eps, float)
    s, L, om, k = P.s, P.L, P.om, P.k
    tb = np.minimum(tau(P, z, eps), L)
    I = z * s * phi(-om, tb) - eps * Jf(P, tb)
    M = z * s * Mt(-om, tb) - eps * Mf(P, tb)
    R = np.exp(-om * L) * s * np.maximum(z - eps, 0.0)
    N = eps * (phi(k, L) - phi(k, tb))
    S = z * s - P.lam * I - R
    return dict(I=I, M=M, R=R, N=N, S=S, tb=tb)


_CACHE = {}
_FP = {}


def _fingerprint(a):
    """content hash of a shock or weight array, remembered per array object (an id alone can be reused after the
    array is freed, so the cache is keyed by content)."""
    if a is None: return None
    hit = _FP.get(id(a))
    if hit is not None and hit[0]() is a: return hit[1]
    v = hashlib.sha1(np.ascontiguousarray(a, dtype=float).tobytes()).hexdigest()
    try:
        _FP[id(a)] = (weakref.ref(a), v)
    except TypeError:                                  # objects without weak references (e.g. lists): no memo
        pass
    return v


def moments(P, z):
    """expectations over the shock distribution (cached: they depend on z and on k, lam, beta, L and the shocks only,
    not on prices, costs or breaks)."""
    key = (float(z), P.k, P.lam, P.beta, P.L, _fingerprint(P.eps), _fingerprint(P.w))
    m = _CACHE.get(key)
    if m is None:
        q = per_unit(P, z); w = P.weights()
        m = {kk: float(w @ q[kk]) for kk in ('I', 'M', 'R', 'N', 'S')} | dict(Pso=float(w @ (q['tb'] < P.L)))
        if len(_CACHE) > 150000: _CACHE.clear()
        _CACHE[key] = m
    return m


def AB(P, z, j):
    """A(z) = expected sales per unit D(p);  B_j(z) = expected cost per unit D(p);  kappa(z) = s z + i E[I]."""
    m = moments(P, z); c = P.costs[j]
    kap = P.s * z + P.i * m['I']
    B = c * kap + P.h0 * m['I'] + P.f * m['M'] + P.C4 * m['N'] - P.v * m['R']
    return m['S'], B, kap, m


def AB_split(P, z, j):
    """B_j = Bup + Bdn with Bup non-decreasing and Bdn non-increasing in z (for the certificate)."""
    m = moments(P, z); c = P.costs[j]; vp, vm = max(P.v, 0.0), max(-P.v, 0.0)
    Bup = c * (P.s * z + P.i * m['I']) + P.h0 * m['I'] + P.f * m['M'] + vm * m['R']
    Bdn = P.C4 * m['N'] - vp * m['R']
    return m['S'], Bup, Bdn


def profit(P, p, z, j):
    A, B, _, _ = AB(P, z, j)
    return float(P.D(p) * (p * A - B) - P.K)


def bracket_of(P, lot):
    qb = np.asarray(P.breaks[1:-1]); return int(np.searchsorted(qb, lot, side='right'))


def profit_true(P, p, z):
    """profit with the purchase cost of the bracket that the lot actually falls in."""
    lot = float(P.D(p) * P.s * z); return profit(P, p, z, bracket_of(P, lot)), lot


# ---------------------------------------------------------------------------------------------- Proposition 1 (price)
def price_stat(P, A, B):
    """unconstrained maximiser of D(p)(pA - B) (A > 0)."""
    if P.form == 'lin':
        return 0.5 * (P.a / P.b + B / A)
    return P.r * B / ((P.r - 1) * A) if B > 0 else -np.inf    # B <= 0: decreasing in p


def best_price(P, A, B, lo, hi):
    """maximiser of the unimodal (or monotone) D(p)(pA - B) over [lo, hi]."""
    cands = [lo, hi]
    ps = price_stat(P, A, B)
    if np.isfinite(ps): cands.append(min(max(ps, lo), hi))
    vals = [float(P.D(p) * (p * A - B)) for p in cands]
    i = int(np.argmax(vals)); return cands[i], vals[i]


def price_interval(P, j, za, zb=None):
    """prices for which the lot D(p) s z is in bracket j (closure), within [plo, phi] and below Smax,
    for z in [za, zb] (outer interval over the cell, Lemma 2)."""
    zb = za if zb is None else zb
    s = P.s; qlo, qhi = P.breaks[j], P.breaks[j + 1]
    lo = max(P.plo, float(P.Dinv(qhi / (s * za))) if np.isfinite(qhi) else 0.0,
             float(P.Dinv(P.Smax / (s * za))) if np.isfinite(P.Smax) else 0.0)
    hi = min(P.phi_, float(P.Dinv(qlo / (s * zb))) if qlo > 0 else np.inf)
    return lo, hi


def G(P, j, z):
    """profile: best price and profit in bracket j for stocking factor z (exact)."""
    lo, hi = price_interval(P, j, z)
    if lo > hi: return -np.inf, np.nan
    A, B, _, _ = AB(P, z, j)
    if A <= 0: return -np.inf, np.nan
    p, val = best_price(P, A, B, lo, hi)
    return val - P.K, p


# ---------------------------------------------------------------------------------------- Proposition 2 (lot, price)
def Gj(P, j, p, x):
    """G_j(x) = int_0^x (p lam + h_j(t)) e^{-om t} dt with h_j(t) = h0 + i c_j + f t."""
    c = P.costs[j]
    return (p * P.lam + P.h0 + P.i * c) * phi(-P.om, x) + P.f * Mt(-P.om, x)


def Delta(P, j, p, z):
    """right derivative of (p A - B_j) with respect to z, divided by s (Prop. 2)."""
    c = P.costs[j]; w = P.weights(); eps = P.eps; L, om = P.L, P.om
    tb = np.minimum(tau(P, z, eps), L)
    left = eps <= z
    over = (p - c) - (p - P.v) * np.exp(-om * L) - Gj(P, j, p, L)
    short = (p - c) - Gj(P, j, p, tb) + P.C4 * np.exp(-om * tb)
    return float(w @ np.where(left, over, short))


def Lam(P, j, p):
    """profit of one more unit that is certain to be left over (Prop. 3)."""
    om, L = P.om, P.L
    return p * P.beta * phi(-om, L) + P.v * np.exp(-om * L) - P.costs[j] - Gj(P, j, 0.0, L)


def zbar(P, tol=1e-10):
    """smallest z beyond which the lot never pays at any admissible price and bracket (needs Lam_J(p) < 0)."""
    J = len(P.costs) - 1
    f = lambda z: max(Delta(P, J, P.plo, z), Delta(P, J, P.phi_, z))
    if max(Lam(P, J, P.plo), Lam(P, J, P.phi_)) >= 0: return np.inf
    hi = 1.0
    while f(hi) > 0: hi *= 2
    lo = 0.0
    while hi - lo > tol * max(1.0, hi):
        m = 0.5 * (lo + hi); lo, hi = (m, hi) if f(m) > 0 else (lo, m)
    return hi


def zcap(P, j):
    """search domain (0, Z_j] for bracket j."""
    zb = zbar(P); s = P.s
    zq = P.breaks[j] / (s * float(P.D(P.phi_))) if P.breaks[j] > 0 else 0.0
    Z = max(zb, zq)
    if np.isfinite(P.Smax): Z = min(Z, P.Smax / (s * float(P.D(P.phi_))))
    return Z


# --------------------------------------------------------------------------------------------------------- solver
def solve(P, ngrid=400, zmin=1e-3, return_all=False):
    """grid over z per bracket with closed-form price, then bounded refinement around the best grid point."""
    from scipy.optimize import minimize_scalar
    best = None; allb = []
    for j in range(len(P.costs)):
        Z = zcap(P, j)
        if not np.isfinite(Z): raise ValueError('unbounded: Lam_J(p) >= 0 for some admissible price and Smax = inf')
        zs = np.linspace(zmin, Z, ngrid)
        vals = np.array([G(P, j, z)[0] for z in zs])
        if not np.isfinite(vals).any(): continue
        i = int(np.nanargmax(np.where(np.isfinite(vals), vals, -np.inf)))
        lo, hi = zs[max(i - 1, 0)], zs[min(i + 1, ngrid - 1)]
        zopt, vopt = zs[i], vals[i]
        if hi > lo:
            res = minimize_scalar(lambda z: -G(P, j, z)[0], bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12))
            if -res.fun > vopt: zopt, vopt = float(res.x), -float(res.fun)
        v, p = G(P, j, zopt)
        rec = dict(j=j, z=zopt, p=p, val=v, lot=float(P.D(p) * P.s * zopt))
        allb.append(rec)
        if best is None or v > best['val']: best = rec
    return (best, allb) if return_all else best


def low_z_bound(P, zmin):
    """upper bound on the expected profit of any policy with z <= zmin: Pi <= D(p) p A(z) - K <= max_p D(p) p * s * zmin - K,
    because A(z) <= s z and B_j(z) >= s z (c_j - v e^{-om L}) >= 0."""
    ps = [P.plo, P.phi_] + ([0.5 * P.a / P.b] if P.form == 'lin' and P.plo < 0.5 * P.a / P.b < P.phi_ else [])
    return max(float(P.D(p)) * p for p in ps) * P.s * zmin - P.K


def certify(P, tol=1e-6, zmin=1e-3, max_nodes=200000, incumbent=None):
    """branch and bound over (bracket, z) with the cell bound of Proposition 6; returns the certified optimum."""
    import heapq
    inc = solve(P) if incumbent is None else incumbent
    best = inc['val']; heap = []; nodes = 0; evals = 0

    def bound(j, za, zb):
        lo, hi = price_interval(P, j, za, zb)
        if lo > hi: return -np.inf
        A_b, _, Bdn_b = AB_split(P, zb, j); _, Bup_a, _ = AB_split(P, za, j)
        if A_b <= 0: return -np.inf
        return best_price(P, A_b, Bup_a + Bdn_b, lo, hi)[1] - P.K

    for j in range(len(P.costs)):
        Z = zcap(P, j)
        b = bound(j, zmin, Z)
        if b > best: heapq.heappush(heap, (-b, j, zmin, Z))
    while heap:
        nb, j, za, zb = heapq.heappop(heap); ub = -nb
        if ub <= best + tol * abs(best): heapq.heappush(heap, (nb, j, za, zb)); break
        nodes += 1
        if nodes > max_nodes: raise RuntimeError('node limit')
        zm = 0.5 * (za + zb)
        v, p = G(P, j, zm); evals += 1
        if v > best:
            best = v; inc = dict(j=j, z=zm, p=p, val=v, lot=float(P.D(p) * P.s * zm))
        for a_, b_ in ((za, zm), (zm, zb)):
            bb = bound(j, a_, b_)
            if bb > best + tol * abs(best): heapq.heappush(heap, (-bb, j, a_, b_))
    ub = max([-h[0] for h in heap], default=best)
    ub = max(ub, low_z_bound(P, zmin))                 # lots with z < zmin are not searched; their profit is below this
    return dict(inc, UB=max(ub, best), gap=(max(ub, best) - best) / abs(best), nodes=nodes, evals=evals)


# --------------------------------------------------------------------------------------------- policy evaluation
def evaluate(P, p, z, j=None):
    """expected outcomes of a policy (p, z): profit, lot, fill rate, waste shares."""
    lot = float(P.D(p) * P.s * z)
    j = bracket_of(P, lot) if j is None else j
    A, B, kap, m = AB(P, z, j); D = float(P.D(p))
    dem = float(phi(P.k, P.L)) * float(P.weights() @ P.eps)            # expected potential base demand per unit D
    return dict(p=float(p), z=float(z), j=j, lot=lot, val=float(D * (p * A - B) - P.K), sales=D * A,
                det=D * P.lam * m['I'], left=D * m['R'], lost=D * m['N'], Pso=m['Pso'],
                fill=1 - m['N'] / dem, waste_share=(P.lam * m['I'] + m['R']) / (P.s * z),
                det_share=P.lam * m['I'] / (P.s * z), left_share=m['R'] / (P.s * z))


def deterministic(P):
    """the same model with eps = 1 (the deterministic special case)."""
    return replace(P, eps=np.ones(1), w=None)


def single_cost(P, c=None):
    """no-discount problem: one bracket at cost c (default c_1)."""
    c = P.costs[0] if c is None else c
    return replace(P, breaks=(0.0, np.inf), costs=(c,))


# --------------------------------------------------------------------------------------- break-even discounts
def zstar(P, j, p, zmax=None):
    """optimal stocking factor at price p for bracket-j cost, ignoring the bracket limits (root of Delta, Prop. 2)."""
    from scipy.optimize import brentq
    if Delta(P, j, p, 1e-9) <= 0: return 0.0
    hi = 1.0
    while Delta(P, j, p, hi) > 0:
        hi *= 2
        if hi > 1e6: return np.inf
    return brentq(lambda z: Delta(P, j, p, z), 1e-9, hi, xtol=1e-12)


def best_in_bracket(P, j, tol=1e-7, zmin=1e-3, ngrid=300):
    """certified optimum of bracket j alone (branch and bound of Prop. 6 restricted to one bracket)."""
    import heapq
    Z = zcap(P, j); zs = np.linspace(zmin, Z, ngrid)
    best, inc = -np.inf, None
    for z in zs:
        v, p = G(P, j, z)
        if v > best: best, inc = v, (z, p)

    def bound(za, zb):
        lo, hi = price_interval(P, j, za, zb)
        if lo > hi: return -np.inf
        A_b, _, Bdn_b = AB_split(P, zb, j); _, Bup_a, _ = AB_split(P, za, j)
        if A_b <= 0: return -np.inf
        return best_price(P, A_b, Bup_a + Bdn_b, lo, hi)[1] - P.K
    heap = []
    for a_, b_ in zip(zs[:-1], zs[1:]):
        bb = bound(a_, b_)
        if bb > best + tol * abs(best): heapq.heappush(heap, (-bb, a_, b_))
    while heap:
        nb, za, zb = heapq.heappop(heap)
        if -nb <= best + tol * abs(best): break
        zm = 0.5 * (za + zb); v, p = G(P, j, zm)
        if v > best: best, inc = v, (zm, p)
        for a_, b_ in ((za, zm), (zm, zb)):
            bb = bound(a_, b_)
            if bb > best + tol * abs(best): heapq.heappush(heap, (-bb, a_, b_))
    return best, inc


def thresholds(P, q, fixed_price=None):
    """Break-even discounts for one quantity break q (unit cost c1 below q and c1(1-d) from q on).

    fixed_price=None: the retailer optimises price and lot; baseline = no-discount optimum (p0, z0).
        dP  : price route (keep z0, lower the price until the lot reaches q)
        dL  : lot route (keep p0, raise the lot to q)
        d_re: re-optimised price and lot (smallest d at which meeting the break pays)
    fixed_price=p: the price is kept at p; baseline = best lot at p.
        dL, dL_re (best lot >= q at price p), bound of Prop. 5 (dL_bound) and the discard threshold dL_od."""
    from scipy.optimize import brentq
    P1 = single_cost(P); c1 = P.costs[0]; s = P.s
    if fixed_price is None:
        o = certify(P1); p0, z0 = o['p'], o['z']
    else:
        p0 = fixed_price; z0 = zstar(P1, 0, p0)
    D0 = float(P.D(p0)); S0 = D0 * s * z0; Pi0 = profit(P1, p0, z0, 0)
    out = dict(p0=float(p0), z0=float(z0), S0=S0, Pi0=Pi0, q=q, rho=q / S0)
    zq = q / (D0 * s); A, B, kap, m = AB(P1, zq, 0)
    out['dL'] = (Pi0 - profit(P1, p0, zq, 0)) / (c1 * D0 * kap)
    lam1 = float(Lam(P1, 0, p0)); out['Lam'] = lam1
    w = P1.weights(); Emin = lambda z: float(w @ np.minimum(P1.eps, z))
    credit = (p0 - P.v + P.C4) * np.exp(-P.om * P.L) * D0 * s * (Emin(zq) - Emin(z0))
    out['dL_od'] = -lam1 * (q - S0) / (c1 * D0 * kap)
    out['dL_bound'] = (-lam1 * (q - S0) - credit) / (c1 * D0 * kap)
    P2 = lambda d: replace(P, breaks=(0.0, q, np.inf), costs=(c1, c1 * (1 - d)))
    if fixed_price is None:
        pq = float(P.Dinv(q / (s * z0))); out['pq'] = pq
        if P.plo <= pq <= P.phi_:
            _, _, kap0, _ = AB(P1, z0, 0)
            out['dP'] = (Pi0 - profit(P1, pq, z0, 0)) / (c1 * float(P.D(pq)) * kap0)
        else:
            out['dP'] = np.nan
        g = lambda d: best_in_bracket(P2(d), 1)[0] - Pi0
        dmin = np.nanmin([out['dL'], out['dP']])                # Prop. 4: d_re <= min(dL, dP)
        hi = dmin * (1 + 1e-4) + 1e-7                           # margin for the solver tolerance at d = dmin
        if g(0.0) >= 0: out['d_re'] = 0.0
        elif g(hi) >= 0: out['d_re'] = brentq(g, 0.0, hi, xtol=1e-7)
        else: out['d_re'] = dmin                                # attained (within tolerance) by the route of Prop. 4
        if np.isfinite(out['d_re']):
            v, (zr, pr) = best_in_bracket(P2(out['d_re']), 1); out.update(p_re=pr, z_re=zr)
    else:
        def best_fixed(d):
            Pd = P2(d); zz = max(zq, zstar(Pd, 1, p0)); return profit(Pd, p0, zz, 1)
        g = lambda d: best_fixed(d) - Pi0
        hi = out['dL'] + 1e-12
        out['dL_re'] = brentq(g, 0.0, hi, xtol=1e-10) if g(hi) >= 0 > g(0.0) else (0.0 if g(0.0) >= 0 else np.nan)
    return out
