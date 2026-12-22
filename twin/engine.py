"""The twin: decision policies, the daily loop (morning decision -> trading day -> data streams -> estimation),
re-planning with the certified optimiser, and the autonomous agent."""
from dataclasses import dataclass, field, replace

import numpy as np

from model import stoch as S
from .estimation import estimate, theta_from_obs
from .world import lam_at, make_world, price_list, simulate_day, open_hours_temp

POLICIES = ('Store practice', 'Twin lot at store price', 'Deterministic twin', 'Stochastic twin (fixed plan)', 'Twin + autonomous agent')


@dataclass
class TwinModel:
    """what the twin assumes (known or set by the analyst); a, lambda_ref, weekday factors, psi and F are estimated."""
    b: float
    k: float
    beta: float
    Q10: float = 2.0
    C4: float = 2.0
    v: float = 0.0
    h0: float = 0.0
    i: float = 0.2 / 365
    f: float = 0.0
    K: float = 0.0
    plo: float = 6.0
    phi: float = 14.0


@dataclass
class AgentConfig:
    cusum_k: float = 0.5           # reference value (in standard deviations)
    cusum_h: float = 5.0           # alarm threshold
    cost_tol: float = 0.05         # re-plan if the wholesale price moves more than this
    temp_alarm: float = 6.0        # deg C, mean over trading hours
    horizon: int = 28              # periodic re-calibration (days)
    min_days_after_shift: int = 14


def best_at_price(P, p):
    """best lot at a fixed price over all discount brackets (Proposition 2, projected on the brackets)."""
    D = float(P.D(p)); best = None
    for j in range(len(P.costs)):
        lo, hi = P.breaks[j], P.breaks[j + 1]
        zl = lo / (D * P.s); zh = hi / (D * P.s) if np.isfinite(hi) else np.inf
        if np.isfinite(P.Smax): zh = min(zh, P.Smax / (D * P.s))
        if zl > zh: continue
        zs = S.zstar(P, j, p)
        if not np.isfinite(zs) and not np.isfinite(zh): continue
        z = max(zs, zl)
        if np.isfinite(zh): z = min(z, zh * (1 - 1e-12))
        if z <= 0: z = 1e-9                                             # no purchase pays at this price: an (almost) empty lot
        e = S.evaluate(P, p, z, j)
        if best is None or e['val'] > best['val']: best = e
    return best


def same_quantity_threshold(P, q, p):
    """break-even discount that the deterministic model gives for the quantity q at price p (d_det, Section 7.3 of the
    article). Its baseline is its own mean-demand lot, not the optimal lot, so it can lie above or below d_L."""
    Pd = S.single_cost(S.deterministic(P)); D = float(Pd.D(p)); z0 = S.zstar(Pd, 0, p); zq = q / (D * Pd.s)
    if zq <= z0: return 0.0                                            # the mean-demand lot already reaches the break
    gain = S.profit(Pd, p, z0, 0) - S.profit(Pd, p, zq, 0)
    return max(0.0, float(gain / (Pd.costs[0] * D * S.AB(Pd, zq, 0)[2])))


@dataclass
class Plan:
    day: int
    reason: str
    p: float
    z: float
    val: float
    gap: float
    j: int
    a_hat: float
    lam_ref: float
    lam_nominal: float
    psi: float
    cv: float
    c1: float


class Twin:
    def __init__(self, truth, model, agent, policy, seed=7, warmup=365, test=180):
        self.tr, self.m, self.ag, self.policy = truth, model, agent, policy
        self.warmup, self.test, self.seed = warmup, test, seed
        self.n = warmup + test
        self.world = make_world(truth, self.n, seed)
        self.t = 0; self.recs = []; self.log = []; self.plans = []
        self.est = None; self.plan = None
        self.cplus = self.cminus = 0.0; self.zero_plus = self.zero_minus = 0
        self.pending = None; self.last_r = 1.0; self.a_since = None; self.next = None

    # ------------------------------------------------------------------------------------------------ helpers
    @property
    def phase(self): return 'warm-up' if self.t < self.warmup else ('finished' if self.t >= self.n else 'test')

    def _P(self, a, b, lam, eps, t, cm=None):
        if cm is None: cm = float(self.world['cost_mult'][t])
        breaks, costs = price_list(self.tr, cm)
        m = self.m
        phi = min(m.phi, 0.99 * a / b)                                  # demand must stay positive on the price set (A2)
        return S.SP(form='lin', a=a, b=b, k=m.k, lam=lam, beta=m.beta, h0=m.h0, i=m.i, f=m.f, C4=m.C4, v=m.v, K=m.K,
                    L=1.0, breaks=breaks, costs=costs, plo=m.plo, phi_=phi, eps=np.asarray(eps, float))

    def _note(self, t, rule, detail, action):
        self.log.append(dict(day=t, date=self.world['dates'][t].date(), rule=rule, detail=detail, action=action))

    def forecast(self, t):
        wd = self.world['dates'][t].dayofweek
        return self.est['dow'][wd] * (1 + self.est['psi'] * (self.last_r - 1))

    # ---------------------------------------------------------------------------------------------- planning
    def estimate_now(self, t, a_window=None, window=365):
        recs = self.recs[-window:]
        lam_ref = None if a_window is None else self.est['lam_ref']
        e = estimate(recs, self.m.b, self.m.k, self.m.beta, self.m.Q10, lam_ref=lam_ref, a_window=a_window)
        if a_window is not None:                                       # after a demand shift keep F, psi and weekdays
            e.update({k_: self.est[k_] for k_ in ('dow', 'psi', 'F', 'cv', 'mu_log', 'sd_log')})
        self.est = e

    def replan(self, t, reason, c1=None):
        e = self.est; lam_nom = lam_at(e['lam_ref'], self.m.Q10, e['T_nominal'])
        eps = [1.0] if self.policy == 'Deterministic twin' else e['F']
        if c1 is None:                                                  # plans use the mean wholesale price of the last week
            c1 = float(np.mean([r['c1'] for r in self.recs[-7:]])) if self.recs else self.tr.c1
        P = self._P(e['a_hat'], self.m.b, lam_nom, eps, t, cm=c1 / self.tr.c1)
        if self.policy == 'Twin lot at store price':                   # price kept at the store's price, lot optimised
            o = best_at_price(P, self.tr.p_store); c = dict(o, gap=np.nan)
        else:
            c = S.certify(P)
        self.plan = Plan(day=t, reason=reason, p=float(c['p']), z=float(c['z']), val=float(c['val']), gap=float(c['gap']),
                         j=int(c['j']), a_hat=e['a_hat'], lam_ref=e['lam_ref'], lam_nominal=lam_nom, psi=e['psi'], cv=e['cv'],
                         c1=float(P.costs[0]))
        self.plans.append(self.plan)
        self.cplus = self.cminus = 0.0; self.zero_plus = self.zero_minus = t

    def handover(self):
        t = self.t
        self.estimate_now(t)
        self.last_r = self.est['last_r']
        if self.policy != 'Store practice':
            self.replan(t, 'handover')
            self._note(t, 'handover', f"a = {self.est['a_hat']:.2f}, lambda_ref = {self.est['lam_ref']:.3f}/day, "
                       f"psi = {self.est['psi']:.2f}, CV(F) = {self.est['cv']:.2f}",
                       f"price {self.plan.p:.2f}, z* = {self.plan.z:.3f}" + (f" (certificate gap {self.plan.gap:.0e})"
                                                                              if np.isfinite(self.plan.gap) else ' (store price kept)'))

    # ----------------------------------------------------------------------------------------- daily decision
    def store_practice(self, t):
        recent = [r['sold'] for r in self.recs[-7:]]
        lot = (1 + self.tr.buffer) * (np.mean(recent) if recent else self.tr.q_mean)
        return self.tr.p_store, lot, dict(rule=f'store practice: (1 + {self.tr.buffer:.0%}) x mean sales of the last 7 days')

    def morning(self, t):
        if t < self.warmup or self.policy == 'Store practice':
            return self.store_practice(t)
        agent = self.policy == 'Twin + autonomous agent'
        if agent:
            c1_today = price_list(self.tr, float(self.world['cost_mult'][t]))[1][0]
            c1_recent = float(np.mean([r['c1'] for r in self.recs[-2:]] + [c1_today]))   # 3-day mean, today's list included
            if self.pending is not None:
                kind, cp = self.pending; self.pending = None
                n_after = t - cp
                if n_after >= self.ag.min_days_after_shift:
                    self.estimate_now(t, a_window=n_after); self.a_since = cp
                    self.replan(t, 'demand alarm')
                    self._note(t, 'demand CUSUM', f'{kind} shift since day {cp}', f'recalibrated a = {self.est["a_hat"]:.2f} on '
                               f'{n_after} days; new price {self.plan.p:.2f}, z* = {self.plan.z:.3f}')
                else:
                    self.pending = (kind, cp)
            if abs(c1_recent / self.plan.c1 - 1) > self.ag.cost_tol:
                old = self.plan.c1; self.replan(t, 'cost change', c1=c1_today)
                self._note(t, 'wholesale cost', f'3-day mean {c1_recent:.2f} vs plan {old:.2f} CNY/kg', f'new price {self.plan.p:.2f}, '
                           f'z* = {self.plan.z:.3f}')
            elif t - self.plan.day >= self.ag.horizon:
                if self.a_since is None:
                    self.estimate_now(t)
                elif t - self.a_since >= 60:                             # enough data after the shift: re-estimate all on it
                    self.estimate_now(t, window=t - self.a_since)
                else:                                                  # level from the days after the shift only
                    self.estimate_now(t, a_window=t - self.a_since)
                self.replan(t, 'horizon')
                self._note(t, 'horizon', f'{self.ag.horizon} days since the last plan', f'recalibrated; price {self.plan.p:.2f}, '
                           f'z* = {self.plan.z:.3f}, CV(F) = {self.est["cv"]:.2f}')
        mt = self.forecast(t)
        lam = self.plan.lam_nominal; rule = 'plan'
        if agent and t > 0:
            T_y = open_hours_temp(self.world, t - 1)
            if T_y > self.ag.temp_alarm:
                lam = lam_at(self.est['lam_ref'], self.m.Q10, T_y); rule = f'cold-chain rule: lambda({T_y:.1f} C) = {lam:.3f}/day'
                self._note(t, 'cold chain', f'chiller at {T_y:.1f} °C yesterday', f'order with λ = {lam:.3f}/day')
        eps = [1.0] if self.policy == 'Deterministic twin' else self.est['F']
        P = self._P(mt * self.est['a_hat'], mt * self.m.b, lam, eps, t)
        o = best_at_price(P, self.plan.p)
        return self.plan.p, o['lot'], dict(rule=rule, forecast=mt, z=o['z'], exp_profit=o['val'], lam_used=lam)

    # ------------------------------------------------------------------------------------------- daily loop
    def prepare(self):
        """the morning decision for the current day (made once; stepping then executes it)."""
        if self.t >= self.n: return None
        if self.t == self.warmup and self.est is None: self.handover()
        if self.next is None or self.next[0] != self.t:
            self.next = (self.t, self.morning(self.t))
        return self.next[1]

    def step(self, n=1):
        for _ in range(n):
            if self.t >= self.n: return
            t = self.t
            p, lot, info = self.prepare()
            rec = simulate_day(self.tr, self.world, t, p, lot)
            rec.update(phase='warm-up' if t < self.warmup else 'test', policy=self.policy, decision_rule=info.get('rule'),
                       forecast=info.get('forecast', np.nan), z_used=info.get('z', np.nan), exp_profit=info.get('exp_profit', np.nan))
            self.recs.append(rec)
            self._observe(t, rec)
            self.t += 1

    def _observe(self, t, rec):
        if self.est is None: return
        lam_day = lam_at(self.est['lam_ref'], self.m.Q10, rec['T_open'])
        th = theta_from_obs(rec['lot'], rec['sold'], rec['tau_rec'], self.m.k, self.m.beta, lam_day)
        eps_hat = th / max(self.est['a_hat'] - self.m.b * rec['price'], 1e-9)
        r_ = eps_hat / self.est['dow'][rec['date'].dayofweek]
        m_ = 1 + self.est['psi'] * (self.last_r - 1)
        xi = r_ / max(m_, 0.05); self.last_r = r_
        u = (np.log(max(xi, 1e-6)) - self.est['mu_log']) / self.est['sd_log']
        k_, h_ = self.ag.cusum_k, self.ag.cusum_h
        self.cplus = max(0.0, self.cplus + u - k_); self.cminus = max(0.0, self.cminus - u - k_)
        if self.cplus == 0: self.zero_plus = t
        if self.cminus == 0: self.zero_minus = t
        rec.update(theta_hat=th, eps_hat=eps_hat, xi_hat=xi, cusum_plus=self.cplus, cusum_minus=self.cminus)
        if self.policy == 'Twin + autonomous agent' and t >= self.warmup and self.pending is None:
            if self.cplus > h_ or self.cminus > h_:
                kind = 'upward' if self.cplus > h_ else 'downward'
                cp = (self.zero_plus if kind == 'upward' else self.zero_minus) + 1
                self.pending = (kind, cp)
                self._note(t, 'demand CUSUM', f'{kind} alarm (S = {max(self.cplus, self.cminus):.1f} > h = {h_:g}); '
                           f'change point day {cp}', f're-plan after {self.ag.min_days_after_shift} days of new data')
                self.cplus = self.cminus = 0.0

    def run_to_end(self):
        self.step(self.n - self.t)

    # ---------------------------------------------------------------------------------------------- results
    def kpis(self, phase='test'):
        rs = [r for r in self.recs if r['phase'] == phase]
        if not rs: return dict(profit=0.0, waste=np.nan, stockout_hours=np.nan, fill=np.nan, replans=0, price_changes=0, days=0)
        bought = sum(r['lot'] for r in rs)
        pc = sum(1 for a_, b_ in zip(rs[:-1], rs[1:]) if abs(a_['price'] - b_['price']) > 1e-9)
        return dict(profit=sum(r['profit'] for r in rs), waste=(sum(r['det'] + r['left'] for r in rs) / bought) if bought else np.nan,
                    stockout_hours=float(np.mean([1 - r['tau'] for r in rs])), fill=sum(r['sold'] for r in rs) / sum(r['demand'] for r in rs),
                    replans=max(0, len([p for p in self.plans if p.reason != 'handover'])), price_changes=pc, days=len(rs))


def compare(truth, model, agent, seed, warmup, test):
    out = {}
    for pol in POLICIES:
        tw = Twin(truth, model, agent, pol, seed, warmup, test); tw.run_to_end(); out[pol] = tw
    return out
