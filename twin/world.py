"""The simulated store ("physical system") of the digital twin.

The store follows the article's within-day model (Section 3) with the true parameters below, plus features the twin
does not know in advance: weekday effects, autocorrelated daily demand, a temperature-dependent deterioration rate
lambda(T) = lambda_ref * Q10 ** ((T - T_ref) / 10), noisy wholesale prices and optional events (demand shift, cost
shift, cold-chain failure). Every random draw is made once per world from the seed, so different decision policies
face identical days.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from model import stoch as S

OPEN_HOUR = 7                  # trading day 07:00-21:00 is one model period of length L = 1
TRADING_HOURS = 14


@dataclass
class StoreTruth:
    sku: str
    a: float
    b: float
    k: float
    beta: float
    lam_ref: float                 # deterioration rate per day at T_ref
    c1: float                      # wholesale price without discount
    q1: float
    d1: float
    q2: float
    d2: float
    plo: float
    phi: float
    p_store: float                 # the store's usual price
    q_mean: float                  # mean daily sales at the usual price (initial store order)
    buffer: float = 0.2            # store practice: order (1 + buffer) x mean sales of the last 7 days
    Q10: float = 2.0
    T_ref: float = 4.0
    h0: float = 0.0
    i: float = 0.2 / 365
    f: float = 0.0
    C4: float = 2.0
    v: float = 0.0
    K: float = 0.0
    noise_sd: float = 0.39         # sd of the log-innovation of daily demand
    rho: float = 0.5               # day-to-day persistence of demand
    weekend: float = 0.15          # extra demand on Saturday and Sunday
    shift_day: int = -1            # absolute day of a permanent demand shift (-1: none)
    shift_pct: float = 0.0
    cost_day: int = -1             # absolute day of a permanent wholesale-cost shift
    cost_pct: float = 0.0
    cold_day: int = -1             # first absolute day of a cold-chain failure
    cold_len: int = 0
    cold_temp: float = 10.0        # chiller temperature during the failure (deg C)


def price_list(tr, cost_mult):
    c1 = tr.c1 * cost_mult
    return (0.0, tr.q1, tr.q2, np.inf), (c1, c1 * (1 - tr.d1), c1 * (1 - tr.d2))


def make_world(tr, n_days, seed, start='2024-01-01'):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq='D')
    s, rho = tr.noise_sd, tr.rho
    sd_stat = s / np.sqrt(max(1e-9, 1 - rho ** 2))
    x = np.empty(n_days); x[0] = rng.normal(0.0, sd_stat)
    for t in range(1, n_days):
        x[t] = rho * x[t - 1] + rng.normal(0.0, s)
    ar = np.exp(x - sd_stat ** 2 / 2)
    wk = np.where(dates.dayofweek >= 5, 1 + tr.weekend, 1.0) / ((5 + 2 * (1 + tr.weekend)) / 7)
    shift = np.ones(n_days)
    if 0 <= tr.shift_day < n_days: shift[tr.shift_day:] = 1 + tr.shift_pct
    hours = np.arange(24)
    base = tr.T_ref + 0.4 * np.sin(2 * np.pi * (hours - 15) / 24)
    doors = np.where((hours >= OPEN_HOUR) & (hours < OPEN_HOUR + TRADING_HOURS), 0.6, 0.0)
    temp = base + doors + rng.normal(0.0, 0.25, (n_days, 24))
    if tr.cold_day >= 0 and tr.cold_len > 0:
        temp[tr.cold_day:tr.cold_day + tr.cold_len] += tr.cold_temp - tr.T_ref
    cost_mult = 1 + rng.normal(0.0, 0.02, n_days)
    if 0 <= tr.cost_day < n_days: cost_mult[tr.cost_day:] *= 1 + tr.cost_pct
    return dict(dates=dates, eps=ar * wk * shift, temp=temp, cost_mult=cost_mult)


def open_hours_temp(world, t):
    return float(world['temp'][t, OPEN_HOUR:OPEN_HOUR + TRADING_HOURS].mean())


def lam_at(lam_ref, Q10, T, T_ref=4.0):
    return lam_ref * Q10 ** ((T - T_ref) / 10)


def simulate_day(tr, world, t, p, lot):
    """One trading day in the physical store: returns what happened (true values and the data the store records)."""
    eps = float(world['eps'][t]); T_open = open_hours_temp(world, t)
    lam = lam_at(tr.lam_ref, tr.Q10, T_open, tr.T_ref)
    breaks, costs = price_list(tr, float(world['cost_mult'][t]))
    P = S.SP(form='lin', a=tr.a, b=tr.b, k=tr.k, lam=lam, beta=tr.beta, h0=tr.h0, i=tr.i, f=tr.f, C4=tr.C4, v=tr.v,
             K=tr.K, L=1.0, breaks=breaks, costs=costs, plo=tr.plo, phi_=tr.phi, eps=np.array([eps]))
    D = float(P.D(p)); theta = eps * D
    lot = max(0.0, float(lot)); z = lot / (P.s * D) if D > 0 else 0.0
    q = S.per_unit(P, z); j = S.bracket_of(P, lot); c = costs[j]
    sold, det, left, lost = D * q['S'][0], D * lam * q['I'][0], D * q['R'][0], D * q['N'][0]
    tau = float(min(S.tau(P, z, np.array([eps]))[0], 1.0)) if lot > 0 else 0.0
    hold = D * ((tr.h0 + tr.i * c) * q['I'][0] + tr.f * q['M'][0])
    revenue, purchase, goodwill, salvage = p * sold, c * lot, tr.C4 * lost, tr.v * left
    profit = revenue - purchase - hold - goodwill + salvage - tr.K
    tt = np.arange(1, TRADING_HOURS + 1) / TRADING_HOURS; tb = np.minimum(tt, tau)
    cum = theta * S.phi(P.k, tb) + P.beta * (lot * S.phi(-P.om, tb) - theta * S.Jf(P, tb))
    hourly = np.maximum(np.diff(np.concatenate([[0.0], cum])), 0.0)
    so = tau < 1 - 1e-9
    tau_rec = (np.ceil(tau * TRADING_HOURS * 4) / (TRADING_HOURS * 4)) if so else None    # POS: quarter-hour resolution
    return dict(day=t, date=world['dates'][t], price=p, lot=lot, c1=costs[0], unit_cost=c, bracket=j + 1,
                eps_true=eps, theta_true=theta, lam_true=lam, T_open=T_open,
                sold=sold, det=det, left=left, lost=lost, demand=theta * float(S.phi(P.k, 1.0)),
                stockout=bool(so), tau=tau, tau_rec=tau_rec, hourly=hourly.tolist(),
                revenue=revenue, purchase=purchase, holding=hold, goodwill=goodwill, salvage=salvage, profit=profit)
