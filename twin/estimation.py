"""State and parameter estimation of the twin from the store's data streams.

The demand of a day is recovered exactly from what the store records, under the model: on a day without a
stock-out the units sold are linear in the day's demand scale theta = eps * D(p); on a day with a stock-out at
time tau, S~(tau) = lot / theta. Censored days (stock-outs) are therefore not biased downwards.
"""
import numpy as np
from scipy.optimize import brentq

from model import stoch as S
from .world import lam_at


def _P(k, beta, lam):
    return S.SP(k=k, lam=lam, beta=beta, eps=np.ones(1))


def theta_from_obs(lot, sold, tau_rec, k, beta, lam):
    """demand scale of a day (kg per day at the start of the day) from the lot, the units sold and the stock-out time."""
    P = _P(k, beta, lam)
    if tau_rec is not None and tau_rec < 1:
        tau_mid = max(tau_rec - 1 / 112, 1e-4)                        # middle of the recorded quarter hour
        return lot / float(S.Stil(P, tau_mid))
    denom = float(S.phi(k, 1.0)) - beta * float(S.Jf(P, 1.0))
    return max((sold - beta * lot * float(S.phi(-P.om, 1.0))) / denom, 1e-9)


def _det_pred(rec, lam, k, beta):
    """deteriorated units predicted for a recorded day at deterioration rate lam."""
    th = theta_from_obs(rec['lot'], rec['sold'], rec['tau_rec'], k, beta, lam)
    P = _P(k, beta, lam); g = k + lam + beta
    y = rec['lot'] / th
    tau = np.log1p(g * y) / g if abs(g) > 1e-12 and 1 + g * y > 0 else (y if abs(g) <= 1e-12 else np.inf)
    tb = min(tau, 1.0)
    J = rec['lot'] * float(S.phi(-P.om, tb)) - th * float(S.Jf(P, tb))
    return lam * J


def estimate_lam_ref(recs, k, beta, Q10, T_ref=4.0):
    """deterioration rate at T_ref that matches the recorded spoilage (waste write-offs) over the window."""
    obs = sum(r['det'] for r in recs)
    if obs <= 0: return 0.05
    f = lambda lr: sum(_det_pred(r, lam_at(lr, Q10, r['T_open'], T_ref), k, beta) for r in recs) - obs
    lo, hi = 1e-3, 5.0
    if f(lo) > 0: return lo
    if f(hi) < 0: return hi
    return brentq(f, lo, hi, xtol=1e-6)


def estimate(recs, b, k, beta, Q10, lam_ref=None, T_ref=4.0, a_window=None):
    """all twin inputs from a window of records: lambda_ref, demand intercept a, weekday factors, persistence psi,
    and the empirical distribution F of the previous-day forecast errors (mean one)."""
    lam_ref = estimate_lam_ref(recs, k, beta, Q10, T_ref) if lam_ref is None else lam_ref
    th = np.array([theta_from_obs(r['lot'], r['sold'], r['tau_rec'], k, beta, lam_at(lam_ref, Q10, r['T_open'], T_ref))
                   for r in recs])
    p = np.array([r['price'] for r in recs])
    a_recs = recs if a_window is None else recs[-a_window:]
    a_hat = float(np.mean(th[-len(a_recs):] + b * p[-len(a_recs):]))
    eps = th / np.maximum(a_hat - b * p, 1e-9)
    wd = np.array([r['date'].dayofweek for r in recs])
    dow = np.array([eps[wd == d].mean() if (wd == d).any() else 1.0 for d in range(7)]); dow = dow / dow.mean()
    r_ = eps / dow[wd]
    days = np.array([r['day'] for r in recs]); cons = np.where(np.diff(days) == 1)[0] + 1
    x1, y1 = r_[cons - 1] - 1, r_[cons] - 1
    psi = float(np.clip(x1 @ y1 / max(x1 @ x1, 1e-12), 0.0, 0.95)) if len(cons) > 10 else 0.0
    m = 1 + psi * x1
    xi = r_[cons] / np.maximum(m, 0.05); xi = xi / xi.mean()
    lx = np.log(xi)
    Tn = float(np.median([r['T_open'] for r in recs]))
    return dict(lam_ref=float(lam_ref), a_hat=a_hat, dow=dow.tolist(), psi=psi, F=xi.tolist(),
                cv=float(np.std(xi)), mu_log=float(lx.mean()), sd_log=float(max(lx.std(), 1e-3)), T_nominal=Tn,
                n_days=len(recs), last_r=float(r_[-1]))
