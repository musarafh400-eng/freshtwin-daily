"""Tests of FreshTwin Daily: the engine recovers the simulated store's parameters, the twin policies beat store practice,
and every tab of the app runs without exceptions (including stepping and the policy comparison)."""
import json
import numpy as np
from streamlit.testing.v1 import AppTest
from twin.engine import AgentConfig, Twin, TwinModel, compare
from twin.world import StoreTruth

d = json.load(open('data/presets.json'))['Broccoli']; W, T = 365, 180
tr = StoreTruth(sku='Broccoli', a=d['a'], b=d['b'], k=d['k'], beta=d['beta'], lam_ref=d['lam'], c1=d['costs'][0], q1=50, d1=0.05, q2=100,
                d2=0.10, plo=d['plo'], phi=d['phi'], p_store=d['pbar'], q_mean=d['q_mean_day'], C4=d['C4'], shift_day=W + 60,
                shift_pct=-0.25, cost_day=W + 120, cost_pct=0.15, cold_day=W + 90, cold_len=3, cold_temp=10.0)
m = TwinModel(b=d['b'], k=d['k'], beta=d['beta'], C4=d['C4'], plo=d['plo'], phi=d['phi'])

# 1. estimation: uncensored demand and parameters
tw = Twin(tr, m, AgentConfig(), 'Twin + autonomous agent', 7, W, T); tw.step(W); tw.prepare()
assert abs(tw.est['lam_ref'] / tr.lam_ref - 1) < 0.05, tw.est['lam_ref']
assert abs(tw.est['a_hat'] / tr.a - 1) < 0.08, tw.est['a_hat']
tw.step(60)
th = np.array([r['theta_hat'] for r in tw.recs[W:]]); tt = np.array([r['theta_true'] for r in tw.recs[W:]])
so = np.array([r['stockout'] for r in tw.recs[W:]])
err = np.abs(th / tt - 1)
print(f"lambda_ref {tw.est['lam_ref']:.4f} (true {tr.lam_ref:.4f}); a {tw.est['a_hat']:.2f} (true {tr.a:.2f}); "
      f"demand recovery: median error {np.median(err[~so]):.1e} without, {np.median(err[so]):.1e} with stock-out ({so.mean():.0%} of days)")
assert np.median(err) < 0.02

# 2. policies on three seeds
for seed in (7, 11, 23):
    res = {p: tw_.kpis() for p, tw_ in compare(tr, m, AgentConfig(), seed, W, T).items()}
    print(seed, {p: round(v['profit']) for p, v in res.items()})
    assert res['Stochastic twin (fixed plan)']['profit'] > res['Deterministic twin']['profit'] > res['Store practice']['profit']
    assert res['Twin + autonomous agent']['profit'] > res['Deterministic twin']['profit']
tr0 = StoreTruth(sku='Broccoli', a=d['a'], b=d['b'], k=d['k'], beta=d['beta'], lam_ref=d['lam'], c1=d['costs'][0], q1=50, d1=0.05, q2=100,
                 d2=0.10, plo=d['plo'], phi=d['phi'], p_store=d['pbar'], q_mean=d['q_mean_day'], C4=d['C4'])   # no events
res = {p: tw_.kpis() for p, tw_ in compare(tr0, m, AgentConfig(), 7, W, T).items()}
print('stationary, seed 7', {p: round(v['profit']) for p, v in res.items()})
assert res['Twin lot at store price']['profit'] > res['Store practice']['profit']

# 3. the app
at = AppTest.from_file('app.py', default_timeout=600); at.run()
assert not at.exception, [e.value for e in at.exception]
for label in ('▶ +1 day', '⏩ +7 days'):
    [b for b in at.button if b.label == label][0].click().run(); assert not at.exception, [e.value for e in at.exception]
[b for b in at.button if b.label == 'Run comparison'][0].click().run(); assert not at.exception, [e.value for e in at.exception]
[b for b in at.button if b.label == '⏭ Run to the end of the test period'][0].click().run(); assert not at.exception, [e.value for e in at.exception]
print('KPIs after the test period:', {x.label: x.value for x in at.metric[:8]})
print('ALL TESTS PASSED')
