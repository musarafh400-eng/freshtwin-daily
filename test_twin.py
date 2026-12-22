"""Tests of FreshTwin Daily: the engine recovers the simulated store's parameters, the twin policies beat store practice,
the deterministic thresholds of the article are reproduced, and every tab of the app runs without exceptions (including
stepping, the policy comparison and inputs that violate the assumptions)."""
import json
import numpy as np
from model import stoch as S
from streamlit.testing.v1 import AppTest
from twin.engine import AgentConfig, Twin, TwinModel, compare, same_quantity_threshold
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

# 3. break-even discount of the mean-demand plan for the same quantity (article, Table 8, column d_det, %)
TABLE8 = {
    'Shanghai bok choy': [(10.096177, 1.2), (12.115413, 16.4), (16.153884, 35.4)],
    'Broccoli': [(31.254074, 6.7), (37.504889, 21.1), (50.006519, 39.2)],
    'Wuhu green pepper': [(40.729154, 11.3), (48.874985, 24.8), (65.166646, 41.8)],
    'Xixia shiitake': [(17.394744, 0.0), (20.873693, 15.6), (27.831591, 35.1)],
}
for name, x in json.load(open('data/presets.json')).items():
    P = S.SP(form='lin', a=x['a'], b=x['b'], k=x['k'], lam=x['lam'], beta=x['beta'], i=x['i'], h0=x['h0'], f=x['f'], C4=x['C4'], v=x['v'],
             breaks=(0.0, np.inf), costs=(x['costs'][0],), plo=x['plo'], phi_=x['phi'], eps=np.ones(1))
    got = [round(100 * same_quantity_threshold(P, q, x['pbar']), 1) for q, _ in TABLE8[name]]
    print(f'{name}: d_det {got}'); assert got == [v for _, v in TABLE8[name]], (name, got)

# 4. the app
at = AppTest.from_file('app.py', default_timeout=600); at.run()
assert not at.exception, [e.value for e in at.exception]
for label in ('▶ +1 day', '⏩ +7 days'):
    [b for b in at.button if b.label == label][0].click().run(); assert not at.exception, [e.value for e in at.exception]
[b for b in at.button if b.label == 'Run comparison'][0].click().run(); assert not at.exception, [e.value for e in at.exception]
[b for b in at.button if b.label == '⏭ Run to the end of the test period'][0].click().run(); assert not at.exception, [e.value for e in at.exception]
print('KPIs after the test period:', {x.label: x.value for x in at.metric[:8]})
for field, value, text in (('Display effect β (per day)', 0.9, 'Condition (9) fails'), ('Net value of a leftover kg (CNY)', 7.0, 'Assumption A8')):
    at = AppTest.from_file('app.py', default_timeout=600); at.run()
    [w for w in at.number_input if w.label == field][0].set_value(value).run()
    assert not at.exception and any(text in e.value for e in at.error), (field, [e.value for e in at.error])
for name in ('Xixia shiitake', 'Shanghai bok choy', 'Wuhu green pepper'):           # the other vegetables, to the end of the test period
    at = AppTest.from_file('app.py', default_timeout=600); at.run()
    [w for w in at.selectbox if w.label == 'Item'][0].set_value(name).run()
    for label in ('↺ Restart with these settings', '⏭ Run to the end of the test period'):
        [b for b in at.button if b.label == label][0].click().run()
        assert not at.exception and not at.error, (name, label, [e.value for e in at.exception])
    print(f'{name}: app runs to the end of the test period')
print('ALL TESTS PASSED')
