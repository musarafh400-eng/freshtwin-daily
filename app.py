"""FreshTwin Daily: a digital twin for the daily pricing and stocking of a perishable item, built on the price-setting
newsvendor model of the article (within-day deterioration, display and lot-age effects, all-units discounts,
lost sales). The store is simulated; the twin only sees the store's data streams.

Run locally with:  streamlit run app.py
"""
import copy
import io
import json
import os
from dataclasses import asdict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model import stoch as S
from twin.engine import POLICIES, AgentConfig, Twin, TwinModel, best_at_price, compare, same_quantity_threshold
from twin.world import OPEN_HOUR, TRADING_HOURS, StoreTruth, lam_at, price_list

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS = {k: v for k, v in json.load(open(os.path.join(HERE, 'data', 'presets.json'))).items() if v['kind'] == 'vegetable'}
SKU = {'Broccoli': ('BROC-001', '🥦'), 'Shanghai bok choy': ('BOKC-001', '🥬'), 'Wuhu green pepper': ('PEPR-001', '🫑'),
       'Xixia shiitake': ('SHII-001', '🍄')}
GREEN, GREY, AMBER, RED = '#2f6f4f', '#9a9a9a', '#c08a2e', '#b04a4a'
POL_COL = {'Store practice': GREY, 'Twin lot at store price': '#8a5cc2', 'Deterministic twin': AMBER,
           'Stochastic twin (fixed plan)': '#5b8fb9', 'Twin + autonomous agent': GREEN}

st.set_page_config(page_title='FreshTwin Daily - digital twin for perishable food', page_icon='🥦', layout='wide')
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#1f5c3d,#3f8f4f 60%,#7fb24a);color:#fff;border-radius:18px;padding:22px 26px;margin-bottom:8px}
.hero h1{color:#fff;margin:0 0 4px 0;font-size:2.1rem}.hero p{margin:2px 0;opacity:.95}
.badge{display:inline-block;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);border-radius:14px;
padding:3px 11px;margin:8px 6px 0 0;font-size:.82rem}
.card{border:1px solid #e4e4e4;border-radius:14px;padding:14px 16px;background:#fff}
.esl{background:#0f1720;color:#e8f5e9;border-radius:12px;padding:14px 18px;font-family:monospace}
.esl .p{font-size:2.2rem;color:#a5e8b0}.muted{color:#6b6b6b;font-size:.85rem}
</style>""", unsafe_allow_html=True)


def money(x): return f"{x:,.2f}"
def pct(x): return '–' if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


# ------------------------------------------------------------------------------------------------------- sidebar
st.sidebar.markdown('<div style="font-size:1.7rem">🥦 🥕 🍅 🥬 🍆 🫑</div>', unsafe_allow_html=True)
st.sidebar.title('Inputs')
st.sidebar.subheader('Run')
policy = st.sidebar.selectbox('Decision policy in the test period', POLICIES, index=POLICIES.index('Twin + autonomous agent'))
c_a, c_b = st.sidebar.columns(2)
seed = int(c_a.number_input('Random seed', 0, 9999, 7))
warmup = int(c_b.number_input('Warm-up days', 60, 730, 365, help='The store runs its usual practice while the twin '
                                                                 'collects data; at the end the twin estimates its inputs and takes control.'))
test = int(st.sidebar.number_input('Test days (twin in control)', 14, 365, 180))

with st.sidebar.expander('Simulated store (ground truth)'):
    sku = st.selectbox('Item', list(PRESETS), index=list(PRESETS).index('Broccoli'))
    d = PRESETS[sku]
    a_mult = st.slider('True demand level (× calibrated)', 0.6, 1.4, 1.0, 0.05)
    lam_true = st.number_input('True deterioration rate at 4 °C (per day)', 0.01, 2.0, float(d['lam']), format='%.3f')
    q10_true = st.number_input('True Q10 of deterioration', 1.0, 4.0, 2.0, 0.1)
    noise = st.slider('Day-to-day demand variability (log sd)', 0.05, 0.8, round(float(d['cv']), 2), 0.01,
                      help='Default: the coefficient of variation of the item\'s forecast errors in the article (Table 5).')
    rho = st.slider('Persistence of demand (AR coefficient)', 0.0, 0.9, 0.5, 0.05)
    weekend = st.slider('Weekend uplift', 0.0, 0.5, 0.15, 0.05)
    buffer = st.slider('Store practice: safety margin on last week\'s mean sales', 0.0, 0.6, 0.2, 0.05)
    st.markdown('**Events in the test period** (day 0 = first test day; −1 = none)')
    e1, e2 = st.columns(2)
    shift_day = int(e1.number_input('Demand shift: day', -1, 364, 60)); shift_pct = e2.number_input('size (%)', -60, 100, -25) / 100
    cost_day = int(e1.number_input('Wholesale-cost shift: day', -1, 364, 120)); cost_pct = e2.number_input('size (%) ', -50, 100, 15) / 100
    cold_day = int(e1.number_input('Cold-chain failure: day', -1, 364, 90)); cold_len = int(e2.number_input('days', 0, 30, 3))
    cold_temp = st.number_input('Chiller temperature during the failure (°C)', 4.0, 20.0, 10.0, 0.5)

with st.sidebar.expander('Twin model (assumed parameters)'):
    b_ = st.number_input('Price slope b (kg/day per CNY)', 0.01, 50.0, float(d['b']), format='%.3f')
    k_ = st.number_input('Lot-age effect k (per day)', -1.0, 1.0, float(d['k']), format='%.3f')
    beta_ = st.number_input('Display effect β (per day)', 0.0, 1.0, float(d['beta']), format='%.3f')
    q10_ = st.number_input('Assumed Q10', 1.0, 4.0, 2.0, 0.1)
    C4_ = st.number_input('Cost of a lost sale (CNY/kg)', 0.0, 50.0, float(d['C4']), format='%.3f')
    v_ = st.number_input('Net value of a leftover kg (CNY)', -10.0, 10.0, 0.0, format='%.2f')
    p1, p2 = st.columns(2)
    plo_ = p1.number_input('Lowest price', 0.1, 100.0, float(d['plo']), format='%.2f')
    phi_ = p2.number_input('Highest price', 0.1, 100.0, float(d['phi']), format='%.2f')

with st.sidebar.expander('Supplier all-units discount schedule'):
    c1_ = st.number_input('Wholesale price without discount (CNY/kg)', 0.1, 100.0, float(d['costs'][0]), format='%.3f')
    s1, s2 = st.columns(2)
    q1_ = s1.number_input('First break (kg)', 1.0, 10000.0, float(d['breaks'][1])); d1_ = s2.number_input('discount (%)', 0.0, 60.0, 5.0) / 100
    q2_ = s1.number_input('Second break (kg)', 1.0, 10000.0, float(d['breaks'][2])); d2_ = s2.number_input('discount (%) ', 0.0, 60.0, 10.0) / 100

with st.sidebar.expander('Autonomous agent'):
    ck = st.number_input('CUSUM reference k (sd)', 0.1, 2.0, 0.5, 0.1)
    ch = st.number_input('CUSUM threshold h', 1.0, 20.0, 5.0, 0.5)
    ctol = st.number_input('Re-plan if wholesale price moves by more than (%)', 1.0, 50.0, 5.0, 0.5) / 100
    talarm = st.number_input('Cold-chain alarm above (°C, trading-hours mean)', 4.0, 15.0, 6.0, 0.5)
    hor = int(st.number_input('Periodic re-calibration every (days)', 7, 365, 28))
    mind = int(st.number_input('Days of new data before re-planning after a demand alarm', 3, 60, 14))

ev = lambda x: -1 if x < 0 else warmup + x
truth = StoreTruth(sku=sku, a=d['a'] * a_mult, b=d['b'], k=d['k'], beta=d['beta'], lam_ref=lam_true, c1=c1_, q1=q1_, d1=d1_,
                   q2=q2_, d2=d2_, plo=plo_, phi=phi_, p_store=d['pbar'], q_mean=d['q_mean_day'] * a_mult, Q10=q10_true,
                   C4=C4_, v=v_, noise_sd=noise, rho=rho, weekend=weekend, buffer=buffer, shift_day=ev(shift_day),
                   shift_pct=shift_pct, cost_day=ev(cost_day), cost_pct=cost_pct, cold_day=ev(cold_day), cold_len=cold_len,
                   cold_temp=cold_temp)
model = TwinModel(b=b_, k=k_, beta=beta_, Q10=q10_, C4=C4_, v=v_, plo=plo_, phi=phi_)
agent = AgentConfig(cusum_k=ck, cusum_h=ch, cost_tol=ctol, temp_alarm=talarm, horizon=hor, min_days_after_shift=mind)
cfg = json.dumps(dict(truth=asdict(truth), model=asdict(model), agent=asdict(agent), policy=policy, seed=seed, warmup=warmup,
                      test=test), sort_keys=True, default=float)

problems = []
if not q1_ < q2_: problems.append('The second break must be larger than the first.')
if not d1_ < d2_: problems.append('The second discount must be deeper than the first.')
if not plo_ < phi_: problems.append('The lowest price must be below the highest.')
if phi_ >= d['a'] * a_mult / d['b'] or d['a'] * a_mult + (b_ - d['b']) * d['pbar'] <= b_ * phi_:
    problems.append('Demand must be positive at the highest price.')
if plo_ <= max(v_, 0): problems.append('The lowest price must exceed the value of a leftover (Assumption A2).')
c_low = c1_ * (1 - max(d1_, d2_)) * (1 + min(cost_pct if cost_day >= 0 else 0, 0))
if v_ >= c_low: problems.append('The value of a leftover must be below the lowest wholesale price (Assumption A8).')
P_chk = S.SP(form='lin', a=d['a'], b=d['b'], k=k_, lam=lam_true, beta=beta_, i=0.2 / 365, h0=0.0, f=0.0, C4=C4_, v=v_,
             breaks=(0.0, np.inf), costs=(c_low,), plo=plo_, phi_=phi_, eps=np.ones(1))
if S.Lam(P_chk, 0, phi_) >= 0:
    problems.append('Condition (9) fails: at the highest price and the deepest discount a unit that is sure to be left over would '
                    'still earn money through the display effect, so the optimal lot is unbounded. Lower β or the highest price.')
if problems:
    for p_ in problems: st.error(p_)
    st.stop()


def new_twin():
    tw = Twin(truth, model, agent, policy, seed, warmup, test)
    tw.step(warmup); tw.prepare()
    return tw


if 'twin' not in st.session_state or st.session_state.get('cfg') is None:
    with st.spinner('Warm-up: the store runs its usual practice while the twin collects data…'):
        st.session_state.twin = new_twin(); st.session_state.cfg = cfg
tw = st.session_state.twin

st.sidebar.subheader('Advance the store')
b1, b2 = st.sidebar.columns(2)
go1 = b1.button('▶ +1 day', width='stretch'); go7 = b2.button('⏩ +7 days', width='stretch')
goend = st.sidebar.button('⏭ Run to the end of the test period', width='stretch')
if st.sidebar.button('↺ Restart with these settings', width='stretch', type='primary' if st.session_state.cfg != cfg else 'secondary'):
    with st.spinner('Restarting: warm-up and hand-over…'):
        st.session_state.twin = tw = new_twin(); st.session_state.cfg = cfg
    st.rerun()
if st.session_state.cfg != cfg:
    st.sidebar.warning('Settings changed. Press **Restart** to apply them.')
if go1 or go7 or goend:
    with st.spinner('The store trades; the twin observes, estimates and re-plans…'):
        tw.step(1 if go1 else 7 if go7 else tw.n - tw.t); tw.prepare()
    st.rerun()

# --------------------------------------------------------------------------------------------------- header + KPIs
code, icon = SKU.get(tw.tr.sku, ('SKU-001', '🥬'))
nxt = tw.prepare()
next_date = tw.world['dates'][min(tw.t, tw.n - 1)].date()
phase = {'warm-up': 'warm-up (store practice)', 'test': 'test (twin in control)', 'finished': 'finished'}[tw.phase]
st.markdown(f"""<div class="hero"><h1>FreshTwin Daily</h1>
<p><b>Digital twin for daily pricing and stocking of perishable food</b></p>
<p>Store S01 · SKU {code} ({tw.tr.sku.lower()}) · next decision {next_date} · day {tw.t} of {tw.n} · {phase} · {tw.policy}</p>
<span class="badge">Price-setting newsvendor inside</span><span class="badge">Certified optimiser (Algorithm 2)</span>
<span class="badge">Autonomous re-planning agent</span><span class="badge">Cold-chain aware</span>
<span class="badge">All-units discounts</span><span class="badge">Waste KPIs</span></div>""", unsafe_allow_html=True)
done = max(0, tw.t - tw.warmup)
st.progress(min(1.0, done / tw.test), text=f'Test period progress: {done} of {tw.test} days')
K = tw.kpis()
k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
k1.metric('Profit (CNY)', f"{K['profit']:,.0f}"); k2.metric('Waste %', pct(K['waste']))
k3.metric('Stock-out h %', pct(K['stockout_hours'])); k4.metric('Fill rate', pct(K['fill']))
k5.metric('Re-plans', K['replans']); k6.metric('Price changes', K['price_changes'])
k7.metric('Price CNY/kg', money(nxt[0]) if nxt else '–'); k8.metric('Order kg', f'{nxt[1]:.1f}' if nxt else '–')

df = pd.DataFrame([{k: v for k, v in r.items() if k != 'hourly'} for r in tw.recs])
if len(df):
    df['date'] = pd.to_datetime(df['date']); df['waste_share'] = (df.det + df.left) / df.lot.where(df.lot > 0)

tabs = st.tabs(['🥦 Overview', '📥 Inputs: data streams', '📤 Outputs: decisions & plan', '📈 Plots', '🧮 Optimiser explorer',
                '⚖️ Policy comparison', '📜 Agent log', 'ℹ️ About the model'])

# ---------------------------------------------------------------------------------------------------- overview
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        st.subheader('How the twin works')
        st.graphviz_chart("""digraph G { rankdir=TB; nodesep=0.35; ranksep=0.3; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#9bbf9b"];
 store [label="Physical store\\n(simulated)", fillcolor="#fde9d0"];
 data [label="Data streams\\nPOS sales & stock-out time,\\nsupplier price list, deliveries,\\nstocktake, waste, chiller sensor", fillcolor="#eef6ee"];
 est [label="State & parameter estimation\\ndemand from sales or stock-out time\\n(Lemma 2), a, lambda(T), weekdays, psi, F", fillcolor="#eef6ee"];
 agent [label="Autonomous agent\\nCUSUM demand, cost change,\\nhorizon, cold-chain rule", fillcolor="#e8f0fb"];
 opt [label="Optimisation engine\\nProp. 1 price, Prop. 2 z*,\\nAlgorithm 2 certificate,\\nCorollary 1 forecast scaling", fillcolor="#eef6ee"];
 chk [label="Checks\\ncondition (9), certificate gap,\\nprice range", fillcolor="#eef6ee"];
 dec [label="Decisions\\nprice p*, lot S = sigma z* m_t D(p*)", fillcolor="#d9efd9"];
 {rank=same; est; agent}
 store -> data -> est -> opt -> chk -> dec; est -> agent; agent -> opt [label=" re-plan?", fontsize=10]; dec -> store [label=" ESL / ERP", fontsize=10, constraint=false]; }""",
                          width='stretch')
        st.caption('Each morning the twin forecasts the day, orders a lot and sets the price; during the day the store '
                   'trades; at closing the data come back and the twin updates its estimates.')
    with right:
        last = tw.recs[-1] if tw.recs else None
        T_y = last['T_open'] if last else 4.0
        status = '✓ Cold chain normal' if T_y <= agent.temp_alarm else f'⚠ Cold-chain alarm: {T_y:.1f} °C yesterday'
        w28 = df.tail(28)
        st.markdown(f"""<div class="esl">{icon} {tw.tr.sku}<br><span class="muted">loose, per kg · electronic shelf label</span><br>
<span class="p">{money(nxt[0]) if nxt else '–'} CNY / kg</span><br><span class="muted">PRICE SET BY THE DIGITAL TWIN · UPDATED EACH MORNING</span></div>""",
                    unsafe_allow_html=True)
        st.write('')
        r1, r2 = st.columns(2)
        r1.metric('Order today', f'{nxt[1]:.1f} kg' if nxt else '–'); r2.metric('Next delivery', '06:00', help='Every morning, before the store opens at 07:00')
        if last:
            r1.metric('Sold yesterday', f"{last['sold']:.1f} kg"); r2.metric('Left at closing', f"{last['left']:.1f} kg")
            r1.metric('Spoiled yesterday', f"{last['det']:.1f} kg")
            r2.metric('Waste, last 28 days', pct((w28.det.sum() + w28.left.sum()) / w28.lot.sum()), help='Spoiled and unsold kg as a share of the kg bought')
        st.markdown(f"**Phase:** {phase} · **rule:** {nxt[2].get('rule') if nxt else '–'}")
        (st.success if status.startswith('✓') else st.warning)(status)

# ------------------------------------------------------------------------------------------------ data streams
with tabs[1]:
    st.subheader('Data streams received (physical → virtual)')
    if not tw.recs:
        st.info('No trading day yet.')
    else:
        last = tw.recs[-1]
        st.write(f"Most recent trading day: **{last['date'].date()}**")
        g1, g2 = st.columns(2)
        hrs = pd.DataFrame(dict(hour=[f'{OPEN_HOUR + h:02d}:00' for h in range(TRADING_HOURS)], sold=last['hourly']))
        hrs['state'] = ['in stock' if (h + 1) / TRADING_HOURS <= last['tau'] + 1e-9 or not last['stockout'] else 'out of stock'
                        for h in range(TRADING_HOURS)]
        g1.altair_chart(alt.Chart(hrs).mark_bar().encode(x=alt.X('hour', title=None, sort=None), y=alt.Y('sold', title='kg sold'),
                        color=alt.Color('state', scale=alt.Scale(domain=['in stock', 'out of stock'], range=[GREEN, RED]), title=None,
                                        legend=alt.Legend(orient='bottom'))).properties(height=250, title='POS: hourly sales, most recent day'),
                        width='stretch')
        tmp = pd.DataFrame(dict(hour=[f'{h:02d}:00' for h in range(24)], temp=tw.world['temp'][last['day']]))
        line = alt.Chart(tmp).mark_line(color='#5b8fb9', point=True).encode(x=alt.X('hour', sort=None, title=None),
                                                                            y=alt.Y('temp', title='°C', scale=alt.Scale(zero=False)))
        rule = alt.Chart(pd.DataFrame(dict(y=[agent.temp_alarm]))).mark_rule(color=RED, strokeDash=[4, 3]).encode(y='y')
        g2.altair_chart((line + rule).properties(height=250, title='Chiller temperature, last 24 h (dashed: alarm)'), width='stretch')
        t1c, t2c, t3c = st.columns(3)
        br, co = price_list(tw.tr, float(tw.world['cost_mult'][min(tw.t, tw.n - 1)]))
        t1c.markdown('**Supplier price list (today)**')
        t1c.dataframe(pd.DataFrame({'from kg': [f'{br[j]:g}' for j in range(3)], 'CNY/kg': [f'{c:.3f}' for c in co],
                                    'discount': ['–', f'{tw.tr.d1:.0%}', f'{tw.tr.d2:.0%}']}), hide_index=True, width='stretch')
        t2c.markdown('**Delivery / stocktake (last day)**')
        t2c.dataframe(pd.DataFrame({'item': ['delivered (kg)', 'sold (kg)', 'left at closing (kg)', 'stock-out at'],
                                    'value': [f"{last['lot']:.1f}", f"{last['sold']:.1f}", f"{last['left']:.1f}",
                                              (f"{OPEN_HOUR + last['tau_rec'] * TRADING_HOURS:05.2f} h" if last['stockout'] else 'no stock-out')]}),
                      hide_index=True, width='stretch')
        t3c.markdown('**Waste write-offs (last day)**')
        t3c.dataframe(pd.DataFrame({'item': ['spoiled during the day (kg)', 'unsold, removed at closing (kg)', 'value written off (CNY)'],
                                    'value': [f"{last['det']:.2f}", f"{last['left']:.2f}", f"{last['unit_cost'] * (last['det'] + last['left']):.2f}"]}),
                      hide_index=True, width='stretch')
        st.subheader('Estimated model inputs (virtual state)')
        if tw.est is None:
            st.info('The twin estimates its inputs when it takes control (end of warm-up).')
        else:
            e = tw.est
            f_ = 1 + (tw.tr.shift_pct if 0 <= tw.tr.shift_day < tw.t else 0); p_ = tw.recs[-1]['price']
            a_true = f_ * (tw.tr.a - tw.tr.b * p_) + tw.m.b * p_      # the intercept that gives the true mean demand at p_
            st.dataframe(pd.DataFrame({
                'input': ['demand intercept a (kg/day)', 'deterioration λ at 4 °C (per day)', 'persistence ψ of the demand factor',
                          'variability of forecast errors (CV of F)', 'weekday factors (Mon…Sun)', 'days used'],
                'twin estimate': [f"{e['a_hat']:.2f}", f"{e['lam_ref']:.3f}", f"{e['psi']:.2f}", f"{e['cv']:.2f}",
                                  ' '.join(f'{x:.2f}' for x in e['dow']), f"{e['n_days']}"],
                'simulated truth': [f'{a_true:.2f}',
                                    f'{tw.tr.lam_ref:.3f}', f'AR {tw.tr.rho:.2f} (log scale)', '–', f'weekend +{tw.tr.weekend:.0%}', '–']}),
                hide_index=True, width='stretch')
            st.caption('The simulated truth is shown only to check the twin; the twin never reads it. After a demand shift the '
                       'true a is the intercept that gives the true mean demand at the latest price, because the shift scales '
                       'the whole demand curve while the twin keeps the slope b.')
        st.subheader('Raw tables')
        which = st.selectbox('Table', ['Daily records', 'Plans', 'Agent log'])
        tab_df = (df if which == 'Daily records' else pd.DataFrame([asdict(p_) for p_ in tw.plans]) if which == 'Plans'
                  else pd.DataFrame(tw.log))
        st.dataframe(tab_df, width='stretch', height=260)
        st.download_button('Download daily summary (CSV)', df.to_csv(index=False).encode(), 'freshtwin_daily.csv', 'text/csv')

# ------------------------------------------------------------------------------------------------------- outputs
with tabs[2]:
    st.subheader('Decisions for the next trading day')
    if tw.phase == 'finished':
        st.info('The test period is over. Restart to run again.')
    elif tw.t < tw.warmup or tw.plan is None:
        st.info('No optimisation plan (warm-up or store-practice policy): the store follows its usual rule. '
                f"Next: price {money(nxt[0])} CNY/kg, order {nxt[1]:.1f} kg.")
    else:
        pl = tw.plan; info = nxt[2]
        o1, o2, o3, o4 = st.columns(4)
        o1.metric('Price (to shelf labels)', f'{money(nxt[0])} CNY/kg'); o2.metric('Order (to ERP)', f'{nxt[1]:.1f} kg')
        o3.metric('Stocking factor z*', f"{info.get('z', np.nan):.3f}"); o4.metric("Forecast of today's demand factor", f"{info.get('forecast', np.nan):.2f}")
        st.write(f"Expected profit today: **{money(info.get('exp_profit', np.nan))} CNY** · deterioration rate used "
                 f"{info.get('lam_used', np.nan):.3f}/day · rule: {info.get('rule')}")
        st.markdown('**Current plan**')
        st.dataframe(pd.DataFrame([{'made on day': pl.day, 'reason': pl.reason, 'price p*': round(pl.p, 3), 'z* (average day)': round(pl.z, 3),
                                    'expected profit (average day)': round(pl.val, 2), 'certificate gap': f'{pl.gap:.0e}' if np.isfinite(pl.gap) else '– (price fixed)',
                                    'a estimate': round(pl.a_hat, 2), 'λ nominal': round(pl.lam_nominal, 3),
                                    'CV of F': round(pl.cv, 2), 'wholesale price': round(pl.c1, 3)}]), hide_index=True, width='stretch')
        P9 = tw._P(tw.est['a_hat'], tw.m.b, pl.lam_nominal, [1.0], tw.t); lam9 = float(S.Lam(P9, len(P9.costs) - 1, P9.phi_))
        st.caption(f'Checks: condition (9) {"holds" if lam9 < 0 else "FAILS"} (a unit sure to be left over changes the profit by {lam9:.2f} '
                   f'CNY at the highest price and deepest discount) · price inside [{tw.m.plo:g}, {P9.phi_:.4g}] CNY/kg'
                   + (' and at its upper limit, so read it as an upper bound' if pl.p >= P9.phi_ - 0.005 else ''))
        st.markdown('**Plan for the next 7 days** (the forecast decays towards the weekday pattern; the plan price is kept and the lot '
                    'follows the forecast, Corollary 1)')
        rows = []; r_last = tw.last_r
        for h in range(7):
            t_ = tw.t + h
            if t_ >= tw.n: break
            wd = tw.world['dates'][t_].dayofweek
            m_ = tw.est['dow'][wd] * (1 + tw.est['psi'] ** (h + 1) * (r_last - 1))
            P_ = tw._P(m_ * tw.est['a_hat'], m_ * tw.m.b, pl.lam_nominal, [1.0] if tw.policy == 'Deterministic twin' else tw.est['F'], tw.t)
            o_ = best_at_price(P_, pl.p)
            rows.append({'date': tw.world['dates'][t_].date(), 'weekday': tw.world['dates'][t_].day_name()[:3], 'forecast factor': round(m_, 2),
                         'price': round(pl.p, 2), 'order kg': round(o_['lot'], 1), 'expected profit': round(o_['val'], 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption('As long as no quantity break binds, the best price and stocking factor are the same on every day. When the lot '
                   'sits on a break, the stocking factor differs from the plan, and the best price could change as well.')
        st.markdown('**Is the next discount tier worth reaching through a larger lot?** (Propositions 4–5, average day, at the plan price)')
        P0 = tw._P(tw.est['a_hat'], tw.m.b, pl.lam_nominal, tw.est['F'], tw.t)
        P1 = S.single_cost(P0); base = best_at_price(P1, pl.p); out = []
        for q_, d_ in ((tw.tr.q1, tw.tr.d1), (tw.tr.q2, tw.tr.d2)):
            if q_ > base['lot'] > 1e-6:
                th = S.thresholds(P0, q_, fixed_price=pl.p)
                zq = q_ / (float(P1.D(pl.p)) * P1.s)
                out.append({'break (kg)': f'{q_:g}', '× best lot': f"{q_ / base['lot']:.2f}", 'offered': f'{d_:.0%}', 'break-even d_L': pct(th['dL']),
                            'mean-demand plan d_det': pct(same_quantity_threshold(P0, q_, pl.p)), 'all extra units wasted d_od': pct(th['dL_od']),
                            'left over at the break': pct(S.evaluate(P1, pl.p, zq, 0)['left_share']), 'worth it?': 'yes' if d_ >= th['dL'] else 'no'})
        if out:
            st.dataframe(pd.DataFrame(out), hide_index=True, width='stretch')
            st.caption('d_L: smallest discount at which raising the lot to the break pays when demand is uncertain. d_det: what a plan '
                       'based on mean demand would ask for the same quantity, starting from its own mean-demand lot; it is usually too '
                       'high but can be too low. d_od: the rule that treats every unit above the best lot as waste; it is never below '
                       'd_L (Proposition 5). Left over: share of the lot unsold at closing. Where demand is elastic, a price cut '
                       'combined with a larger stocking factor can need a smaller discount (article, Section 7.3).')
        elif base['lot'] > 1e-6:
            st.write('The lot already reaches the deepest tier.')
        else:
            st.write('At the plan price no purchase pays without a discount.')

# -------------------------------------------------------------------------------------------------------- plots
with tabs[3]:
    if len(df) == 0:
        st.info('No data yet.')
    else:
        span = st.radio('Show', ['Test period', 'All days'], horizontal=True)
        dd = df[df.phase == 'test'] if span == 'Test period' and (df.phase == 'test').any() else df
        dd = dd.copy(); dd['profit_7d'] = dd.profit.rolling(7, min_periods=1).mean(); dd['cum_profit'] = dd.profit.cumsum()
        ax = dict(format='%d %b', labelAngle=0)
        if len(dd) <= 21:
            ax['tickCount'] = {'interval': 'day', 'step': 1 if len(dd) <= 10 else 3}
        x = alt.X('date:T', title=None, axis=alt.Axis(**ax))
        st.altair_chart(alt.layer(alt.Chart(dd).mark_line(color='#b9d8b9').encode(x=x, y=alt.Y('profit', title='CNY per day')),
                                  alt.Chart(dd).mark_line(color=GREEN).encode(x=x, y='profit_7d')).properties(height=220, title='Daily profit and 7-day mean'),
                        width='stretch')
        long = dd.melt('date', ['lot', 'sold', 'demand'], var_name='series', value_name='kg')
        long['series'] = long.series.map({'lot': 'ordered', 'sold': 'sold', 'demand': 'true demand (potential)'})
        st.altair_chart(alt.Chart(long).mark_line().encode(x=x, y=alt.Y('kg', title='kg per day'),
                        color=alt.Color('series', title=None, scale=alt.Scale(range=[GREEN, GREY, AMBER]), legend=alt.Legend(orient='bottom')))
                        .properties(height=230, title='Orders, sales and demand'), width='stretch')
        c_1, c_2 = st.columns(2)
        c_1.altair_chart(alt.Chart(dd).mark_line(color=GREEN, interpolate='step-after').encode(x=x, y=alt.Y('price', title='CNY/kg', scale=alt.Scale(zero=False), axis=alt.Axis(format='.2f')))
                         .properties(height=200, title='Price'), width='stretch')
        c_2.altair_chart(alt.Chart(dd).mark_line(color=RED).encode(x=x, y=alt.Y('waste_share', title='share of the lot', axis=alt.Axis(format='%')))
                         .properties(height=200, title='Waste (spoiled + left over)'), width='stretch')
        if 'theta_hat' in dd and dd.theta_hat.notna().any():
            v = dd[dd.theta_hat.notna()].melt('date', ['theta_true', 'theta_hat'], var_name='s', value_name='kg')
            v['s'] = v.s.map({'theta_true': 'true demand scale', 'theta_hat': 'twin estimate (from sales or stock-out time)'})
            c_1.altair_chart(alt.Chart(v).mark_line().encode(x=x, y=alt.Y('kg', title='kg/day'), color=alt.Color('s', title=None,
                             scale=alt.Scale(range=[GREY, GREEN]), legend=alt.Legend(orient='bottom', labelLimit=320)))
                             .properties(height=220, title='Demand recovered from censored sales (lines overlap when exact)'), width='stretch')
            cu = dd[dd.cusum_plus.notna()].melt('date', ['cusum_plus', 'cusum_minus'], var_name='side', value_name='S')
            cu['side'] = cu.side.map({'cusum_plus': 'upward', 'cusum_minus': 'downward'})
            ru = alt.Chart(pd.DataFrame(dict(y=[agent.cusum_h]))).mark_rule(color=RED, strokeDash=[4, 3]).encode(y='y')
            c_2.altair_chart((alt.Chart(cu).mark_line().encode(x=x, y=alt.Y('S', title='CUSUM statistic'), color=alt.Color('side', title=None, scale=alt.Scale(range=[AMBER, '#5b8fb9']),
                              legend=alt.Legend(orient='bottom'))) + ru).properties(height=220, title='Agent: demand CUSUM (dashed: threshold)'),
                             width='stretch')
        c_3, c_4 = st.columns(2)
        ra = alt.Chart(pd.DataFrame(dict(y=[agent.temp_alarm]))).mark_rule(color=RED, strokeDash=[4, 3]).encode(y='y')
        c_3.altair_chart((alt.Chart(dd).mark_line(color='#5b8fb9').encode(x=x, y=alt.Y('T_open', title='°C', scale=alt.Scale(zero=False))) + ra)
                         .properties(height=200, title='Chiller temperature in trading hours (dashed: alarm)'), width='stretch')
        c_4.altair_chart(alt.Chart(dd).mark_line(color=RED).encode(x=x, y=alt.Y('lam_true', title='per day', scale=alt.Scale(zero=False)))
                         .properties(height=200, title='True deterioration rate λ(T) (hidden from the twin)'), width='stretch')

# --------------------------------------------------------------------------------------------- optimiser explorer
with tabs[4]:
    if tw.est is None:
        st.info('Available after the hand-over (end of warm-up).')
    else:
        e = tw.est; lam_nom = lam_at(e['lam_ref'], tw.m.Q10, e['T_nominal'])
        P = tw._P(e['a_hat'], tw.m.b, lam_nom, e['F'], min(tw.t, tw.n - 1)); Pd = S.deterministic(P)
        st.write('The optimisation problem the twin solves, with its current estimates (average day, m = 1).')
        p_x = st.slider('Price (CNY/kg)', float(tw.m.plo), float(P.phi_), float(min(tw.plan.p if tw.plan else tw.tr.p_store, P.phi_)),
                        step=float((P.phi_ - tw.m.plo) / 200))
        o, od = best_at_price(P, p_x), best_at_price(Pd, p_x); od_real = S.evaluate(P, p_x, od['z'])
        x1, x2, x3 = st.columns(3)
        x1.metric('Optimal lot at this price', f"{o['lot']:.1f} kg", f"z* = {o['z']:.3f}", delta_color='off')
        x2.metric('Expected profit', f"{money(o['val'])} CNY")
        x3.metric('Deterministic plan (actual)', f"{money(od_real['val'])} CNY", f"predicts {money(od['val'])}", delta_color='off')
        zs = np.linspace(0.2, max(2.0, 1.3 * o['z']), 101)
        cur = pd.DataFrame([dict(z=z_, profit=S.profit_true(P, p_x, z_)[0], model='Demand varies (twin)') for z_ in zs] +
                           [dict(z=z_, profit=S.profit_true(Pd, p_x, z_)[0], model='Deterministic model') for z_ in zs])
        st.altair_chart((alt.Chart(cur).mark_line(strokeWidth=2.5).encode(x=alt.X('z', title='Stocking factor z'), y=alt.Y('profit', title='CNY per day'),
                         color=alt.Color('model', title=None, scale=alt.Scale(domain=['Demand varies (twin)', 'Deterministic model'], range=[GREEN, GREY]),
                                         legend=alt.Legend(orient='bottom', labelLimit=300)))
                         + alt.Chart(pd.DataFrame(dict(z=[o['z']]))).mark_rule(strokeDash=[4, 3]).encode(x='z')).properties(height=300),
                        width='stretch')
        ps = np.linspace(tw.m.plo, P.phi_, 41)
        prof = pd.DataFrame([dict(price=p_, profit=best_at_price(P, p_)['val']) for p_ in ps])
        st.markdown('**Best expected profit against the price** (lot optimised at each price)')
        st.altair_chart(alt.Chart(prof).mark_line(color=GREEN).encode(x=alt.X('price', title='Price (CNY/kg)'), y=alt.Y('profit', title='CNY per day'))
                        .properties(height=240), width='stretch')
        st.caption('Joint optima at the edge of the price range should be read as bounds: the price response is trusted only '
                   'within the observed range (article, Sections 7.5 and 9).')

# ---------------------------------------------------------------------------------------------- policy comparison
@st.cache_data(show_spinner=False, max_entries=20)
def run_comparison(cfg_json):
    c = json.loads(cfg_json)
    res = compare(StoreTruth(**c['truth']), TwinModel(**c['model']), AgentConfig(**c['agent']), c['seed'], c['warmup'], c['test'])
    k = {p_: tw_.kpis() for p_, tw_ in res.items()}
    series = pd.concat([pd.DataFrame(dict(date=[r['date'] for r in tw_.recs if r['phase'] == 'test'],
                                          profit=[r['profit'] for r in tw_.recs if r['phase'] == 'test'], policy=p_)) for p_, tw_ in res.items()])
    return k, series


with tabs[5]:
    st.subheader('Compare decision policies on the same simulated store')
    st.write('Each policy runs on identical demand, temperatures, prices and events (same seed), after the same warm-up.')
    if st.button('Run comparison') or st.session_state.get('cmp_cfg') == cfg:
        with st.spinner('Running five policies over the test period (30–90 s)…'):
            kk, ser = run_comparison(cfg)
        st.session_state.cmp_cfg = cfg
        base = kk['Store practice']['profit']
        tab = pd.DataFrame([{'policy': p_, 'profit (CNY)': round(v['profit']), 'gain over store practice': pct(v['profit'] / base - 1) if base else '–',
                             'waste': pct(v['waste']), 'stock-out hours': pct(v['stockout_hours']), 'fill rate': pct(v['fill']),
                             're-plans': v['replans'], 'price changes': v['price_changes']} for p_, v in kk.items()])
        st.dataframe(tab, hide_index=True, width='stretch')
        ser = ser.sort_values('date'); ser['cumulative profit'] = ser.groupby('policy').profit.cumsum()
        st.altair_chart(alt.Chart(ser).mark_line().encode(x=alt.X('date:T', title=None, axis=alt.Axis(format='%d %b', labelAngle=0)), y=alt.Y('cumulative profit', title='CNY'),
                        color=alt.Color('policy', title=None, scale=alt.Scale(domain=list(POL_COL), range=list(POL_COL.values())),
                                        legend=alt.Legend(orient='bottom', labelLimit=300))).properties(height=320, title='Cumulative profit in the test period'),
                        width='stretch')
        st.caption('Store practice keeps the usual price and orders (1 + margin) × last week\'s mean sales. The twin lot at store '
                   'price keeps that price and orders the optimal lot (Proposition 2, Corollary 1). The deterministic twin uses the same '
                   'estimates and optimiser with ε ≡ 1 (it stocks the forecast mean). The stochastic twin keeps the plan made at '
                   'hand-over; the agent re-plans on demand, cost, horizon and cold-chain triggers.')
        st.info('One seed is one simulated history. Over the 30 seeds of the article (broccoli, Section 8.3), planning with the demand '
                'distribution instead of its mean adds 0.3% to the profit in a stationary store and 4.8% with the three events. '
                'The twin\'s lot at the store\'s price earns 24.0% and 25.9% more than store practice; with events it earns more in 29 '
                'of the 30 seeds, and the default seed 7 is the exception. '
                'The agent lowers the waste share with events from 23.2% to 21.0%, but its profit equals that of the fixed plan on '
                'average (+0.1%, between −7.3% and +6.9%).')

# ------------------------------------------------------------------------------------------------------ agent log
with tabs[6]:
    st.subheader('Agent log')
    if not tw.log:
        st.info('No events yet.')
    else:
        st.dataframe(pd.DataFrame(tw.log).iloc[::-1], hide_index=True, width='stretch')
    if tw.plans:
        st.markdown('**Plans**')
        pl = pd.DataFrame([asdict(p_) for p_ in tw.plans]).iloc[::-1]
        pl = pl.assign(gap=pl.gap.map(lambda g: f'{g:.0e}' if np.isfinite(g) else '–'), j=pl.j + 1).round(dict(p=2, z=3, val=2, a_hat=2, lam_ref=4, lam_nominal=4, psi=2, cv=2, c1=3))
        pl = pl.rename(columns=dict(day='day', reason='reason', p='price p*', z='z*', val='expected profit', gap='certificate gap', j='bracket',
                                    a_hat='a estimate', lam_ref='λ at 4 °C', lam_nominal='λ nominal', psi='ψ', cv='CV of F', c1='wholesale price'))
        st.dataframe(pl, hide_index=True, width='stretch', column_config={'reason': st.column_config.TextColumn(width='medium')})

# ---------------------------------------------------------------------------------------------------------- about
with tabs[7]:
    st.subheader('The optimisation model inside the twin')
    st.write('Within the trading day (one period, t ∈ [0, 1]) the stock follows')
    st.latex(r"\frac{dI}{dt}=-\lambda I-\varepsilon D(p)e^{kt}-\beta I\quad (I>0),\qquad D(p)=a-bp,\qquad S=\sigma z D(p)")
    st.write('with lost sales after a stock-out and leftovers removed at closing. The expected profit of bracket j is')
    st.latex(r"\Pi_j(p,z)=D(p)\{pA(z)-B_j(z)\}-K,\qquad p_j^\circ(z)=\tfrac12\Big(\tfrac ab+\tfrac{B_j(z)}{A(z)}\Big)\ \ \text{(Proposition 1)}")
    st.write('For a given price the profit is concave in z with the critical-fractile condition of Proposition 2; '
             'Algorithm 2 certifies the joint optimum over all discount brackets within a relative tolerance of 10⁻⁶. By '
             'Corollary 1 a forecast m_t only scales the lot as long as no quantity break or capacity limit binds, so each morning the '
             'twin orders S_t = σ z* m_t D(p*); if a break binds, it projects the lot onto the best discount bracket at p*.')
    st.markdown("""
| Inputs (from the store) | Used for | Outputs (to the store) |
|---|---|---|
| POS sales by hour, price, stock-out time | demand scale θ of each day (Lemma 2): from the units sold, or θ = S/S̃(τ) if the stock runs out at τ | selling price p* (shelf labels) |
| Supplier price list and discount tiers | unit costs c_j, breaks q_j | order S_t (purchase order) |
| Deliveries and stocktake | lot, leftovers | stocking factor z*, bracket |
| Waste write-offs and chiller temperature | λ(T) = λ_ref·Q10^((T−4)/10) | certificate gap, break-even discounts (Props. 4–5) |
| Calendar | weekday factors, previous-day forecast m_t | alerts: demand shift, cost shift, cold chain |
""")
    st.markdown("""**Estimation.** At hand-over (and at each re-calibration) the twin estimates λ_ref from the spoilage records,
the demand intercept a from the recovered demand scales, weekday factors, the persistence ψ of the demand factor and the
empirical distribution F of the previous-day forecast errors (the shock distribution of the article). The price slope b,
k, β and Q10 are assumed known. If the model holds, stock-outs do not bias these estimates downwards.

**Agent rules.** Each evening the agent standardises the log forecast error and updates a two-sided CUSUM; on an
alarm it waits for 14 days of new data (adjustable), re-estimates a on the data since the estimated change point and
re-plans. It also re-plans when the 3-day mean wholesale price moves by more than the tolerance and every 28 days
(adjustable), when it re-estimates all inputs; after a detected shift it uses only the data since the shift, and for the
first 60 of these days it re-estimates a alone. After a cold-chain alarm it orders with λ(T) at the observed temperature.

**Why re-planning adds little profit here.** The previous-day forecast already passes the fraction ψ of a lasting change in
demand on to the lot (0.32–0.67 at the hand-over in the article, mean 0.49). The best price stays at or near the upper limit
of the price range. A new plan therefore acts mainly on the lot, and near the optimum the expected profit is flat in the lot.
Re-planning may matter more where the best price lies inside the range, as for shiitake; the article has not tested this.

**Limitations.** The store is simulated and follows the model's structure, so a run tests the data pipeline, estimation
and re-planning logic, not the model's validity for a real store. Parameter values are the article's calibration and
illustrative assumptions. The price response is trusted only within the price range, and a recommended price at the upper
limit should be read as an upper bound. The closed-loop results of the article are for broccoli; the other three vegetables
use the calibration of Table 6 in the same simulated store, and shiitake is the least certain of them.

**Article.** *A price-setting newsvendor model for deteriorating items under all-units quantity discounts: Break-even
discounts, certified optimisation and a digital twin calibrated to fresh vegetables* (submitted manuscript). Numbers of
propositions, conditions, tables and sections in this app refer to that manuscript.""")
