# FreshTwin Daily

A closed-loop digital twin for the daily pricing and stocking of a perishable item. It accompanies the article
*A price-setting newsvendor model for deteriorating items under all-units quantity discounts: Break-even discounts, certified optimisation and a digital twin calibrated to fresh vegetables*.

Every simulated day the twin

1. receives the store's data streams: hourly POS sales with the stock-out time, the supplier price list, deliveries and
   stocktake, waste write-offs and the chiller temperature;
2. updates its estimates: the uncensored demand of the day (Lemma 2: from sales, or from the stock-out time), the demand
   intercept *a*, the deterioration rate λ(T) = λ_ref·Q10^((T−4)/10), weekday factors, the persistence ψ of the demand
   factor and the empirical distribution F of forecast errors;
3. solves the article's model: closed-form price (Proposition 1), optimal stocking factor (Proposition 2), certified
   joint optimum over the discount brackets (Algorithm 2), forecast scaling of the lot (Corollary 1, as long as no
   quantity break or capacity limit binds) and break-even discounts (Propositions 4–5);
4. sends the decisions back to the store: the shelf price and the order S_t = σ·z*·m_t·D(p*), projected onto the best
   discount bracket;
5. runs an autonomous agent that re-plans on a demand shift (two-sided CUSUM), a wholesale-price change, a periodic
   horizon, and a cold-chain alarm.

The physical store is simulated (lognormal AR(1) demand factor, weekday uplift, temperature-dependent deterioration,
noisy wholesale prices and optional events: a demand shift, a cost shift and a cold-chain failure). The simulated truth
is shown only to check the twin; the twin never reads it.

## Tabs

| Tab | Content |
|---|---|
| Overview | Loop diagram, electronic shelf label, today's order, yesterday's sales, waste and cold-chain status |
| Inputs: data streams | Hourly POS, 24 h chiller temperature, supplier price list, stocktake, waste, estimates vs truth, raw tables, CSV download |
| Outputs: decisions & plan | Today's price and lot, current plan with certificate gap, condition (9), 7-day plan, break-even discounts of the next tiers |
| Plots | Profit, orders/sales/demand, price, waste, recovered demand, CUSUM, temperature and λ(T) |
| Optimiser explorer | Expected profit against z at any price (stochastic vs deterministic) and the best profit against the price |
| Policy comparison | Store practice, twin lot at store price, deterministic twin, stochastic twin (fixed plan) and twin + agent on the same seed |
| Agent log | Every trigger, its detail and the action taken; all plans |
| About the model | Equations, inputs/outputs, rules and limitations |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11–3.13. `python test_twin.py` checks the estimation, the policy ordering on three seeds, the thresholds of the
mean-demand plan against Table 8 of the article, the input checks and every tab and button of the app (about 5 minutes).

## Put it online (Streamlit Community Cloud, free)

1. Create a **public** GitHub repository (for example `freshtwin-daily`) and upload the contents of this folder
   (keep the folder structure: `app.py`, `requirements.txt`, `.streamlit/`, `data/`, `model/`, `twin/`).
2. Go to <https://share.streamlit.io>, sign in with GitHub, choose **Create app → Deploy a public app from GitHub**.
3. Select the repository, branch `main`, main file `app.py`; under *Advanced settings* choose Python 3.12.
4. Optionally set a custom sub-domain (for example `freshtwin-daily.streamlit.app`) and click **Deploy**.

The app starts in about two minutes. Free apps go to sleep after some days without visitors and wake up on the next
visit.

## Files

```
app.py                 Streamlit interface
twin/world.py          simulated store (ground truth): demand, temperature, prices, events, one trading day
twin/estimation.py     uncensored demand, λ_ref, a, weekday factors, ψ, F
twin/engine.py         twin, policies, autonomous agent, KPIs, policy comparison
model/stoch.py         the article's model and certified optimiser (Algorithm 2)
data/presets.json      calibrated parameters of the four vegetables (derived data, no raw sales)
test_twin.py           tests
```

## Results with the default settings (broccoli, seed 7, 365 warm-up days, 180 test days, with events)

| Policy | Profit (CNY) | Waste | Fill rate |
|---|---|---|---|
| Store practice | 2,835 | 18.1% | 80.2% |
| Twin lot at store price | 2,758 | 21.0% | 87.5% |
| Deterministic twin | 7,596 | 28.1% | 93.0% |
| Stochastic twin (fixed plan) | 8,169 | 25.4% | 91.3% |
| Twin + autonomous agent | 8,586 | 19.4% | 85.2% |

One seed is one simulated history. The article reports 30 seeds (Section 8.3, Table 11; `twin_experiment.py` in its
supplementary material):

- Planning with the demand distribution instead of its mean earns 0.3% more in a stationary store and 4.8% more with the
  three events.
- The twin's lot at the store's price earns 24.0% (stationary) and 25.9% (events) more than store practice. With events
  it earns more in 29 of the 30 seeds; seed 7, shown above, is the exception.
- With events, the agent lowers the waste share from 23.2% to 21.0%, but its profit equals that of the fixed plan on
  average (+0.1%, between −7.3% and +6.9%). The previous-day forecast already passes part of a lasting change in demand
  (the fraction ψ, 0.32–0.67 at the hand-over) on to the lot; the best price stays at or near the upper limit of the
  price range; and near the optimum the expected profit is flat in the lot.

"Store practice" is a simple baseline (the store's mean price and an order of 1.2 × last week's mean sales), not a
description of any real store.

## Reading the break-even discounts

The table in *Outputs: decisions & plan* gives three thresholds for reaching a discount tier through a larger lot at the
plan price:

| Threshold | Meaning |
|---|---|
| d_L | smallest discount at which the larger lot pays when demand is uncertain (Proposition 4) |
| d_det | what a plan based on mean demand asks for the same quantity, starting from its own mean-demand lot; it can be above or below d_L (Section 7.3) |
| d_od | the rule that treats every unit above the best lot as waste; never below d_L (Proposition 5) |

## Limitations

The store is simulated and follows the model's structure, so a run tests the data pipeline, the estimation and the
re-planning logic, not the model's validity for a real store. Parameter values are the article's calibration and
illustrative assumptions; the price response is trusted only within the observed price range, and a price at the upper limit
should be read as an upper bound. The article's closed-loop results are for broccoli. The other three vegetables use their
calibration (Table 6) in the same simulated store; shiitake is the least certain of them.
