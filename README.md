# FreshTwin Daily

A closed-loop digital twin for the daily pricing and stocking of a perishable item. It accompanies the article
*A price-setting newsvendor model for deteriorating items under all-units quantity discounts: Break-even discounts, certified optimisation and a digital twin calibrated to fresh vegetables*.

Every simulated day the twin

1. receives the store's data streams: hourly POS sales with the stock-out time, the supplier price list, deliveries and
   stocktake, waste write-offs and the chiller temperature;
2. updates its estimates: the uncensored demand of the day (from sales, or from the stock-out time), the demand
   intercept *a*, the deterioration rate λ(T) = λ_ref·Q10^((T−4)/10), weekday factors, the persistence ψ of the demand
   factor and the empirical distribution F of forecast errors;
3. solves the article's model: closed-form price (Proposition 1), optimal stocking factor (Proposition 2), certified
   joint optimum over the discount brackets (Algorithm 2), forecast scaling of the lot (Corollary 1) and break-even
   discounts (Propositions 4–5);
4. sends the decisions back to the store: the shelf price and the order S_t = σ·z*·m_t·D(p*);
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
| Outputs: decisions & plan | Today's price and lot, current plan with certificate gap, 7-day plan, next-tier break-even discounts |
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

Python 3.11–3.13. `python test_twin.py` checks the estimation, the policy ordering on three seeds and every tab and
button of the app (about 5 minutes).

## Put it online (Streamlit Community Cloud, free)

1. Create a **public** GitHub repository (for example `freshtwin-daily`) and upload the contents of this folder
   (keep the folder structure: `app.py`, `requirements.txt`, `.streamlit/`, `data/`, `model/`, `twin/`).
2. Go to <https://share.streamlit.io>, sign in with GitHub, choose **Create app → Deploy a public app from GitHub**.
3. Select the repository, branch `main`, main file `app.py`; under *Advanced settings* choose Python 3.12.
4. Optionally set a custom sub-domain (for example `freshtwin-daily.streamlit.app`) and click **Deploy**.

The app starts in about two minutes. Free apps go to sleep after some days without visitors and wake up on the next
visit.

**Double-anonymised review.** While the article is under double-anonymised review, use a repository and app URL that do
not contain the authors' names, and do not link the GitHub profile from the article. After acceptance the link can be
added to the data and code statement.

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

One seed is one simulated history. Over 30 seeds (closed-loop experiment of the article, `twin_experiment.py` in its
supplementary material) the stochastic twin earns 0.3% more than the deterministic twin in a stationary store and 4.8%
more with the three events; the twin's lot at the store's price earns 24.0% (stationary) and 25.9% (events) more
than store practice; and the agent lowers waste but earns on average the same as the fixed plan, because the forecast already rescales the lot and the
price stays at the upper limit of the price range. "Store practice" is a simple baseline (the store's mean price and an
order of 1.2 × last week's mean sales), not a description of any real store.

## Limitations

The store is simulated and follows the model's structure, so a run tests the data pipeline, the estimation and the
re-planning logic, not the model's validity for a real store. Parameter values are the article's calibration and
illustrative assumptions; the price response is trusted only within the observed price range.
