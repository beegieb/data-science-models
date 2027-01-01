# data-science-models

Lightweight Python implementations of probabilistic customer engagement, retention, lifetime value (LTV), and Bass product diffusion models for product forecasting.

> **Legacy Release Notice:** This repository contains legacy code originally developed between 2020 and 2022 for product forecasting workloads (targeting Python 3.7 with NumPy, SciPy, and pandas). It is open-sourced **as-is** for reference and educational use and is not actively maintained.

## Models Included

All models are exposed under `data_science_models.models`:

### 1. `DiscreteTimeEngagementModel`

A discrete-time survival and activity model (`data_science_models/models/discrete_time_engagement_model.py`, also aliased as `DiscreteTimeRetentionModel` for backwards compatibility) parameterized by four strictly positive parameters $(\alpha_0, \beta_0, \alpha_1, \beta_1)$:

- **Survival / Churn Process** ($\alpha_0, \beta_0$): Models discrete-time customer retention via a Beta-Geometric process where single-period survival from $t-1$ to $t$ is:
  $$r(t) = \frac{\beta_0 + t - 1}{\alpha_0 + \beta_0 + t - 1}, \quad r(0) = 1$$
  Cumulative survival to time $t$ is computed in log-space using `scipy.special.loggamma`:
  $$S(t) = \frac{B(\alpha_0, \beta_0 + t)}{B(\alpha_0, \beta_0)}$$
- **Conditional Activity Rate** ($\alpha_1, \beta_1$): Models the probability that a surviving customer is active in a given period as $\frac{\alpha_1}{\alpha_1 + \beta_1}$, yielding expected activity rate $a(t) = \frac{\alpha_1}{\alpha_1 + \beta_1} S(t)$ (with $a(0) = 1$ when `fixed_t0=True`, the default).
- **Capabilities**:
  - Maximum-likelihood parameter fitting via bounded `scipy.optimize.minimize` with optional observation weights (`fit(ts, rs, weights=None)`).
  - Survival and activity curves (`r`, `survival_rate`, `activity_conditioned_on_survival`, `activity_rate`).
  - Lifetime and LTV utilities (`median_lifetime`, `cumulative_active_days`, `customer_lifetime_value`).
  - Likelihood inspection (`log_likelihood`, `likelihood`) and Monte Carlo trajectory simulation (`simulate_trajectories`).

### 2. `EngagementModel`

A `pandas.DataFrame` wrapper (`data_science_models/models/engagement_model.py`) that fits an independent `DiscreteTimeEngagementModel` to each specified cohort metric column (e.g., daily active users, paying users):

- Automatically normalizes each column by its observed maximum (`scale_factors`) before fitting on observations with `ts > 0`, then rescales predictions back to original units in `predict(ts)`.
- Supports optional observation weights passed to `fit(data, weights=None)`.
- *Limitation (as noted in source)*: `fit` expects a single cohort time series per `DataFrame`.

### 3. `BassModel`

An implementation of the **Bass diffusion model** (`data_science_models/models/bass_model.py`) for forecasting product adoption given total market potential $m$, coefficient of innovation $p$, and coefficient of imitation $q$:

- **Cumulative adoption fraction (`cdf`)**:
  $$F(t) = \frac{1 - e^{-(p + q)t}}{1 + \frac{q}{p}e^{-(p + q)t}}$$
- **Discrete per-period adoption fraction (`pmf`)**:
  $$f(t) = \mathbf{1}_{t > 0}\,\big(F(t) - F(t - 1)\big)$$
- **Forecasting & fitting**:
  - Computes expected per-period adoptions (`expected(m, t)`) and cumulative adoptions (`cumulative(m, t)`).
  - Fits $(p, q) \in (10^{-10}, 1 - 10^{-10})^2$ by minimizing the L2 error between expected and observed per-period adoptions (`expected_loss`) via `scipy.optimize.minimize`.
  - Also exposes `expected_loss`, `cumulative_loss`, and standalone module-level functions (`bass_cdf`, `bass_pmf`, `bass_expected`, `bass_cumulative`).

## Installation

### Requirements

- Python 3.7+ (originally developed on Python 3.7)
- `numpy`
- `scipy`
- `pandas`

### Install from source

```bash
git clone https://github.com/beegieb/data-science-models.git
cd data-science-models
pip install .
```

For an editable install during local experimentation:

```bash
pip install -e .
```

## Quickstart

### Fitting `DiscreteTimeEngagementModel`

```python
import numpy as np
from data_science_models.models import DiscreteTimeEngagementModel

# Observed cohort ages (t > 0) and retention/activity rates in [0, 1]
ts = np.array([1, 3, 7, 14, 30])
rs = np.array([0.45, 0.30, 0.20, 0.14, 0.09])

model = DiscreteTimeEngagementModel(1.0, 1.0, 1.0, 1.0)
model.fit(ts, rs)

print("Fitted parameters (alpha0, beta0, alpha1, beta1):", model.params)
print("Median lifetime (days):", model.median_lifetime())
print("Expected active days through day 30:", model.cumulative_active_days(30))
print("Estimated 30-day LTV (ARPDAU=$0.25):", model.customer_lifetime_value(30, arpdau=0.25))

# Forecast activity and survival rates for days 0..90
horizon = np.arange(0, 91)
activity_curve = model.activity_rate(horizon)
survival_curve = model.survival_rate(horizon)

# Simulate 100 cohort trajectories for a cohort of 1,000 users
trajectories = model.simulate_trajectories(population_size=1000, max_t=30, num_samples=100)
```

### Multi-metric Cohort Forecasting with `EngagementModel`

```python
import numpy as np
import pandas as pd
from data_science_models.models import EngagementModel

cohort_df = pd.DataFrame({
    'age': [0, 1, 3, 7, 14, 30],
    'active_users': [1000, 450, 300, 200, 140, 90],
    'paying_users': [50, 22, 16, 12, 9, 6],
})

eng_model = EngagementModel(columns=['active_users', 'paying_users'], time_column='age')
eng_model.fit(cohort_df)

forecast = eng_model.predict(np.arange(0, 61))
print(forecast.head())
```

### Product Adoption Forecasting with `BassModel`

```python
import numpy as np
from data_science_models.models import BassModel

t = np.arange(1, 11)
observed_adoptions = np.array([150, 240, 370, 540, 740, 930, 1080, 1140, 1090, 950])
market_potential = 10_000

bass = BassModel()
bass.fit(m=market_potential, t=t, s=observed_adoptions)

print(bass)  # BassModel(p=..., q=...)
future_t = np.arange(1, 21)
expected_sales = bass.expected(m=market_potential, t=future_t)
cumulative_sales = bass.cumulative(m=market_potential, t=future_t)
```

## Repository Structure

```text
data-science-models/
├── data_science_models/
│   ├── __init__.py
│   └── models/
│       ├── __init__.py                         # Public model exports + DiscreteTimeRetentionModel alias
│       ├── discrete_time_engagement_model.py   # Beta-Geometric survival + Beta activity model & utilities
│       ├── engagement_model.py                 # Multi-column pandas wrapper for single-cohort forecasting
│       └── bass_model.py                       # Bass diffusion model & loss/distribution functions
├── setup.py                                    # Package metadata and dependencies
├── LICENSE                                     # MIT License
└── README.md
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
