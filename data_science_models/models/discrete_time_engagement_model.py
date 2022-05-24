from scipy import stats, special, optimize
import numpy as np

# Differentiate calls to the Beta function from the Beta distribution
beta_fn = special.beta
beta_dist = stats.beta
loggamma = special.loggamma


def r_t(t, a0, b0):
    """Returns the proportion of customers that survive from time t-1 to t parameterised by alpha0, beta0"""

    r = (b0 + t - 1.) / (a0 + b0 + t - 1)
    r[t == 0] = 1

    return r


def survival_rate(t, alpha0=1., beta0=1.):
    """Returns the probability that a customer has survived until time t parameterised by alpha0, beta0"""
    s_t = 1
    for i in range(1, t + 1):
        s_t = s_t * r_t(i, alpha0, beta0)
    return s_t


def activity_rate_conditioned_on_survival(alpha1, beta1):
    return alpha1 / (alpha1 + beta1)


def activity_rate(t, alpha0, beta0, alpha1, beta1):
    ar = activity_rate_conditioned_on_survival(alpha1, beta1)
    return ar * survival_rate(t, alpha0, beta0)


def log_survival_rate(t, alpha0, beta0):
    return np.real(
        loggamma(beta0 + t) + loggamma(alpha0 + beta0) - loggamma(alpha0 + beta0 + t) - loggamma(beta0)
    )


def vectorised_survival_rate(t, alpha0, beta0):
    return np.exp(log_survival_rate(t, alpha0, beta0))


def vectorised_activity_rate(t, alpha0, beta0, alpha1, beta1):
    active_term = alpha1 / (alpha1 + beta1)
    survival_term = vectorised_survival_rate(t, alpha0, beta0)

    return active_term * survival_term


def cumulative_active_days(t, alpha0, beta0, alpha1, beta1):
    t = np.array(t).astype(int)
    max_t = np.max(t)
    ar = vectorised_activity_rate(np.arange(max_t + 1), alpha0, beta0, alpha1, beta1)
    return np.cumsum(ar)


def median_lifetime(alpha0, beta0, maxiter=1000, tol=1e-6, min_t=1, max_t=100):
    i = 0
    for _ in range(maxiter):
        ts = np.arange(min_t, max_t + 1)
        r = vectorised_survival_rate(ts, alpha0, beta0)
        if r[-1] > 0.5:
            min_t = max_t + 1
            max_t = max_t * 2
        else:
            i = np.sum((r - 0.5) > -1e-5)
            break

    return i + min_t


def customer_lifetime_value(t, arpdau, alpha0, beta0, alpha1, beta1):
    return arpdau * cumulative_active_days(t, alpha0, beta0, alpha1, beta1)


def log_likelihood(ts, rs, weights=None, alpha0=1, beta0=1, alpha1=1, beta1=1):
    """
    Return the log-likelihood of the Discrete Time Retention Model parameterised by alpha0, beta0, alpha1, beta1
    on the series of time and retention observations ts, rs.

    ts: an array of time observations (eg, [1, 7, 14])
    rs: an array of retention rate observations (eg, [0.8, 0.4, 0.2])

    ts and rs should have the same length.
    """

    ts = np.atleast_1d(ts).astype(int)
    rs = np.atleast_1d(rs).astype(float)

    assert (ts > 0).all()
    assert len(ts) == len(rs)
    assert ((0 <= rs) & (rs <= 1)).all()

    max_t = np.max(ts)

    ar = vectorised_activity_rate(np.arange(1, max_t + 1), alpha0, beta0, alpha1, beta1)

    if weights is None:
        return np.mean(rs * np.log(ar)[ts - 1] + (1 - rs) * np.log(1 - ar)[ts - 1])
    else:
        wmu = weights / weights.sum()
        return np.sum(
            wmu * (rs * np.log(ar)[ts - 1] + (1 - rs) * np.log(1 - ar)[ts - 1])
        )


def objective_function(theta, ts, rs, weights):
    return -log_likelihood(ts, rs, weights, *theta)


def simulate_trajectory(model, population_size, max_t, min_t=0):
    ts = np.arange(min_t, max_t + 1)
    ar = model.activity_rate(ts)

    return np.random.binomial(population_size, ar) / population_size


def beta_binom_llk(n, k, a, b):
    c = loggamma(n + 1) - loggamma(n + 1 - k) - loggamma(k + 1)
    lb1 = loggamma(a + k) + loggamma(b + n - k) - special.loggamma(a + b + n)
    lb2 = loggamma(a) + loggamma(b) - special.loggamma(a + b)

    return c + lb1 - lb2


def simulate_trajectories(model, population_size, max_t, num_samples=100):
    ts = np.arange(max_t + 1)
    rs = model.r(ts)
    ar = model.activity_conditioned_on_survival()

    samps = ar * np.exp(
        np.log(
            np.random.binomial(population_size, rs, (num_samples, rs.shape[0])) / population_size
        ).cumsum(axis=1)
    )

    if model.fixed_t0:
        samps[:, 0] = 1

    return samps


class DiscreteTimeEngagementModel:
    def __init__(self, alpha0, beta0, alpha1, beta1, fixed_t0=True):
        self.params = (alpha0, beta0, alpha1, beta1)
        self.fixed_t0 = fixed_t0

    def __repr__(self):
        params = np.round(self.params, 2)
        return '{self.__class__.__name__}{params}'.format(self=self, params=params)

    @property
    def params(self):
        return (self.alpha0, self.beta0, self.alpha1, self.beta1)

    @params.setter
    def params(self, new_params):
        assert len(new_params) == 4
        alpha0, beta0, alpha1, beta1 = new_params

        assert alpha0 > 0
        assert beta0 > 0
        assert alpha1 > 0
        assert beta1 > 0

        self.alpha0 = alpha0
        self.beta0 = beta0
        self.alpha1 = alpha1
        self.beta1 = beta1

        self.activity_model_ = beta_dist(alpha1, beta1)
        self.churn_model_ = beta_dist(alpha0, beta0)

    def r(self, t):
        """Returns the probability that a customer survives from time t-1 to t"""
        return r_t(t, *self.params[:2])

    def survival_rate(self, t):
        """Returns the probability that a customer has survived until time t"""
        return vectorised_survival_rate(t, *self.params[:2])

    def activity_conditioned_on_survival(self):
        return self.alpha1 / (self.alpha1 + self.beta1)

    def activity_rate(self, t):
        """Returns the probability that a customer is active at time t"""
        rate = self.activity_conditioned_on_survival() * self.survival_rate(t)

        if self.fixed_t0:
            rate[t == 0] = 1

        return rate

    def median_lifetime(self):
        """Returns the median lifetime of a customer"""
        return median_lifetime(*self.params[:2])

    def cumulative_active_days(self, t):
        ar = self.activity_rate(np.arange(t + 1))
        return ar.cumsum()[t]

    def customer_lifetime_value(self, t, arpdau):
        """Returns the estimated customer lifetime value at t given an observed arpdau"""
        return self.cumulative_active_days(t) * arpdau

    def log_likelihood(self, ts, rs, weights=None):
        """
        Return the log-likelihood of the Discrete Time Retention Model
        on a series of time and retention observations ts, rs.

        ts: an array of time observations (eg, [1, 7, 14])
        rs: an array of retention rate observations (eg, [0.8, 0.4, 0.2])

        ts and rs should have the same length.
        """
        return log_likelihood(ts, rs, weights, *self.params)

    def likelihood(self, ts, rs, weights=None):
        """Returns the likelihood of time and retention observations rs, ts"""
        return np.exp(self.log_likelihood(ts, rs))

    def simulate_trajectories(self, population_size, max_t, num_samples=100):
        """
        Simulate num_samples trajectories up to time max_t from a
        population of population_size customers
        """
        return simulate_trajectories(self, population_size, max_t, num_samples)

    def fit(self, ts, rs, weights=None):
        """
        Fit model parameters of the Discrete Time Retention Model on a
        series of time and retention observations ts, rs

        An attribute will be attached to this object called
        "self.optimisation_result_" for inspection.

        This function will return a reference to self with updated parameters in a
        style similar to scikit-learn
        """
        result = optimize.minimize(objective_function,
                                   np.ones(4),
                                   args=(ts, rs, weights),
                                   bounds=[(1e-5, None)] * 4,
                                   options={'maxiter': 1000, 'ftol': 1e-20, 'gtol': 1e-20, 'eps': 1e-10})

        self.params = result['x']
        self.optimisation_result_ = result

        return self
