import numpy as np
from scipy import optimize


def bass_cdf(p, q, t):
    p_plus_q = p + q
    q_over_p = q / p
    numer = 1 - np.exp(-p_plus_q * t)
    denom = 1 + q_over_p * np.exp(-p_plus_q * t)
        
    return numer / denom


def bass_pmf(p, q, t):
    pmf = np.zeros_like(t)

    return pmf + (t > 0) * (bass_cdf(p, q, t) - bass_cdf(p, q, t-1))


def bass_expected(params, m, t):
    p, q = params
    return m * bass_pmf(p, q, t)


def bass_cumulative(params, m, t):
    p, q = params
    return m * bass_cdf(p, q, t)


def cumulative_loss(params, m, t, s):
    st = bass_cumulative(params, m, t)
    
    return np.sqrt(np.square(st - np.cumsum(s)).sum())


def expected_loss(params, m, t, s):
    st = bass_expected(params, m, t)
    
    return np.sqrt(np.square(st - s).sum())

    
class BassModel:
    def __init__(self):
        self.p = 0.001
        self.q = 0.001
    
    def __repr__(self):
        return f'BassModel(p={self.p:.5}, q={self.q:.5})'
    
    @property
    def params(self):
        return (self.p, self.q)
    
    def cdf(self, t):
        p, q = self.params
        
        return bass_cdf(p, q, t)
    
    def pmf(self, t):
        p, q = self.params
        
        return bass_pmf(p, q, t)

    def expected(self, m, t):
        return bass_expected(self.params, m, t)

    def cumulative(self, m, t):
        return bass_cumulative(self.params, m, t)

    def cumulative_loss(self, m, t, s):
        return cumulative_loss(self.params, m, t, s)

    def expected_loss(self, m, t, s):
        return expected_loss(self.params, m, t, s)
    
    def fit(self, m, t, s):
        result = optimize.minimize(expected_loss, self.params, (m, t, s), 
               bounds=[(0 + 1e-10, 1 - 1e-10), (0 + 1e-10, 1 - 1e-10)])
        p, q = result['x']

        self.optimisation_result_ = result        
        self.p = p
        self.q = q
        
        return self