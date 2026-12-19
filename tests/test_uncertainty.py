import numpy as np
from scipy import stats

from pharmacy_inventory import uncertainty as U


def _draws(mean, c, n=400_000, seed=0):
    k, th = U.gamma_params(mean, c)
    return np.random.default_rng(seed).gamma(k, th, n)


def test_expected_shortfall_matches_monte_carlo():
    d = _draws(50.0, 0.05)
    for x in (30.0, 50.0, 80.0):
        assert abs(U.expected_shortfall_below(x, 50.0, 0.05) - np.maximum(x - d, 0).mean()) < 0.1


def test_prob_below_matches_monte_carlo():
    d = _draws(50.0, 0.05)
    for x in (30.0, 50.0, 80.0):
        assert abs(U.prob_below(x, 50.0, 0.05) - (d < x).mean()) < 0.005


def test_scalar_in_scalar_out_and_vector_shape():
    assert isinstance(U.expected_shortfall_below(10.0, 5.0, 0.05), float)
    assert isinstance(U.prob_below(10.0, 5.0, 0.05), float)
    out = U.expected_shortfall_below(np.array([10.0, 20.0]), np.array([5.0, 0.0]), 0.05)
    assert out.shape == (2,) and out[1] == 20.0          # zero mean demand -> D == 0


def test_nb_quantile_matches_scipy_and_degenerates_to_poisson():
    assert U.nb_quantile(40.0, 0.0, 0.95) == stats.poisson.ppf(0.95, 40.0)
    assert U.nb_quantile(0.0, 0.1, 0.95) == 0.0
    assert U.nb_quantile(40.0, 0.2, 0.95) > U.nb_quantile(40.0, 0.0, 0.95)


def test_dispersion_estimator_recovers_known_value():
    rng = np.random.default_rng(1)
    F = rng.uniform(50, 500, 4000)
    c_true = 0.04
    k, th = U.gamma_params(F, c_true)
    A = rng.poisson(rng.gamma(k, th))
    est = U.estimate_dispersion(__import__("pandas").DataFrame(
        {"A": A, "F": F, "therapeutic_category": "x"}))
    assert abs(est["ALL"] - c_true) < 0.01
