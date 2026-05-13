from causal_policy.estimators import difference_in_means, ols_coefficients, standardized_mean_difference


def test_difference_in_means():
    assert difference_in_means([10.0, 20.0, 5.0, 7.0], [1, 1, 0, 0]) == 9.0


def test_standardized_mean_difference_is_zero_for_equal_groups():
    assert standardized_mean_difference([1.0, 1.0, 1.0, 1.0], [1, 1, 0, 0]) == 0.0


def test_ols_coefficients_recovers_line():
    features = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]
    outcome = [2.0, 5.0, 8.0, 11.0]
    intercept, slope = ols_coefficients(features, outcome)
    assert round(intercept, 6) == 2.0
    assert round(slope, 6) == 3.0

