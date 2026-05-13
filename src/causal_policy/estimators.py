from __future__ import annotations


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("values cannot be empty")
    return sum(values) / len(values)


def variance(values: list[float]) -> float:
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / max(1, len(values) - 1)


def difference_in_means(outcomes: list[float], treatment: list[int]) -> float:
    treated = [outcome for outcome, treat in zip(outcomes, treatment) if treat == 1]
    control = [outcome for outcome, treat in zip(outcomes, treatment) if treat == 0]
    return mean(treated) - mean(control)


def standardized_mean_difference(values: list[float], treatment: list[int]) -> float:
    treated = [value for value, treat in zip(values, treatment) if treat == 1]
    control = [value for value, treat in zip(values, treatment) if treat == 0]
    pooled = ((variance(treated) + variance(control)) / 2) ** 0.5
    return 0.0 if pooled == 0 else (mean(treated) - mean(control)) / pooled


def transpose(matrix: list[list[float]]) -> list[list[float]]:
    return [list(column) for column in zip(*matrix)]


def matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    right_t = transpose(right)
    return [[sum(a * b for a, b in zip(row, column)) for column in right_t] for row in left]


def matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(value * weight for value, weight in zip(row, vector)) for row in matrix]


def invert(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    augmented = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]

    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("matrix is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            augmented[row] = [value - factor * base for value, base in zip(augmented[row], augmented[column])]

    return [row[n:] for row in augmented]


def ols_coefficients(features: list[list[float]], outcome: list[float]) -> list[float]:
    xt = transpose(features)
    xtx = matmul(xt, features)
    xtx_inv = invert(xtx)
    xty = matvec(xt, outcome)
    return matvec(xtx_inv, xty)


def adjusted_treatment_effect(records: list[dict[str, float]], covariates: list[str]) -> float:
    features = [[1.0, record["treat"], *[record[name] for name in covariates]] for record in records]
    outcome = [record["re78"] for record in records]
    return ols_coefficients(features, outcome)[1]

