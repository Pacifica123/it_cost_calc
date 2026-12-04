"""One expert's reciprocal Saaty matrix; independent of candidate utilities."""
from __future__ import annotations

import math
from typing import Any, Sequence

from .math_utils import ahp_priority_and_consistency

SAATY_SCALE = tuple(1 / i for i in range(9, 1, -1)) + tuple(float(i) for i in range(1, 10))
CR_THRESHOLD = 0.10


def matrix_from_pairs(size: int, pairs: Sequence[float]) -> list[list[float]]:
    if size < 1 or len(pairs) != size * (size - 1) // 2:
        raise ValueError("Неверное число попарных оценок.")
    matrix = [[1.0] * size for _ in range(size)]
    index = 0
    for i in range(size):
        for j in range(i + 1, size):
            value = pairs[index]
            index += 1
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Оценка должна принадлежать шкале Саати.")
            nearest = min(SAATY_SCALE, key=lambda x: abs(x - value))
            if not math.isclose(value, nearest, rel_tol=1e-9, abs_tol=0.0):
                raise ValueError("Оценка должна принадлежать шкале Саати.")
            matrix[i][j], matrix[j][i] = nearest, 1.0 / nearest
    return matrix


def evaluate_preferences(ids: Sequence[str], pairs: Sequence[float]) -> dict[str, Any]:
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Критерии должны иметь уникальные идентификаторы.")
    matrix = matrix_from_pairs(len(ids), pairs)
    weights, lam, ci, cr = ahp_priority_and_consistency(matrix)
    weights = weights.tolist()
    deviations = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            implied = weights[i] / weights[j]
            deviations.append({"left": ids[i], "right": ids[j], "judgement": matrix[i][j],
                               "implied_ratio": implied,
                               "log_deviation": abs(math.log(matrix[i][j] / implied))})
    deviations.sort(key=lambda pair: -pair["log_deviation"])
    cr = max(0.0, float(cr))
    return {"names": list(ids), "matrix": matrix, "weights": weights,
            "lambda_max": float(lam), "CI": max(0.0, float(ci)), "CR": cr,
            "CR_threshold": CR_THRESHOLD, "consistent": cr <= CR_THRESHOLD,
            "largest_deviations": deviations[:3] if cr > CR_THRESHOLD else []}


def suggested_pairs(weights: Sequence[float]) -> list[float]:
    """Approximate profile ratios on the discrete scale, for an unsaved draft only."""
    return [min(SAATY_SCALE, key=lambda x: abs(math.log(x) - math.log(weights[i] / weights[j])))
            for i in range(len(weights)) for j in range(i + 1, len(weights))]
