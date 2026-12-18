"""Shared scikit-learn transformers for portable frozen ARMD models."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HarrellRCS(BaseEstimator, TransformerMixin):
    """Exact Harrell Restricted Cubic Spline basis transformer (df=3 or df=4)."""

    def __init__(self, df: int = 3) -> None:
        self.df = df

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float).ravel()
        x = x[np.isfinite(x)]
        qs = (0.05, 0.35, 0.65, 0.95) if self.df == 3 else (0.05, 0.275, 0.50, 0.725, 0.95)
        knots = np.quantile(x, qs)
        if len(np.unique(knots)) < len(qs):
            knots = np.linspace(float(np.min(x)), float(np.max(x)), len(qs))
        self.knots_ = knots
        return self

    def transform(self, X):
        x = np.asarray(X, dtype=float).ravel()
        t = self.knots_
        k = len(t)
        scale = max((t[-1] - t[0]) ** 2, 1e-12)
        d_last = max(t[-1] - t[-2], 1e-12)
        cols = [x]
        for j in range(k - 2):
            c1 = np.maximum(x - t[j], 0.0) ** 3
            c2 = np.maximum(x - t[-2], 0.0) ** 3 * ((t[-1] - t[j]) / d_last)
            c3 = np.maximum(x - t[-1], 0.0) ** 3 * ((t[-2] - t[j]) / d_last)
            cols.append((c1 - c2 + c3) / scale)
        return np.column_stack(cols)
