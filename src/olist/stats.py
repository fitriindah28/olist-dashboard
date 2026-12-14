"""Small numpy-only statistics helpers (OLS/WLS with robust SE, ridge).

Written in plain numpy on purpose: some Windows machines (Smart App Control /
Application Control policies) block the compiled extensions shipped with
statsmodels and scikit-learn. numpy + pandas are all this project needs.
Results match statsmodels / scikit-learn (checked in tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np
import pandas as pd


def _norm_p(z: np.ndarray) -> np.ndarray:
    return np.array([2 * (1 - 0.5 * (1 + erf(abs(v) / sqrt(2)))) for v in np.atleast_1d(z)])


@dataclass
class OLSResult:
    params: pd.Series
    bse: pd.Series

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(_norm_p(self.params / self.bse), index=self.params.index)

    def conf_int(self) -> pd.DataFrame:
        return pd.DataFrame({0: self.params - 1.96 * self.bse, 1: self.params + 1.96 * self.bse})


def ols(y, X: pd.DataFrame, weights=None, cov: str = "nonrobust", groups=None) -> OLSResult:
    """Least squares. cov: 'nonrobust' | 'HC1' | 'cluster' (needs groups)."""
    cols = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    yv = np.asarray(y, dtype=float)
    w = np.ones(len(yv)) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(w)
    Xw, yw = Xv * sw[:, None], yv * sw
    bread = np.linalg.pinv(Xw.T @ Xw)
    beta = bread @ Xw.T @ yw
    resid = yw - Xw @ beta
    n, k = Xw.shape
    if cov == "nonrobust":
        V = bread * (resid @ resid) / (n - k)
    elif cov == "HC1":
        meat = (Xw * resid[:, None] ** 2).T @ Xw
        V = bread @ meat @ bread * n / (n - k)
    elif cov == "cluster":
        g = pd.factorize(np.asarray(groups))[0]
        scores = pd.DataFrame(Xw * resid[:, None]).groupby(g).sum().to_numpy()
        G = scores.shape[0]
        V = bread @ (scores.T @ scores) @ bread * G / (G - 1) * (n - 1) / (n - k)
    else:
        raise ValueError(cov)
    return OLSResult(pd.Series(beta, index=cols), pd.Series(np.sqrt(np.diag(V)), index=cols))


def design(df: pd.DataFrame, cols: list[str], dummies: list[str] = (), intercept: bool = True) -> pd.DataFrame:
    """Numeric columns + one-hot dummies (first level dropped) + intercept."""
    parts = [df[cols].astype(float)]
    for d in dummies:
        parts.append(pd.get_dummies(df[d].astype(str), prefix=d, drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    if intercept:
        X.insert(0, "Intercept", 1.0)
    return X


class RidgeReg:
    """Weighted ridge with an unpenalised intercept (same as sklearn.linear_model.Ridge)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        xm = (X * w[:, None]).sum(0) / w.sum()
        ym = (y * w).sum() / w.sum()
        Xc, yc = X - xm, y - ym
        A = (Xc * w[:, None]).T @ Xc + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, (Xc * w[:, None]).T @ yc)
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
