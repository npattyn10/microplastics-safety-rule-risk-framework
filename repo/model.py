from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple
import numpy as np

from scipy.stats import norm
from scipy.optimize import minimize, Bounds, NonlinearConstraint


Vector = np.ndarray
Matrix = np.ndarray


@dataclass
class SafetyRuleRiskModel:
    """
    - X_i normalverteilt im Lograum, Y = sum_i X_i
    - Safety-Rule: Y(P) = E[Y] + F(P)*S_Y <= Y0, F(P)=Phi^{-1}(P)
    - Primal: min sum_k R_k s.t. Safety-Rule, R_k >= 0
    """

    n: int = 3
    m: int = 5

    mean_fn: Callable[[Vector], Vector] = None
    sd_fn: Callable[[Vector], Vector] = None
    corr_fn: Optional[Callable[[Vector], Matrix]] = None  # None => Identity

    def mean(self, R: Vector) -> Vector:
        if self.mean_fn is None:
            raise ValueError("mean_fn is not set.")
        return np.asarray(self.mean_fn(np.asarray(R, dtype=float)), dtype=float)

    def sds(self, R: Vector) -> Vector:
        if self.sd_fn is None:
            raise ValueError("sd_fn is not set.")
        return np.asarray(self.sd_fn(np.asarray(R, dtype=float)), dtype=float)

    def corr(self, R: Vector) -> Matrix:
        if self.corr_fn is None:
            return np.eye(self.n, dtype=float)
        return np.asarray(self.corr_fn(np.asarray(R, dtype=float)), dtype=float)

    def cov(self, R: Vector) -> Matrix:
        S = self.sds(R)
        rho = self.corr(R)
        D = np.diag(S)
        return D @ rho @ D

    def EY(self, R: Vector) -> float:
        return float(np.sum(self.mean(R)))

    def SY(self, R: Vector) -> float:
        Sigma = self.cov(R)
        ones = np.ones((self.n, 1), dtype=float)
        varY = float((ones.T @ Sigma @ ones).item())
        return float(np.sqrt(max(varY, 0.0)))

    def F(self, P: float) -> float:
        if not (0.0 < P < 1.0):
            raise ValueError("P must be in (0,1).")
        return float(norm.ppf(P))

    def Y_quantile(self, R: Vector, P: float) -> float:
        return self.EY(R) + self.F(P) * self.SY(R)

    def safety_slack(self, R: Vector, P: float, Y0: float) -> float:
        # Y(P) <= Y0  <=>  Y0 - Y(P) >= 0
        return float(Y0 - self.Y_quantile(R, P))

    def solve_primal_min_cost(
        self,
        P: float,
        Y0: float,
        R0: Optional[Sequence[float]] = None,
        R_bounds: Optional[Sequence[Tuple[float, float]]] = None,
        method: str = "SLSQP",
        options: Optional[dict] = None,
    ):
        if R0 is None:
            R0 = np.full(self.m, 1.0, dtype=float)
        R0 = np.asarray(R0, dtype=float)

        if R_bounds is None:
            bounds = Bounds(lb=np.zeros(self.m), ub=np.full(self.m, np.inf))
        else:
            lb = [b[0] for b in R_bounds]
            ub = [b[1] for b in R_bounds]
            bounds = Bounds(lb=lb, ub=ub)

        def obj(R: Vector) -> float:
            return float(np.sum(R))

        nl_con = NonlinearConstraint(
            fun=lambda R: self.safety_slack(R, P=P, Y0=Y0),
            lb=0.0,
            ub=np.inf,
        )

        return minimize(
            obj,
            x0=R0,
            method=method,
            bounds=bounds,
            constraints=[nl_con],
            options=options or {"maxiter": 200, "ftol": 1e-9},
        )


# ------------------------------------------------------------
# Parameters (base instance)
# ------------------------------------------------------------


M1_0, S1_0 = 2.5711, 1.93
M2_0, S2_0 = 1.0716, 0.6
M3_0, S3_0 = -3.4868, 1.4


def mean_fn(R: Vector) -> Vector:
    """
    M1(R1)=M1 - 0,6931*(1-exp(-0,3*R1))
    M2(R3)=M2 + ln(1-0,15*(1-exp(-4,6*R3)))
    X3 (Mean) konstant: -3,4868
    """
    R1, R2, R3, R4, R5 = R  

    M1 = M1_0 - 0.6931 * (1.0 - np.exp(-0.3 * R1))
    M2 = M2_0 + np.log(1.0 - 0.15 * (1.0 - np.exp(-4.6 * R3)))
    M3 = M3_0

    return np.array([M1, M2, M3], dtype=float)


def sd_fn(R: Vector) -> Vector:
    """
    S1(R2)=S1 - 0,965*(1-exp(-0,5*R2))
    S2(R4)=S2 - 0,1*(1-exp(-4,6*R4))
    S3(R5)=S3 - 0,6*(1-exp(-0,6*R5))   
    """
    R1, R2, R3, R4, R5 = R

    S1 = S1_0 - 0.965 * (1.0 - np.exp(-0.5 * R2))
    S2 = S2_0 - 0.1 * (1.0 - np.exp(-4.6 * R4))
    S3 = S3_0 - 0.6 * (1.0 - np.exp(-0.6 * R5))  

    return np.array([S1, S2, S3], dtype=float)

# correlation (0 in the base instance)

def corr_fn(R):
    rho12 = 0.0   
    rho13 = 0.0
    rho23 = 0.0

    return np.array([
        [1.0,   rho12, rho13],
        [rho12, 1.0,   rho23],
        [rho13, rho23, 1.0  ],
    ])



model = SafetyRuleRiskModel(n=3, m=5, mean_fn=mean_fn, sd_fn=sd_fn, corr_fn=corr_fn)



