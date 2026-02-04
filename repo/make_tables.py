from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from model import SafetyRuleRiskModel, M1_0, M2_0, S1_0, S2_0
import numpy as np
import pandas as pd

# --------- import your base class + baseline parameter fns ----------
# Option A: if your base code lives in src/model.py and defines SafetyRuleRiskModel, M1_0.., mean_fn, sd_fn, etc.
# from src.model import SafetyRuleRiskModel, M1_0, M2_0, M3_0, S1_0, S2_0, S3_0

# If you keep everything in one file for now, just paste this script BELOW your model code and remove the import above.

# You must have these in scope from your base code:
# - SafetyRuleRiskModel
# - M1_0, M2_0, S1_0, S2_0
# and your baseline functional forms for M1(R1), M2(R3), S1(R2), S2(R4)


Vector = np.ndarray
Matrix = np.ndarray


# ------------------------------
# Scenario specification
# ------------------------------
@dataclass(frozen=True)
class Scenario:
    name: str

    # correlation
    rho12: float = 0.0
    rho13: float = 0.0
    rho23: float = 0.0

    # X3 mean and sd "baseline level"
    M3: float = -3.4868
    S3_base: float = 1.4

    # S3 functional form: S3(R5) = S3_base - a*(1-exp(-b*R5))
    s3_a: float = 0.6
    s3_b: float = 0.6


def build_model(sc: Scenario):
    """
    Builds a model instance with scenario-specific (rho, M3, S3_base, S3 functional form).
    Uses your same functional forms for M1, M2, S1, S2 as in baseline.
    """

    def mean_fn_sc(R: Vector) -> Vector:
        R1, R2, R3, R4, R5 = R
        M1 = M1_0 - 0.6931 * (1.0 - np.exp(-0.3 * R1))
        M2 = M2_0 + np.log(1.0 - 0.15 * (1.0 - np.exp(-4.6 * R3)))
        M3 = sc.M3
        return np.array([M1, M2, M3], dtype=float)

    def sd_fn_sc(R: Vector) -> Vector:
        R1, R2, R3, R4, R5 = R
        S1 = S1_0 - 0.965 * (1.0 - np.exp(-0.5 * R2))
        S2 = S2_0 - 0.1   * (1.0 - np.exp(-4.6 * R4))
        S3 = sc.S3_base - sc.s3_a * (1.0 - np.exp(-sc.s3_b * R5))
        return np.array([S1, S2, S3], dtype=float)

    def corr_fn_sc(R: Vector) -> Matrix:
        rho = np.array([
            [1.0,     sc.rho12, sc.rho13],
            [sc.rho12, 1.0,     sc.rho23],
            [sc.rho13, sc.rho23, 1.0    ],
        ], dtype=float)

        # PSD check (numerically tolerant)
        eig = np.linalg.eigvalsh(rho)
        if np.min(eig) < -1e-10:
            raise ValueError(f"Correlation matrix not PSD for scenario {sc.name}. min_eig={np.min(eig)}")
        return rho

    return SafetyRuleRiskModel(n=3, m=5, mean_fn=mean_fn_sc, sd_fn=sd_fn_sc, corr_fn=corr_fn_sc)


def solve_once(model, P: float, Y0: float, R0=None) -> dict:
    if R0 is None:
        R0 = [1, 1, 1, 1, 1]

    res = model.solve_primal_min_cost(P=P, Y0=Y0, R0=R0)
    R = res.x

    return {
        "P": float(P),
        "Y0": float(Y0),
        "success": bool(res.success),
        "R1": float(R[0]),
        "R2": float(R[1]),
        "R3": float(R[2]),
        "R4": float(R[3]),
        "R5": float(R[4]),
        "sum_R": float(np.sum(R)),
        "Y(P)": float(model.Y_quantile(R, P)),
        "slack": float(model.safety_slack(R, P, Y0)),
    }


def round_table(df: pd.DataFrame) -> pd.DataFrame:
    # nice thesis-friendly rounding
    out = df.copy()
    for c in ["R1","R2","R3","R4","R5","sum_R","Y(P)","slack"]:
        if c in out.columns:
            out[c] = out[c].round(6)
    return out


def main():
    outdir = Path("outputs/tables")
    outdir.mkdir(parents=True, exist_ok=True)

    tables = {}

    # ------------------------------
    # 1) Baseline: Y0=1, vary P
    # ------------------------------
    sc_base = Scenario(name="baseline")
    model_base = build_model(sc_base)

    P_grid = [0.70, 0.75, 0.80, 0.85, 0.89, 0.90, 0.95, 0.99]
    Y0_fixed = 1.0

    rows = []
    for P in P_grid:
        rows.append(solve_once(model_base, P=P, Y0=Y0_fixed))
    df1 = pd.DataFrame(rows)[["P","R1","R2","R3","R4","R5","sum_R","Y(P)"]]
    tables["T1_baseline_vary_P"] = round_table(df1)

    # ------------------------------
    # 2) Baseline: P=0.90, vary Y0
    # ------------------------------
    P_fixed = 0.90
    Y0_grid = [1.1, 1.2, 1.3, 1.4, 1.5, 2.0]

    rows = []
    for Y0 in Y0_grid:
        rows.append(solve_once(model_base, P=P_fixed, Y0=Y0))
    df2 = pd.DataFrame(rows)[["Y0","R1","R2","R3","R4","R5","sum_R","Y(P)"]]
    tables["T2_baseline_vary_Y0"] = round_table(df2)

    # ------------------------------
    # 3) Scenario: S3_base=0.9, M3=-3.2189, S3 function uses 0.4*(1-exp(-0.6*R5))
    #    i.e. S3(R5) = 0.9 - 0.4*(1-exp(-0.6*R5))
    # ------------------------------
    sc_s3 = Scenario(
        name="alt_S3_M3",
        M3=-3.2189,
        S3_base=0.9,
        s3_a=0.4,
        s3_b=0.6
    )
    model_s3 = build_model(sc_s3)

    P = 0.85
    Y0 = 1.0
    row = solve_once(model_s3, P=P, Y0=Y0)
    df3 = pd.DataFrame([row])[["P","R1","R2","R3","R4","R5","sum_R","Y(P)"]]
    tables["T3_altS3_altM3"] = round_table(df3)

    # ------------------------------
    # 4) Scenario: correlation vary rho12 = 0.3,0.4,0.5,0.6 ; P=0.85, Y0=1
    # ------------------------------
    rho_grid = [0.3, 0.4, 0.5, 0.6]
    rows = []
    for rho12 in rho_grid:
        sc_rho = Scenario(name=f"rho12_{rho12}", rho12=rho12)
        model_rho = build_model(sc_rho)
        r = solve_once(model_rho, P=0.85, Y0=1.0)
        r["rho12"] = float(rho12)
        rows.append(r)

    df4 = pd.DataFrame(rows)[["rho12","R1","R2","R3","R4","R5","sum_R","Y(P)"]]
    tables["T4_vary_rho12"] = round_table(df4)

    # ------------------------------
    # 5) Scenario: vary M3 using values 1/32,1/30,... in original space -> M3 = ln(value)
    #    P=0.85, Y0=1
    # ------------------------------
    m3_vals = [1/32, 1/30, 1/28, 1/26, 1/24]
    rows = []
    for v in m3_vals:
        sc_m3 = Scenario(name=f"M3_ln_{v:.6f}", M3=float(np.log(v)))
        model_m3 = build_model(sc_m3)
        r = solve_once(model_m3, P=0.85, Y0=1.0)
        r["M3_original"] = float(v)
        r["M3_log"] = float(np.log(v))
        rows.append(r)

    df5 = pd.DataFrame(rows)[["M3_original","M3_log","R1","R2","R3","R4","R5","sum_R","Y(P)"]]
    tables["T5_vary_M3"] = round_table(df5)

    # ------------------------------
    # Write outputs
    # ------------------------------
    # CSVs
    for name, df in tables.items():
        df.to_csv(outdir / f"{name}.csv", index=False)

    # One Excel file with multiple sheets
    xlsx_path = outdir / "tables.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        for name, df in tables.items():
            # Excel sheet names max 31 chars:
            sheet = name[:31]
            df.to_excel(w, sheet_name=sheet, index=False)

    print(f"Wrote {len(tables)} tables to {outdir.resolve()}")
    print(f"Excel: {xlsx_path.resolve()}")


if __name__ == "__main__":
    main()
