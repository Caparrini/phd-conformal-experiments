"""Reviewer 1, comment 1: conformal sets vs. simple indicators on the predicted probability.

Answers three questions on the globafa2026 (Lending Club) experiment:

1. Equivalence. With binary Mondrian LAC, the prediction set at level alpha is
   determined by two cut-offs on p = P(default | x):
       {non-default}  if p <  1 - q1
       {0, 1}         if 1 - q1 <= p <= q0
       {default}      if p >  q0
   The script checks this against ``ConformalClassifier.predict`` and reports
   the Spearman correlation between p and the evidence margin p1 - p0.

2. Baseline. A symmetric "confidence band" |p - 0.5| <= w, with w chosen on the
   calibration set so that it abstains as often as the conformal predictor
   does there. No test labels are used to choose w.

3. Extended alpha table. Share of loans approved automatically ({non-default}
   singleton), their observed default rate, share of {default} singletons and
   share referred (two-label sets).

Run from experiments/globafa2026:  uv run 08_probability_baseline.py
Outputs: results/probability_baseline.csv, results/probability_baseline.tex,
         results/alpha_operational.csv, results/alpha_operational.tex
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# --------------------------------------------------------------------------- #
# Core (arrays only; no MLflow, no conformalpy) — unit-testable
# --------------------------------------------------------------------------- #
def mondrian_cutoffs(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float) -> tuple[float, float, float, float]:
    """Return (lo, hi, q0, q1): cut-offs on p = P(class 1) and the LAC thresholds.

    Same quantile rule as conformalpy's ConformalClassifier (np.quantile at
    level ceil((n+1)(1-alpha))/n, capped at 1), computed per class.
    """
    q = {}
    for k in (0, 1):
        p_k = p_cal[y_cal == k]
        scores = 1.0 - (p_k if k == 1 else 1.0 - p_k)  # 1 - P(true class)
        n = len(scores)
        level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q[k] = float(np.quantile(scores, level))
    return 1.0 - q[1], q[0], q[0], q[1]


def sets_from_cutoffs(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Boolean (n, 2) prediction sets: class 0 in set iff p <= hi; class 1 iff p >= lo."""
    return np.column_stack([p <= hi, p >= lo])


def symmetric_halfwidth(p_cal: np.ndarray, abstention_rate: float) -> float:
    """Half-width w such that |p - 0.5| <= w holds for `abstention_rate` of calibration loans."""
    return float(np.quantile(np.abs(p_cal - 0.5), abstention_rate))


def describe(sets: np.ndarray, y: np.ndarray) -> dict:
    """Operational summary of a two-cut-off rule."""
    y = np.asarray(y).astype(int)
    size = sets.sum(axis=1)
    s0 = (size == 1) & sets[:, 0]  # {non-default}
    s1 = (size == 1) & sets[:, 1]  # {default}
    two = size == 2
    empty = size == 0
    single = s0 | s1
    pred = np.where(s1, 1, 0)
    correct = single & (pred == y)
    covered = sets[np.arange(len(y)), y]
    return {
        "abstention": two.mean(),
        "empty": empty.mean(),
        "auto_approved": s0.mean(),
        "default_rate_auto_approved": y[s0].mean() if s0.any() else np.nan,
        "single_default": s1.mean(),
        "precision_single_default": y[s1].mean() if s1.any() else np.nan,
        "accuracy_singletons": correct.sum() / single.sum() if single.any() else np.nan,
        "coverage_class0": covered[y == 0].mean(),
        "coverage_class1": covered[y == 1].mean(),
        "error_class0": (single & (pred != y))[y == 0].mean(),
        "error_class1": (single & (pred != y))[y == 1].mean(),
    }


def compare(p_cal, y_cal, p_test, y_test, alphas) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conformal vs. symmetric band at matched abstention, for each alpha."""
    p_cal, p_test = np.asarray(p_cal, float), np.asarray(p_test, float)
    y_cal, y_test = np.asarray(y_cal).astype(int), np.asarray(y_test).astype(int)
    rows, ops = [], []
    for a in alphas:
        lo, hi, q0, q1 = mondrian_cutoffs(p_cal, y_cal, a)
        conf_test = sets_from_cutoffs(p_test, lo, hi)
        abst_cal = sets_from_cutoffs(p_cal, lo, hi).sum(axis=1).__eq__(2).mean()
        w = symmetric_halfwidth(p_cal, abst_cal)
        band_test = sets_from_cutoffs(p_test, 0.5 - w, 0.5 + w)
        same = (conf_test == band_test).all(axis=1).mean()
        for name, sets, c_lo, c_hi in (
            ("Mondrian conformal", conf_test, lo, hi),
            ("Symmetric band", band_test, 0.5 - w, 0.5 + w),
        ):
            rows.append({"alpha": a, "rule": name, "cut_lo": c_lo, "cut_hi": c_hi,
                         **describe(sets, y_test), "same_decision_as_conformal": same})
        d = describe(conf_test, y_test)
        ops.append({"alpha": a, "q0": q0, "q1": q1, "cut_lo": lo, "cut_hi": hi,
                    "auto_approved": d["auto_approved"],
                    "default_rate_auto_approved": d["default_rate_auto_approved"],
                    "single_default": d["single_default"],
                    "precision_single_default": d["precision_single_default"],
                    "referred": d["abstention"]})
    return pd.DataFrame(rows), pd.DataFrame(ops)


# --------------------------------------------------------------------------- #
# Experiment wiring (mirrors 03_conformal_core.py)
# --------------------------------------------------------------------------- #
def main() -> None:
    import mlflow
    from conformalpy.classifier import ConformalClassifier
    from conformalpy.nonconformity import lac_nonconformity
    from hydra import compose, initialize_config_dir

    from dslib.data_utils import load_and_split
    from dslib.mlflow_config import load_mlflow_config

    exp_dir = Path(__file__).parent
    with initialize_config_dir(config_dir=str(exp_dir / "config"), version_base=None):
        cfg = compose(config_name="globafa2026")
    load_mlflow_config().validate_and_log()

    features = list(cfg.data.features.numerical) + list(cfg.data.features.categorical)
    splits = load_and_split(
        data_path=exp_dir / cfg.data.file,
        date_column=cfg.data.splits.date_column,
        train_cutoff=cfg.data.splits.train_cutoff,
        calibration_cutoff=cfg.data.splits.calibration_cutoff,
        target=cfg.data.target,
        features=features,
    )
    X_cal, y_cal = splits["calibration"]
    X_test, y_test = splits["test"]

    experiment = mlflow.get_experiment_by_name(cfg.experiment.name)
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{cfg.experiment.run_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    pipeline = mlflow.sklearn.load_model(f"runs:/{runs.iloc[0].run_id}/model")

    p_cal = pipeline.predict_proba(X_cal)[:, 1]
    p_test = pipeline.predict_proba(X_test)[:, 1]
    y_cal_a, y_test_a = np.asarray(y_cal).astype(int), np.asarray(y_test).astype(int)
    alphas = list(cfg.alpha_sensitivity.grid_coarse)

    # 1. Equivalence with the library's own sets and p-values
    conf_clf = ConformalClassifier(
        model=pipeline, alpha=cfg.conformal.alpha,
        nonconformity_function=lac_nonconformity, mondrian=True,
    )
    conf_clf.calibrate(X_cal, y_cal)
    lib_sets = np.asarray(conf_clf.predict(X_test, alpha=alphas)).astype(bool)  # (n, 2, n_alphas)
    for i, a in enumerate(alphas):
        lo, hi, q0, q1 = mondrian_cutoffs(p_cal, y_cal_a, a)
        mismatch = (sets_from_cutoffs(p_test, lo, hi) != lib_sets[:, :, i]).any(axis=1).mean()
        print(f"alpha={a:.2f}  q0={q0:.4f} q1={q1:.4f}  cut-offs on p: [{lo:.4f}, {hi:.4f}]  "
              f"loans where cut-off rule != library set: {mismatch:.6%}")
    P = conf_clf.predict_p_values(X_test)
    rho = spearmanr(p_test, P[:, 1] - P[:, 0]).statistic
    print(f"Spearman(p, evidence margin) on test = {rho:.6f}")
    print(f"Spearman(p, p1) = {spearmanr(p_test, P[:, 1]).statistic:.6f}   "
          f"Spearman(p, p0) = {spearmanr(p_test, P[:, 0]).statistic:.6f}")

    # 2-3. Baseline and operational table
    baseline, ops = compare(p_cal, y_cal_a, p_test, y_test_a, alphas)
    out = exp_dir / "results"
    out.mkdir(exist_ok=True)
    baseline.to_csv(out / "probability_baseline.csv", index=False)
    ops.to_csv(out / "alpha_operational.csv", index=False)
    (out / "probability_baseline.tex").write_text(baseline.to_latex(index=False, float_format="%.4f"))
    (out / "alpha_operational.tex").write_text(ops.to_latex(index=False, float_format="%.4f"))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n== Conformal vs. symmetric band (test set) ==\n", baseline.round(4).to_string(index=False))
    print("\n== Operational reading of the alpha sweep (test set) ==\n", ops.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
