"""
Constrained 4-source RegMix surrogate fitting, D-optimal slate generation,
paired multi-seed confirmation gating, and iso-share end-of-PT annealing calculator.

Anchored on the v8.1 pretraining pools:
    fineweb_pt15                0.30
    final_finemath_complement   0.26
    final_finemath_checked      0.12
    final_codeparrot_clean      0.32

Subcommands:
    generate-design   Fedorov D-optimal 16-point slate inside P_explore (M00 = anchor pinned)
    fit               Dual centered-scaled WLS-Ridge (Model A 10p vs Model B 8p) with exact
                      closed-form LOO, companion prose surface guardrail, dynamic supply-BPE
                      production ceilings, and heteroskedastic parametric bootstrap (B=2,000)
    confirm           Paired multi-seed confirmation gate (3/3 wins, delta >= max(0.005, 2*SE),
                      prose & dev-suite guardrails)
    anneal-mixtures   Exact iso-share Phase-1 / Phase-2 mixture solver for --final-mixture

Examples:
    python -m scripts.fit_mixture_regression generate-design --output slate.json
    python -m scripts.fit_mixture_regression fit --input runs.json --output-mixture best.json --output-report report.json
    python -m scripts.fit_mixture_regression confirm --input paired.json --output report.json
    python -m scripts.fit_mixture_regression anneal-mixtures --target-mixture configs/mixtures/final_pt.json \\
        --phase2-mixture phase2.json --phase2-frac 0.15 --output-phase1 phase1.json --output-phase2 phase2_out.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SOURCES: tuple[str, ...] = (
    "fineweb_pt15",
    "final_finemath_complement",
    "final_finemath_checked",
    "final_codeparrot_clean",
)
ANCHOR_WEIGHTS_MAP: dict[str, float] = {
    "fineweb_pt15": 0.30,
    "final_finemath_complement": 0.26,
    "final_finemath_checked": 0.12,
    "final_codeparrot_clean": 0.32,
}
DEFAULT_EXPLORE_BOUNDS: dict[str, tuple[float, float]] = {
    "fineweb_pt15": (0.20, 0.45),
    "final_finemath_complement": (0.14, 0.38),
    "final_finemath_checked": (0.04, 0.22),
    "final_codeparrot_clean": (0.20, 0.44),
}
HARD_MIN_FINEWEB: float = 0.20
DEFAULT_PT_TOKENS: int = 7146 * 512 * 1024  # 3,746,562,048 tokens (97.99% <= 98% budget plan)
DEFAULT_HEADROOM_FACTOR: float = 1.25
RIDGE_GRID: tuple[float, ...] = (0.0, 1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0)
SURROGATE_MIN_LOO_R2: float = 0.50
SURROGATE_MIN_SPEARMAN: float = 0.65
DEFAULT_PROSE_DELTA: float = 0.03
DEFAULT_BOOTSTRAP_SAMPLES: int = 2000
DEFAULT_CONFIRM_MIN_DELTA: float = 0.005
DEFAULT_CONFIRM_SE_MULT: float = 2.0
DEFAULT_CONFIRM_MIN_SEEDS: int = 3
DEV_LOSS_SUFFIX: str = "dev_loss.json"


# -----------------------------------------------------------------------------
# Parsing & Formatting Helpers


def parse_mixture_spec(spec: str | dict[str, Any]) -> dict[str, float]:
    """Parse a mixture JSON path, inline JSON, or 'source:weight,...' string into normalized weights."""
    if isinstance(spec, dict):
        raw = spec.get("sources", spec)
    elif os.path.exists(spec):
        with open(spec, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        raw = loaded.get("sources", loaded) if isinstance(loaded, dict) else loaded
    elif spec.strip().startswith("{"):
        loaded = json.loads(spec)
        raw = loaded.get("sources", loaded) if isinstance(loaded, dict) else loaded
    else:
        raw = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            name, _, weight = part.partition(":")
            raw[name.strip()] = float(weight) if weight else 1.0
    weights = {str(k): float(v) for k, v in raw.items()}
    if not weights or any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError(f"Invalid mixture weights: {weights}")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Mixture weights must sum to a positive value: {weights}")
    return {k: v / total for k, v in weights.items()}


def parse_json_or_path(spec: str | dict[str, Any] | list[Any] | None) -> Any:
    if spec is None or isinstance(spec, (dict, list)):
        return spec
    if os.path.exists(spec):
        with open(spec, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(spec)


def format_mixture_cli(weights: dict[str, float], decimals: int = 4) -> str:
    """Compact 'source:weight,...' form for base_train --mixture."""
    parts = []
    for name, w in weights.items():
        if w > 1e-9:
            parts.append(f"{name}:{w:.{decimals}f}")
    return ",".join(parts)


def weights_vec(mixture: dict[str, float], sources: tuple[str, ...]) -> np.ndarray:
    vec = np.array([float(mixture.get(s, 0.0)) for s in sources], dtype=float)
    total = float(np.sum(vec))
    if total <= 0:
        raise ValueError(f"Mixture has zero total weight on sources {sources}: {mixture}")
    return vec / total


def vec_to_dict(vec: np.ndarray, sources: tuple[str, ...], decimals: int | None = None) -> dict[str, float]:
    vals = [float(x) for x in vec]
    if decimals is not None:
        rounded = [round(v, decimals) for v in vals]
        # Preserve exact sum=1.0 on the largest weight
        diff = round(1.0 - sum(rounded), decimals)
        if abs(diff) > 0:
            max_idx = int(np.argmax(rounded))
            rounded[max_idx] = round(rounded[max_idx] + diff, decimals)
        vals = rounded
    return {s: v for s, v in zip(sources, vals, strict=True)}


def anchor_vector(sources: tuple[str, ...], custom_anchor: dict[str, float] | None = None) -> np.ndarray:
    if custom_anchor is not None:
        return weights_vec(custom_anchor, sources)
    if all(s in ANCHOR_WEIGHTS_MAP for s in sources):
        return weights_vec(ANCHOR_WEIGHTS_MAP, sources)
    return np.full(len(sources), 1.0 / len(sources), dtype=float)


# -----------------------------------------------------------------------------
# Bounds, Supply Ceilings & Simplex Grid


def resolve_bounds(
    sources: tuple[str, ...] = DEFAULT_SOURCES,
    *,
    custom_bounds: dict[str, Any] | None = None,
    supply_bpe: dict[str, float] | None = None,
    pt_tokens: int = DEFAULT_PT_TOKENS,
    headroom: float = DEFAULT_HEADROOM_FACTOR,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Resolve per-source [lo, hi] bounds with hard fineweb_pt15 >= 0.20 and optional 1.25x supply ceilings."""
    if pt_tokens <= 0:
        raise ValueError(f"pt_tokens must be positive, got {pt_tokens}")
    if headroom <= 0:
        raise ValueError(f"headroom must be positive, got {headroom}")

    bounds_map: dict[str, tuple[float, float]] = {}
    for s in sources:
        lo, hi = DEFAULT_EXPLORE_BOUNDS.get(s, (0.0, 1.0))
        if custom_bounds and s in custom_bounds:
            entry = custom_bounds[s]
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                lo, hi = float(entry[0]), float(entry[1])
            elif isinstance(entry, str) and ":" in entry:
                a, b = entry.split(":", 1)
                lo, hi = float(a), float(b)
            else:
                raise ValueError(f"Invalid bound specification for {s}: {entry!r}")
        bounds_map[s] = (lo, hi)

    # Hard lower bound on fineweb_pt15 prose floor
    if "fineweb_pt15" in bounds_map:
        lo, hi = bounds_map["fineweb_pt15"]
        if hi < HARD_MIN_FINEWEB - 1e-9:
            raise ValueError(
                f"fineweb_pt15 upper bound {hi:.4f} violates hard floor >= {HARD_MIN_FINEWEB:.2f}"
            )
        bounds_map["fineweb_pt15"] = (max(lo, HARD_MIN_FINEWEB), hi)

    # Dynamic zero-wrap production ceilings: w_max_prod[i] = S_i / (headroom * T_PT)
    if supply_bpe:
        for s in sources:
            if s not in supply_bpe:
                continue
            supply = float(supply_bpe[s])
            if not math.isfinite(supply) or supply < 0:
                raise ValueError(f"Invalid supply_bpe for {s}: {supply}")
            ceil_i = supply / (headroom * float(pt_tokens))
            lo, hi = bounds_map[s]
            new_hi = min(hi, ceil_i)
            if new_hi < lo - 1e-9:
                raise ValueError(
                    f"Supply ceiling for {s} ({new_hi:.4f} from supply={supply:.0f}, "
                    f"T_PT={pt_tokens}, headroom={headroom}) is below lower bound {lo:.4f}"
                )
            bounds_map[s] = (lo, max(lo, new_hi))

    lows = np.array([bounds_map[s][0] for s in sources], dtype=float)
    highs = np.array([bounds_map[s][1] for s in sources], dtype=float)
    if np.any(lows < -1e-9) or np.any(highs > 1.0 + 1e-9) or np.any(lows > highs + 1e-9):
        raise ValueError(f"Invalid bounds: {bounds_map}")
    if float(np.sum(lows)) > 1.0 + 1e-9 or float(np.sum(highs)) < 1.0 - 1e-9:
        raise ValueError(
            f"Bounds define an empty simplex polytope (sum(lo)={np.sum(lows):.4f}, sum(hi)={np.sum(highs):.4f})"
        )
    return lows, highs, bounds_map


def simplex_grid(
    lows: np.ndarray,
    highs: np.ndarray,
    *,
    step: float = 0.01,
    include_points: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Generate exact bounded simplex grid points with spacing `step`."""
    if step <= 0 or step > 0.5:
        raise ValueError(f"grid step must be in (0, 0.5], got {step}")
    k = len(lows)
    n = round(1.0 / step)
    if not math.isclose(n * step, 1.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"1.0 must be an integer multiple of step={step}")

    lo_int = [math.ceil(lo * n - 1e-9) for lo in lows]
    hi_int = [math.floor(hi * n + 1e-9) for hi in highs]

    rows: list[np.ndarray] = []
    if k == 4:
        # Fast vectorized construction for 4 sources
        g1 = np.arange(lo_int[1], hi_int[1] + 1)
        g2 = np.arange(lo_int[2], hi_int[2] + 1)
        g3 = np.arange(lo_int[3], hi_int[3] + 1)
        if len(g1) > 0 and len(g2) > 0 and len(g3) > 0:
            m1, m2, m3 = np.meshgrid(g1, g2, g3, indexing="ij")
            m1 = m1.ravel()
            m2 = m2.ravel()
            m3 = m3.ravel()
            m0 = n - (m1 + m2 + m3)
            ok = (m0 >= lo_int[0]) & (m0 <= hi_int[0])
            if np.any(ok):
                grid = np.column_stack([m0[ok], m1[ok], m2[ok], m3[ok]]).astype(float) / float(n)
                rows.append(grid)
    else:
        acc: list[list[int]] = []

        def _rec(idx: int, remaining: int, prefix: list[int]) -> None:
            if idx == k - 1:
                if lo_int[idx] <= remaining <= hi_int[idx]:
                    acc.append([*prefix, remaining])
                return
            min_rest = sum(lo_int[idx + 1 :])
            max_rest = sum(hi_int[idx + 1 :])
            start = max(lo_int[idx], remaining - max_rest)
            stop = min(hi_int[idx], remaining - min_rest)
            for v in range(start, stop + 1):
                _rec(idx + 1, remaining - v, [*prefix, v])

        _rec(0, n, [])
        if acc:
            rows.append(np.asarray(acc, dtype=float) / float(n))

    # Optionally include exact points (e.g. anchor) if feasible
    if include_points:
        extra = []
        for pt in include_points:
            pt = np.asarray(pt, dtype=float)
            if (
                len(pt) == k
                and math.isclose(float(np.sum(pt)), 1.0, abs_tol=1e-6)
                and np.all(pt >= lows - 1e-9)
                and np.all(pt <= highs + 1e-9)
            ):
                extra.append(pt / float(np.sum(pt)))
        if extra:
            rows.append(np.vstack(extra))

    if not rows:
        raise ValueError("No feasible grid points inside the specified polytope bounds")
    combined = np.vstack(rows)
    # Deduplicate up to 1e-9
    _, uniq_idx = np.unique(np.round(combined, 9), axis=0, return_index=True)
    return combined[np.sort(uniq_idx)]


# -----------------------------------------------------------------------------
# Centered-Scaled Dual Candidate Models (Model A: 10p, Model B: 8p)


def _weighted_mean_std(vals: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if weights is None:
        mean = np.mean(vals, axis=0)
        std = np.std(vals, axis=0)
    else:
        w = np.asarray(weights, dtype=float)
        w = w / float(np.sum(w))
        mean = np.sum(vals * w[:, None], axis=0)
        var = np.sum(((vals - mean[None, :]) ** 2) * w[:, None], axis=0)
        std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _raw_coords_model_a(W: np.ndarray) -> np.ndarray:
    """Free simplex coordinates (w_comp, w_chk, w_cp) for 4-source Model A."""
    if W.shape[1] != 4:
        raise ValueError(f"Model A (10p) requires 4 sources, got {W.shape[1]}")
    return W[:, 1:4]


def _raw_coords_model_b(W: np.ndarray) -> np.ndarray:
    """3-macro + checked-ratio coordinates (w_math, w_cp, r = w_chk/(w_comp+w_chk)) for Model B."""
    if W.shape[1] != 4:
        raise ValueError(f"Model B (8p) requires 4 sources, got {W.shape[1]}")
    w_comp = W[:, 1]
    w_chk = W[:, 2]
    w_cp = W[:, 3]
    w_math = w_comp + w_chk
    ratio = w_chk / np.maximum(w_math, 1e-12)
    return np.column_stack([w_math, w_cp, ratio])


def design_matrix_model_a(
    W: np.ndarray,
    *,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """10-parameter centered-scaled quadratic: [1, z1, z2, z3, z1^2, z2^2, z3^2, z1z2, z1z3, z2z3]."""
    raw = _raw_coords_model_a(W)
    if means is None or stds is None:
        means, stds = _weighted_mean_std(raw, weights)
    z = (raw - means[None, :]) / stds[None, :]
    z1, z2, z3 = z[:, 0], z[:, 1], z[:, 2]
    ones = np.ones(len(W), dtype=float)
    X = np.column_stack([ones, z1, z2, z3, z1 * z1, z2 * z2, z3 * z3, z1 * z2, z1 * z3, z2 * z3])
    return X, means, stds


def design_matrix_model_b(
    W: np.ndarray,
    *,
    means: np.ndarray | None = None,
    stds: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-parameter centered-scaled 3-macro + checked-ratio: [1, u_math, u_cp, u_r, u_math^2, u_cp^2, u_math*u_cp, u_r^2]."""
    raw = _raw_coords_model_b(W)
    if means is None or stds is None:
        means, stds = _weighted_mean_std(raw, weights)
    u = (raw - means[None, :]) / stds[None, :]
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    ones = np.ones(len(W), dtype=float)
    X = np.column_stack([ones, u1, u2, u3, u1 * u1, u2 * u2, u1 * u2, u3 * u3])
    return X, means, stds


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "model_a_10p": {
        "builder": design_matrix_model_a,
        "penalty_diag": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float),
        "feature_names": (
            "intercept",
            "z_comp",
            "z_chk",
            "z_cp",
            "z_comp^2",
            "z_chk^2",
            "z_cp^2",
            "z_comp*z_chk",
            "z_comp*z_cp",
            "z_chk*z_cp",
        ),
        "num_params": 10,
    },
    "model_b_8p": {
        "builder": design_matrix_model_b,
        "penalty_diag": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=float),
        "feature_names": (
            "intercept",
            "u_math",
            "u_cp",
            "u_checked_ratio",
            "u_math^2",
            "u_cp^2",
            "u_math*u_cp",
            "u_checked_ratio^2",
        ),
        "num_params": 8,
    },
}


# -----------------------------------------------------------------------------
# Heteroskedastic WLS-Ridge & Exact Closed-Form Weighted LOO


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling (pure numpy)."""
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation coefficient (pure numpy)."""
    if len(y_true) < 2:
        return float("nan")
    r1 = _average_ranks(y_true)
    r2 = _average_ranks(y_pred)
    r1 -= np.mean(r1)
    r2 -= np.mean(r2)
    denom = float(np.sqrt(np.sum(r1 * r1) * np.sum(r2 * r2)))
    if denom <= 0:
        return 0.0
    return float(np.sum(r1 * r2) / denom)


def fit_wls_ridge(
    X: np.ndarray,
    y: np.ndarray,
    n_weights: np.ndarray,
    penalty_diag: np.ndarray,
    lam: float,
) -> dict[str, Any]:
    """Fit heteroskedastic WLS-Ridge and compute exact closed-form weighted LOO diagnostics."""
    W_vec = np.asarray(n_weights, dtype=float)
    if np.any(W_vec <= 0):
        raise ValueError("All precision weights n_i must be strictly positive")
    y = np.asarray(y, dtype=float)
    p = X.shape[1]
    A = X.T @ (W_vec[:, None] * X) + float(lam) * np.diag(penalty_diag)
    cond = float(np.linalg.cond(A))
    if not math.isfinite(cond) or cond > 1e12:
        return {
            "valid": False,
            "lam": float(lam),
            "loo_rmse_wls": float("inf"),
            "reason": f"ill-conditioned system (cond={cond:.2e})",
        }
    try:
        A_inv = np.linalg.solve(A, np.eye(p, dtype=float))
    except np.linalg.LinAlgError:
        return {
            "valid": False,
            "lam": float(lam),
            "loo_rmse_wls": float("inf"),
            "reason": "singular system",
        }
    M_solve = A_inv @ (X.T * W_vec[None, :])  # (p, M)
    beta = M_solve @ y
    y_hat = X @ beta
    H = X @ M_solve  # H(lam) = X (X^T W X + lam P)^{-1} X^T W
    h_diag = np.diag(H)
    if np.any(1.0 - h_diag <= 1e-8):
        return {
            "valid": False,
            "lam": float(lam),
            "loo_rmse_wls": float("inf"),
            "reason": "exact-leverage point (1 - H_ii <= 1e-8)",
        }

    resid = y - y_hat
    loo_resid = resid / (1.0 - h_diag)
    y_loo = y - loo_resid
    w_sum = float(np.sum(W_vec))
    loo_mse_wls = float(np.sum(W_vec * (loo_resid ** 2)) / w_sum)
    loo_rmse_wls = float(math.sqrt(max(loo_mse_wls, 0.0)))
    loo_rmse_unweighted = float(math.sqrt(float(np.mean(loo_resid ** 2))))
    y_bar_w = float(np.sum(W_vec * y) / w_sum)
    ss_tot_w = float(np.sum(W_vec * ((y - y_bar_w) ** 2)))
    ss_loo_w = float(np.sum(W_vec * (loo_resid ** 2)))
    loo_r2 = float(1.0 - ss_loo_w / ss_tot_w) if ss_tot_w > 0 else float("-inf")
    rho = spearman_rho(y, y_loo)
    df_eff = float(np.trace(H))
    resid_df = max(1.0, float(len(y)) - df_eff)
    sigma_resid_wls = float(math.sqrt(max(float(np.sum(W_vec * (resid ** 2))) / resid_df, 0.0)))

    return {
        "valid": True,
        "lam": float(lam),
        "beta": beta,
        "y_hat": y_hat,
        "y_loo": y_loo,
        "H": H,
        "h_diag": h_diag,
        "M_solve": M_solve,
        "cond": cond,
        "df_eff": df_eff,
        "sigma_resid_wls": sigma_resid_wls,
        "loo_rmse_wls": loo_rmse_wls,
        "loo_rmse_unweighted": loo_rmse_unweighted,
        "loo_r2": loo_r2,
        "loo_spearman": rho,
    }


def select_best_surrogate(
    W: np.ndarray,
    y: np.ndarray,
    n_weights: np.ndarray,
    *,
    ridge_grid: tuple[float, ...] = RIDGE_GRID,
    models: tuple[str, ...] = ("model_a_10p", "model_b_8p"),
) -> dict[str, Any]:
    """Fit Model A (10p) and Model B (8p) across ridge_grid and select lowest WLS LOO RMSE."""
    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for model_name in models:
        spec = MODEL_SPECS[model_name]
        X, means, stds = spec["builder"](W, weights=n_weights)
        for lam in ridge_grid:
            res = fit_wls_ridge(X, y, n_weights, spec["penalty_diag"], lam)
            entry = {
                **res,
                "model": model_name,
                "num_params": spec["num_params"],
                "feature_names": spec["feature_names"],
                "means": means,
                "stds": stds,
                "X": X,
            }
            candidates.append(entry)
            if not entry["valid"]:
                continue
            if best is None:
                best = entry
            else:
                # Primary: lowest WLS LOO RMSE; tie-break: fewer params, then larger lambda
                cur_key = (round(entry["loo_rmse_wls"], 12), entry["num_params"], -entry["lam"])
                best_key = (round(best["loo_rmse_wls"], 12), best["num_params"], -best["lam"])
                if cur_key < best_key:
                    best = entry

    if best is None:
        raise ValueError("No valid WLS-Ridge surrogate fit could be obtained from the supplied points")

    gate_passed = (
        math.isfinite(best["loo_r2"])
        and math.isfinite(best["loo_spearman"])
        and best["loo_r2"] >= SURROGATE_MIN_LOO_R2
        and best["loo_spearman"] >= SURROGATE_MIN_SPEARMAN
    )
    best["surrogate_gate_passed"] = bool(gate_passed)
    best["candidates_summary"] = [
        {
            "model": c["model"],
            "lam": c["lam"],
            "valid": c["valid"],
            "loo_rmse_wls": None if not c["valid"] else c["loo_rmse_wls"],
            "loo_r2": None if not c["valid"] else c["loo_r2"],
            "loo_spearman": None if not c["valid"] else c["loo_spearman"],
            "df_eff": None if not c["valid"] else c["df_eff"],
        }
        for c in candidates
    ]
    return best


def predict_surrogate(fit: dict[str, Any], W: np.ndarray) -> np.ndarray:
    spec = MODEL_SPECS[fit["model"]]
    X, _, _ = spec["builder"](W, means=fit["means"], stds=fit["stds"])
    return X @ fit["beta"]


# -----------------------------------------------------------------------------
# Heteroskedastic Parametric Bootstrap


def run_parametric_bootstrap(
    fit: dict[str, Any],
    W_feasible: np.ndarray,
    w_opt: np.ndarray,
    w_anchor: np.ndarray,
    n_weights: np.ndarray,
    sources: tuple[str, ...],
    *,
    sigma_seed: float = 0.0,
    num_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Heteroskedastic parametric bootstrap: eps_i^(b) ~ N(0, sigma^2 / n_i)."""
    if num_bootstrap <= 0:
        raise ValueError(f"num_bootstrap must be positive, got {num_bootstrap}")
    W_vec = np.asarray(n_weights, dtype=float)
    sigma_resid = float(fit["sigma_resid_wls"])
    sigma = max(sigma_resid, float(sigma_seed))

    spec = MODEL_SPECS[fit["model"]]
    X_cand, _, _ = spec["builder"](W_feasible, means=fit["means"], stds=fit["stds"])
    x_opt, _, _ = spec["builder"](w_opt[None, :], means=fit["means"], stds=fit["stds"])
    x_anch, _, _ = spec["builder"](w_anchor[None, :], means=fit["means"], stds=fit["stds"])
    x_opt = x_opt[0]
    x_anch = x_anch[0]

    M_solve = fit["M_solve"]  # (p, M)
    y_hat = fit["y_hat"]  # (M,)
    noise_scale = sigma / np.sqrt(W_vec)  # (M,)

    rng = np.random.default_rng(seed)
    boot_opts = np.empty((num_bootstrap, len(sources)), dtype=float)
    gains_fixed = np.empty(num_bootstrap, dtype=float)

    chunk = 500
    for start in range(0, num_bootstrap, chunk):
        stop = min(num_bootstrap, start + chunk)
        b_size = stop - start
        eps = rng.normal(0.0, 1.0, size=(b_size, len(y_hat))) * noise_scale[None, :]
        Y_boot = y_hat[None, :] + eps
        Betas = Y_boot @ M_solve.T  # (b_size, p)
        preds = Betas @ X_cand.T  # (b_size, N_cand)
        best_idx = np.argmin(preds, axis=1)
        boot_opts[start:stop] = W_feasible[best_idx]
        # Evaluate fixed predicted optimum w_opt vs w_anchor under bootstrap parameter uncertainty
        f_opt = Betas @ x_opt
        f_anch = Betas @ x_anch
        gains_fixed[start:stop] = f_anch - f_opt

    prob_beats_anchor = float(np.mean(gains_fixed > 0.0))
    ci_95 = {
        s: [float(np.percentile(boot_opts[:, idx], 2.5)), float(np.percentile(boot_opts[:, idx], 97.5))]
        for idx, s in enumerate(sources)
    }
    means_w = {s: float(np.mean(boot_opts[:, idx])) for idx, s in enumerate(sources)}
    gain_ci_95 = [float(np.percentile(gains_fixed, 2.5)), float(np.percentile(gains_fixed, 97.5))]
    return {
        "num_bootstrap": int(num_bootstrap),
        "seed": int(seed),
        "sigma_resid_wls": sigma_resid,
        "sigma_seed": float(sigma_seed),
        "sigma_used": sigma,
        "prob_beats_anchor": prob_beats_anchor,
        "predicted_gain_ci_95": gain_ci_95,
        "weight_mean": means_w,
        "weight_ci_95": ci_95,
    }


# -----------------------------------------------------------------------------
# Fedorov D-Optimal Design Generator


def generate_d_optimal_design(
    sources: tuple[str, ...] = DEFAULT_SOURCES,
    *,
    num_points: int = 16,
    custom_bounds: dict[str, Any] | None = None,
    anchor: dict[str, float] | None = None,
    interior_pins: list[dict[str, float] | list[float]] | None = None,
    anchor_seeds: int = 3,
    candidate_step: float = 0.02,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a Fedorov D-optimal slate inside P_explore with M00 = anchor pinned."""
    if num_points < 10:
        raise ValueError(f"10-parameter quadratic design requires num_points >= 10, got {num_points}")
    if anchor_seeds < 1:
        raise ValueError(f"anchor_seeds must be >= 1, got {anchor_seeds}")
    lows, highs, bounds_map = resolve_bounds(sources, custom_bounds=custom_bounds)
    w0 = anchor_vector(sources, anchor)
    if np.any(w0 < lows - 1e-9) or np.any(w0 > highs + 1e-9):
        raise ValueError(f"Anchor {w0.tolist()} lies outside bounds {bounds_map}")

    pinned_vecs: list[np.ndarray] = [w0]
    if interior_pins:
        for pin in interior_pins:
            if isinstance(pin, dict):
                v = weights_vec(pin, sources)
            else:
                v = np.asarray(pin, dtype=float)
                v = v / float(np.sum(v))
            if np.any(v < lows - 1e-9) or np.any(v > highs + 1e-9):
                raise ValueError(f"Interior pin {v.tolist()} lies outside bounds {bounds_map}")
            pinned_vecs.append(v)

    if len(pinned_vecs) > num_points:
        raise ValueError(f"Number of pinned points ({len(pinned_vecs)}) exceeds num_points ({num_points})")

    pool = simplex_grid(lows, highs, step=candidate_step, include_points=pinned_vecs)
    if len(pool) < num_points:
        raise ValueError(f"Candidate pool size ({len(pool)}) is smaller than num_points ({num_points})")

    # Locate pinned indices in pool
    pinned_indices: list[int] = []
    for pv in pinned_vecs:
        dists = np.linalg.norm(pool - pv[None, :], axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > 1e-6:
            raise RuntimeError("Pinned vector was not inserted into candidate pool")
        if idx not in pinned_indices:
            pinned_indices.append(idx)

    X_pool, _, _ = design_matrix_model_a(pool)
    p = X_pool.shape[1]
    reg = 1e-8 * np.eye(p, dtype=float)

    # Weights per slot: M00 gets anchor_seeds, others get 1.0
    slot_weights = np.ones(num_points, dtype=float)
    slot_weights[0] = float(anchor_seeds)

    # Greedy sequential D-optimal initialization
    selected = list(pinned_indices)
    selected_set = set(selected)
    M = reg.copy()
    for slot_idx, cand_idx in enumerate(selected):
        x = X_pool[cand_idx]
        M += slot_weights[slot_idx] * np.outer(x, x)

    rng = np.random.default_rng(seed)
    while len(selected) < num_points:
        M_inv = np.linalg.solve(M, np.eye(p, dtype=float))
        leverages = np.sum((X_pool @ M_inv) * X_pool, axis=1)
        for idx in selected_set:
            leverages[idx] = -np.inf
        # Small deterministic tie-break jitter
        max_lev = float(np.max(leverages))
        ties = np.flatnonzero(leverages >= max_lev - 1e-10)
        best_c = int(rng.choice(ties)) if len(ties) > 1 else int(ties[0])
        selected.append(best_c)
        selected_set.add(best_c)
        x = X_pool[best_c]
        M += np.outer(x, x)

    # Fedorov pairwise exchange refinement on unpinned slots
    n_pinned = len(pinned_indices)
    for _ in range(50):
        improved = False
        for slot in range(n_pinned, num_points):
            cur_idx = selected[slot]
            x_cur = X_pool[cur_idx]
            M_minus = M - np.outer(x_cur, x_cur)
            try:
                M_minus_inv = np.linalg.solve(M_minus, np.eye(p, dtype=float))
            except np.linalg.LinAlgError:
                continue
            gains = np.sum((X_pool @ M_minus_inv) * X_pool, axis=1)
            for idx in selected_set:
                if idx != cur_idx:
                    gains[idx] = -np.inf
            best_c = int(np.argmax(gains))
            if best_c != cur_idx and gains[best_c] > gains[cur_idx] + 1e-9:
                selected_set.remove(cur_idx)
                selected_set.add(best_c)
                selected[slot] = best_c
                M = M_minus + np.outer(X_pool[best_c], X_pool[best_c])
                improved = True
        if not improved:
            break

    X_design = X_pool[selected]
    info_mat = X_design.T @ (slot_weights[:, None] * X_design)
    sign, logdet = np.linalg.slogdet(info_mat)
    cond = float(np.linalg.cond(info_mat))

    points = []
    for i, cand_idx in enumerate(selected):
        w_dict = vec_to_dict(pool[cand_idx], sources, decimals=4)
        points.append(
            {
                "id": f"M{i:02d}",
                "pinned": i < n_pinned,
                "seeds": int(slot_weights[i]),
                "weights": w_dict,
                "mixture_cli": format_mixture_cli(w_dict, decimals=4),
            }
        )

    return {
        "sources": list(sources),
        "num_points": num_points,
        "anchor_seeds": int(anchor_seeds),
        "bounds": {s: list(bounds_map[s]) for s in sources},
        "d_opt_logdet": float(logdet) if sign > 0 else float("-inf"),
        "info_matrix_cond": cond,
        "points": points,
    }


# -----------------------------------------------------------------------------
# Run Record Loading & Aggregation


def _mixture_from_sibling_run_record(dev_loss_path: str) -> dict[str, float] | None:
    """Fallback to sibling *run_record.json base_train stage mixture if dev_loss.json omitted it."""
    directory = os.path.dirname(dev_loss_path) or "."
    candidates = sorted(name for name in os.listdir(directory) if name.endswith("run_record.json"))
    if len(candidates) != 1:
        return None
    with open(os.path.join(directory, candidates[0]), "r", encoding="utf-8") as f:
        rec = json.load(f)
    ledger = rec.get("compute_ledger") if isinstance(rec, dict) else None
    stages = ledger.get("stages", []) if isinstance(ledger, dict) else (rec.get("stages", []) if isinstance(rec, dict) else [])
    for stage in reversed(stages):
        if stage.get("stage") == "base_train" and isinstance(stage.get("mixture"), dict):
            return stage["mixture"]
    if isinstance(rec, dict) and isinstance(rec.get("mixture"), dict):
        return rec["mixture"]
    return None


def load_run_records(paths: list[str], sources: tuple[str, ...] = DEFAULT_SOURCES) -> list[dict[str, Any]]:
    """Load run records from JSON/JSONL tables or directories of *dev_loss.json files."""
    records: list[dict[str, Any]] = []
    for path in paths:
        if os.path.isdir(path):
            matches = sorted(glob.glob(os.path.join(path, "**", f"*{DEV_LOSS_SUFFIX}"), recursive=True))
            for m in matches:
                with open(m, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "dev_loss" not in data:
                    continue
                if "mixture" not in data and "weights" not in data:
                    sibling_mix = _mixture_from_sibling_run_record(m)
                    if sibling_mix is not None:
                        data = {**data, "mixture": sibling_mix}
                if "mixture" in data or "weights" in data:
                    records.append(data)
        else:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if not text:
                continue
            if path.endswith(".jsonl"):
                for line in text.splitlines():
                    if line.strip():
                        records.append(json.loads(line))
            else:
                obj = json.loads(text)
                if isinstance(obj, list):
                    records.extend(obj)
                elif isinstance(obj, dict) and "runs" in obj:
                    records.extend(obj["runs"])
                elif isinstance(obj, dict) and "records" in obj:
                    records.extend(obj["records"])
                elif isinstance(obj, dict):
                    records.append(obj)
    if not records:
        raise ValueError(f"No valid RegMix run records found in {paths}")
    return records


def aggregate_runs_by_mixture(
    records: list[dict[str, Any]],
    sources: tuple[str, ...] = DEFAULT_SOURCES,
    *,
    metric_key: str = "dev_loss",
    prose_key: str = "fineweb_val_bpb",
) -> dict[str, Any]:
    """Group individual seed runs by mixture vector, computing means, counts n_i, and pooled seed std."""
    grouped: dict[tuple[float, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if metric_key not in rec or rec[metric_key] is None:
            continue
        y_val = float(rec[metric_key])
        if not math.isfinite(y_val):
            raise ValueError(f"Non-finite value for '{metric_key}': {rec[metric_key]!r}")
        prose_raw = rec.get(prose_key)
        prose_val = float(prose_raw) if prose_raw is not None else None
        if prose_val is not None and not math.isfinite(prose_val):
            raise ValueError(f"Non-finite value for '{prose_key}': {prose_raw!r}")
        n_val = int(rec.get("n", 1))
        if n_val <= 0:
            raise ValueError(f"Record count 'n' must be positive, got {n_val}")
        mix_raw = rec.get("mixture") or rec.get("weights")
        if mix_raw is None:
            raise ValueError(f"Record missing 'mixture'/'weights' field: {rec}")
        mix_dict = parse_mixture_spec(mix_raw)
        vec = weights_vec(mix_dict, sources)
        key = tuple(round(float(x), 6) for x in vec)
        grouped[key].append(
            {
                "vec": vec,
                "y": y_val,
                "prose": prose_val,
                "seed": rec.get("seed"),
                "n": n_val,
                "seed_std": float(rec["seed_std"]) if rec.get("seed_std") is not None else None,
            }
        )

    if not grouped:
        raise ValueError(f"No records contained finite values for metric '{metric_key}'")

    W_list, y_list, n_list, prose_list, n_prose_list = [], [], [], [], []
    ss_seed = 0.0
    df_seed = 0
    explicit_stds = []

    for key in sorted(grouped.keys()):
        items = grouped[key]
        W_list.append(items[0]["vec"])
        total_n = sum(it["n"] for it in items)
        y_mean = float(sum(it["y"] * it["n"] for it in items) / total_n)
        y_list.append(y_mean)
        n_list.append(float(total_n))
        if all(it["n"] == 1 for it in items):
            if len(items) >= 2:
                ss_seed += float(sum((it["y"] - y_mean) ** 2 for it in items))
                df_seed += len(items) - 1
        else:
            for it in items:
                if it["seed_std"] is not None and it["n"] > 1:
                    explicit_stds.append((it["seed_std"], it["n"] - 1))
            if len(items) >= 2:
                # Between-record variance for combined summary/single records
                ss_seed += float(sum(it["n"] * ((it["y"] - y_mean) ** 2) for it in items))
                df_seed += len(items) - 1
        prose_items = [it for it in items if it["prose"] is not None]
        if prose_items:
            p_n = sum(it["n"] for it in prose_items)
            prose_list.append(float(sum(it["prose"] * it["n"] for it in prose_items) / p_n))
            n_prose_list.append(float(p_n))
        else:
            prose_list.append(None)
            n_prose_list.append(0.0)

    for std_val, df_val in explicit_stds:
        ss_seed += (std_val ** 2) * df_val
        df_seed += df_val

    sigma_seed = math.sqrt(ss_seed / df_seed) if df_seed > 0 else 0.0
    return {
        "W": np.vstack(W_list),
        "y": np.asarray(y_list, dtype=float),
        "n": np.asarray(n_list, dtype=float),
        "prose": prose_list,
        "n_prose": np.asarray(n_prose_list, dtype=float),
        "sigma_seed": float(sigma_seed),
        "seed_df": int(df_seed),
    }


# -----------------------------------------------------------------------------
# Full RegMix Fit Pipeline


def fit_regmix(
    records: list[dict[str, Any]],
    *,
    sources: tuple[str, ...] = DEFAULT_SOURCES,
    custom_bounds: dict[str, Any] | None = None,
    supply_bpe: dict[str, float] | None = None,
    pt_tokens: int = DEFAULT_PT_TOKENS,
    headroom: float = DEFAULT_HEADROOM_FACTOR,
    anchor: dict[str, float] | None = None,
    prose_delta: float = DEFAULT_PROSE_DELTA,
    grid_step: float = 0.01,
    num_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = 42,
    ridge_grid: tuple[float, ...] = RIDGE_GRID,
) -> dict[str, Any]:
    """Fit constrained 4-source RegMix surrogate, prose guardrail, and heteroskedastic bootstrap."""
    agg = aggregate_runs_by_mixture(records, sources)
    W, y, n_weights = agg["W"], agg["y"], agg["n"]
    w_anchor = anchor_vector(sources, anchor)

    surrogate = select_best_surrogate(W, y, n_weights, ridge_grid=ridge_grid)

    # Resolve production search polytope
    lows, highs, prod_bounds = resolve_bounds(
        sources,
        custom_bounds=custom_bounds,
        supply_bpe=supply_bpe,
        pt_tokens=pt_tokens,
        headroom=headroom,
    )
    W_grid = simplex_grid(lows, highs, step=grid_step, include_points=[w_anchor])

    # Companion prose response surface g_fw(w) when fineweb_val_bpb is available
    prose_indices = [i for i, v in enumerate(agg["prose"]) if v is not None]
    prose_report: dict[str, Any] | None = None
    prose_fit: dict[str, Any] | None = None
    W_feasible = W_grid
    if len(prose_indices) >= 5:
        W_p = W[prose_indices]
        y_p = np.asarray([agg["prose"][i] for i in prose_indices], dtype=float)
        n_p = agg["n_prose"][prose_indices]
        try:
            prose_fit = select_best_surrogate(W_p, y_p, n_p, ridge_grid=ridge_grid)
        except ValueError as exc:
            prose_fit = None
            prose_report = {
                "enabled": False,
                "reason": f"companion prose surface unidentifiable ({exc})",
                "grid_total": len(W_grid),
                "grid_feasible": len(W_grid),
            }
        if prose_fit is not None:
            g_grid = predict_surrogate(prose_fit, W_grid)
            g_anchor = float(predict_surrogate(prose_fit, w_anchor[None, :])[0])
            g_limit = g_anchor + float(prose_delta)
            feasible_mask = g_grid <= g_limit + 1e-12
            if not np.any(feasible_mask):
                # Fallback to anchor if all grid points violate prose ceiling
                W_feasible = w_anchor[None, :]
            else:
                W_feasible = W_grid[feasible_mask]
            prose_report = {
                "enabled": True,
                "num_mixtures": len(prose_indices),
                "model": prose_fit["model"],
                "lam": prose_fit["lam"],
                "loo_rmse_wls": prose_fit["loo_rmse_wls"],
                "loo_r2": prose_fit["loo_r2"],
                "loo_spearman": prose_fit["loo_spearman"],
                "anchor_pred_bpb": g_anchor,
                "prose_delta": float(prose_delta),
                "prose_ceiling_bpb": g_limit,
                "grid_total": len(W_grid),
                "grid_feasible": len(W_feasible),
            }
    else:
        prose_report = {
            "enabled": False,
            "reason": f"fewer than 5 mixtures with fineweb_val_bpb ({len(prose_indices)})",
            "grid_total": len(W_grid),
            "grid_feasible": len(W_grid),
        }

    # Predict optimum over prose-feasible production polytope
    preds_feasible = predict_surrogate(surrogate, W_feasible)
    best_idx = int(np.argmin(preds_feasible))
    w_opt = W_feasible[best_idx]
    f_opt = float(preds_feasible[best_idx])
    f_anchor = float(predict_surrogate(surrogate, w_anchor[None, :])[0])

    if prose_report["enabled"]:
        prose_report["opt_pred_bpb"] = float(predict_surrogate(prose_fit, w_opt[None, :])[0])

    bootstrap = run_parametric_bootstrap(
        surrogate,
        W_feasible,
        w_opt,
        w_anchor,
        n_weights,
        sources,
        sigma_seed=agg["sigma_seed"],
        num_bootstrap=num_bootstrap,
        seed=bootstrap_seed,
    )

    opt_dict = vec_to_dict(w_opt, sources, decimals=4)
    anchor_dict = vec_to_dict(w_anchor, sources, decimals=4)
    best_measured_idx = int(np.argmin(y))

    return {
        "sources": list(sources),
        "num_mixtures": len(y),
        "total_runs": int(np.sum(n_weights)),
        "pt_tokens": int(pt_tokens),
        "headroom_factor": float(headroom),
        "production_bounds": {s: list(prod_bounds[s]) for s in sources},
        "anchor_weights": anchor_dict,
        "selected_surrogate": {
            "model": surrogate["model"],
            "num_params": surrogate["num_params"],
            "lam": surrogate["lam"],
            "feature_names": list(surrogate["feature_names"]),
            "coefficients": [float(x) for x in surrogate["beta"]],
            "df_eff": surrogate["df_eff"],
            "sigma_resid_wls": surrogate["sigma_resid_wls"],
            "sigma_seed": agg["sigma_seed"],
            "loo_rmse_wls": surrogate["loo_rmse_wls"],
            "loo_rmse_unweighted": surrogate["loo_rmse_unweighted"],
            "loo_r2": surrogate["loo_r2"],
            "loo_spearman": surrogate["loo_spearman"],
            "surrogate_gate_passed": surrogate["surrogate_gate_passed"],
            "gate_thresholds": {
                "min_loo_r2": SURROGATE_MIN_LOO_R2,
                "min_loo_spearman": SURROGATE_MIN_SPEARMAN,
            },
        },
        "candidate_models": surrogate["candidates_summary"],
        "prose_guardrail": prose_report,
        "predicted_optimum": {
            "weights": opt_dict,
            "mixture_cli": format_mixture_cli(opt_dict, decimals=4),
            "predicted_dev_loss": f_opt,
            "anchor_predicted_dev_loss": f_anchor,
            "predicted_improvement": f_anchor - f_opt,
        },
        "best_measured": {
            "weights": vec_to_dict(W[best_measured_idx], sources, decimals=4),
            "dev_loss": float(y[best_measured_idx]),
            "n": int(n_weights[best_measured_idx]),
        },
        "bootstrap": bootstrap,
    }


# -----------------------------------------------------------------------------
# Paired Multi-Seed Confirmation Gate


def evaluate_confirmation(
    paired_records: list[dict[str, Any]],
    *,
    min_seeds: int = DEFAULT_CONFIRM_MIN_SEEDS,
    min_delta: float = DEFAULT_CONFIRM_MIN_DELTA,
    se_mult: float = DEFAULT_CONFIRM_SE_MULT,
    max_prose_regression: float = DEFAULT_PROSE_DELTA,
    max_dev_suite_regression: float = 0.0,
) -> dict[str, Any]:
    """Evaluate paired multi-seed confirmation gate (3/3 wins, delta >= max(0.005, 2*SE), guardrails)."""
    if not paired_records:
        raise ValueError("paired_records must be non-empty")

    deltas: list[float] = []
    prose_diffs: list[float] = []
    suite_diffs: list[float] = []
    per_seed = []

    for rec in paired_records:
        anch_loss = float(rec["anchor_dev_loss"])
        cand_loss = float(rec["candidate_dev_loss"])
        if not (math.isfinite(anch_loss) and math.isfinite(cand_loss)):
            raise ValueError(f"Non-finite dev_loss in confirmation record: {rec}")
        delta = anch_loss - cand_loss  # positive = candidate improves (lower loss)
        deltas.append(delta)
        row: dict[str, Any] = {
            "seed": rec.get("seed"),
            "anchor_dev_loss": anch_loss,
            "candidate_dev_loss": cand_loss,
            "delta": delta,
            "win": delta > 0.0,
        }
        if rec.get("anchor_fineweb_val_bpb") is not None and rec.get("candidate_fineweb_val_bpb") is not None:
            p_diff = float(rec["candidate_fineweb_val_bpb"]) - float(rec["anchor_fineweb_val_bpb"])
            if not math.isfinite(p_diff):
                raise ValueError(f"Non-finite fineweb_val_bpb in confirmation record: {rec}")
            prose_diffs.append(p_diff)
            row["fineweb_val_bpb_diff"] = p_diff
        if rec.get("anchor_dev_suite_score") is not None and rec.get("candidate_dev_suite_score") is not None:
            s_diff = float(rec["candidate_dev_suite_score"]) - float(rec["anchor_dev_suite_score"])
            if not math.isfinite(s_diff):
                raise ValueError(f"Non-finite dev_suite_score in confirmation record: {rec}")
            suite_diffs.append(s_diff)
            row["dev_suite_score_diff"] = s_diff
        per_seed.append(row)

    n = len(deltas)
    wins = sum(1 for d in deltas if d > 0.0)
    mean_delta = float(np.mean(deltas))
    if n >= 2:
        se_paired = float(np.std(deltas, ddof=1) / math.sqrt(n))
    else:
        se_paired = float("inf")
    required_delta = max(float(min_delta), float(se_mult) * se_paired)

    wins_gate = (n >= min_seeds) and (wins == n)
    delta_gate = math.isfinite(required_delta) and (mean_delta >= required_delta)

    prose_gate = True
    mean_prose_diff = None
    if prose_diffs:
        mean_prose_diff = float(np.mean(prose_diffs))
        prose_gate = mean_prose_diff <= float(max_prose_regression) + 1e-12

    dev_suite_gate = True
    mean_suite_diff = None
    if suite_diffs:
        mean_suite_diff = float(np.mean(suite_diffs))
        dev_suite_gate = mean_suite_diff >= -float(max_dev_suite_regression) - 1e-12

    passed = bool(wins_gate and delta_gate and prose_gate and dev_suite_gate)
    return {
        "passed": passed,
        "n_seeds": n,
        "wins": wins,
        "mean_delta": mean_delta,
        "se_paired": se_paired if math.isfinite(se_paired) else None,
        "required_delta": required_delta if math.isfinite(required_delta) else None,
        "mean_fineweb_val_bpb_diff": mean_prose_diff,
        "mean_dev_suite_score_diff": mean_suite_diff,
        "gates": {
            "wins_gate": wins_gate,
            "delta_gate": delta_gate,
            "prose_guardrail": prose_gate,
            "dev_suite_guardrail": dev_suite_gate,
        },
        "thresholds": {
            "min_seeds": int(min_seeds),
            "min_delta": float(min_delta),
            "se_mult": float(se_mult),
            "max_prose_regression": float(max_prose_regression),
            "max_dev_suite_regression": float(max_dev_suite_regression),
        },
        "per_seed": per_seed,
    }


# -----------------------------------------------------------------------------
# Iso-Share End-of-PT Annealing Calculator


def compute_iso_share_annealing(
    target_mixture: dict[str, float],
    phase2_mixture: dict[str, float],
    phase2_frac: float,
) -> dict[str, Any]:
    """Solve (1 - alpha) * w^(1) + alpha * w^(2) = w_bar for exact iso-share Phase-1 / Phase-2 mixtures."""
    if not math.isfinite(phase2_frac) or not (0.0 < phase2_frac < 1.0):
        raise ValueError(f"phase2_frac (alpha) must be strictly in (0, 1), got {phase2_frac}")

    target = parse_mixture_spec(target_mixture)
    phase2 = parse_mixture_spec(phase2_mixture)
    all_sources = tuple(dict.fromkeys([*target.keys(), *phase2.keys()]))

    # Maximum feasible alpha such that target[s] - alpha * phase2[s] >= 0 for all s
    alpha_limits = [target.get(s, 0.0) / phase2[s] for s in all_sources if phase2.get(s, 0.0) > 0.0]
    max_feasible_alpha = min(alpha_limits) if alpha_limits else 1.0

    phase1_raw: dict[str, float] = {}
    violations: list[str] = []
    for s in all_sources:
        t_w = target.get(s, 0.0)
        p2_w = phase2.get(s, 0.0)
        p1_w = (t_w - phase2_frac * p2_w) / (1.0 - phase2_frac)
        if p1_w < -1e-12:
            violations.append(
                f"{s}: w_bar={t_w:.6f} < alpha*w2={phase2_frac * p2_w:.6f} (w1={p1_w:.6f})"
            )
        phase1_raw[s] = max(0.0, p1_w)

    if violations:
        raise ValueError(
            f"Infeasible iso-share annealing at alpha={phase2_frac:.4f} "
            f"(max_feasible_alpha={max_feasible_alpha:.4f}): " + "; ".join(violations)
        )

    total_p1 = sum(phase1_raw.values())
    phase1 = {s: v / total_p1 for s, v in phase1_raw.items() if v > 1e-12}
    phase2_clean = {s: phase2[s] for s in all_sources if phase2.get(s, 0.0) > 1e-12}

    # Verify exact iso-share reconstruction
    max_err = max(
        abs((1.0 - phase2_frac) * phase1.get(s, 0.0) + phase2_frac * phase2_clean.get(s, 0.0) - target.get(s, 0.0))
        for s in all_sources
    )
    return {
        "phase2_frac": float(phase2_frac),
        "final_mixture_start": float(1.0 - phase2_frac),
        "max_feasible_alpha": float(max_feasible_alpha),
        "max_reconstruction_error": float(max_err),
        "target_mixture": {s: target.get(s, 0.0) for s in all_sources},
        "phase1_mixture": phase1,
        "phase2_mixture": phase2_clean,
        "phase1_cli": format_mixture_cli(phase1, decimals=6),
        "phase2_cli": format_mixture_cli(phase2_clean, decimals=6),
    }


# -----------------------------------------------------------------------------
# CLI


def _write_json(path: str, payload: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _cmd_generate_design(args: argparse.Namespace) -> None:
    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    custom_bounds = parse_json_or_path(args.bounds)
    anchor = parse_mixture_spec(args.anchor) if args.anchor else None
    interior_pins = parse_json_or_path(args.interior_pins)
    design = generate_d_optimal_design(
        sources=sources,
        num_points=args.num_points,
        custom_bounds=custom_bounds,
        anchor=anchor,
        interior_pins=interior_pins,
        anchor_seeds=args.anchor_seeds,
        candidate_step=args.candidate_step,
        seed=args.seed,
    )
    print(
        f"Generated {design['num_points']}-point D-optimal slate "
        f"(logdet={design['d_opt_logdet']:.3f}, cond={design['info_matrix_cond']:.1f}):"
    )
    for pt in design["points"]:
        pin_tag = " [PINNED]" if pt["pinned"] else ""
        print(f"  {pt['id']} (n={pt['seeds']}): {pt['mixture_cli']}{pin_tag}")
    if args.output:
        _write_json(args.output, design)
        print(f"Wrote {args.output}")


def _cmd_fit(args: argparse.Namespace) -> None:
    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    records = load_run_records(args.input, sources=sources)
    custom_bounds = parse_json_or_path(args.bounds)
    supply_bpe = parse_json_or_path(args.supply_bpe)
    anchor = parse_mixture_spec(args.anchor) if args.anchor else None
    report = fit_regmix(
        records,
        sources=sources,
        custom_bounds=custom_bounds,
        supply_bpe=supply_bpe,
        pt_tokens=args.pt_tokens,
        headroom=args.headroom,
        anchor=anchor,
        prose_delta=args.prose_delta,
        grid_step=args.grid_step,
        num_bootstrap=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    surr = report["selected_surrogate"]
    opt = report["predicted_optimum"]
    boot = report["bootstrap"]
    print(
        f"Selected {surr['model']} (lam={surr['lam']:g}) | "
        f"LOO RMSE={surr['loo_rmse_wls']:.6f} | LOO R2={surr['loo_r2']:.4f} | "
        f"Spearman={surr['loo_spearman']:.4f} | gate={'PASS' if surr['surrogate_gate_passed'] else 'FAIL'}"
    )
    print(
        f"Predicted optimum: {opt['mixture_cli']} | "
        f"pred_loss={opt['predicted_dev_loss']:.6f} (anchor={opt['anchor_predicted_dev_loss']:.6f}, "
        f"gain={opt['predicted_improvement']:+.6f})"
    )
    print(
        f"Bootstrap (B={boot['num_bootstrap']}, sigma={boot['sigma_used']:.6f}): "
        f"P(opt < anchor) = {100 * boot['prob_beats_anchor']:.1f}%"
    )
    if args.output_mixture:
        _write_json(
            args.output_mixture,
            {
                "comment": (
                    f"RegMix predicted optimum ({surr['model']}, lam={surr['lam']:g}, "
                    f"LOO R2={surr['loo_r2']:.4f}, P_boot={boot['prob_beats_anchor']:.3f})"
                ),
                "sources": opt["weights"],
            },
        )
        print(f"Wrote mixture to {args.output_mixture}")
    if args.output_report:
        _write_json(args.output_report, report)
        print(f"Wrote report to {args.output_report}")


def _cmd_confirm(args: argparse.Namespace) -> None:
    raw = parse_json_or_path(args.input)
    if isinstance(raw, dict):
        paired = raw.get("pairs") or raw.get("seeds") or raw.get("records")
        if paired is None:
            raise ValueError("Confirmation input JSON object must contain 'pairs', 'seeds', or 'records'")
    else:
        paired = raw
    result = evaluate_confirmation(
        paired,
        min_seeds=args.min_seeds,
        min_delta=args.min_delta,
        se_mult=args.se_mult,
        max_prose_regression=args.max_prose_regression,
        max_dev_suite_regression=args.max_dev_suite_regression,
    )
    print(
        f"Confirmation gate: {'PASS' if result['passed'] else 'FAIL'} | "
        f"wins={result['wins']}/{result['n_seeds']} | "
        f"mean_delta={result['mean_delta']:+.6f} (req>={result['required_delta']})"
    )
    if args.output:
        _write_json(args.output, result)
        print(f"Wrote {args.output}")


def _cmd_anneal_mixtures(args: argparse.Namespace) -> None:
    target = parse_mixture_spec(args.target_mixture)
    phase2 = parse_mixture_spec(args.phase2_mixture)
    result = compute_iso_share_annealing(target, phase2, args.phase2_frac)
    print(
        f"Iso-share annealing (alpha={result['phase2_frac']:.4f}, "
        f"--final-mixture-start {result['final_mixture_start']:.6f}, "
        f"max_err={result['max_reconstruction_error']:.2e}):"
    )
    print(f"  Phase 1: {result['phase1_cli']}")
    print(f"  Phase 2: {result['phase2_cli']}")
    if args.output_phase1:
        _write_json(
            args.output_phase1,
            {
                "comment": f"Iso-share annealing Phase-1 mixture (alpha={result['phase2_frac']:.4f})",
                "sources": result["phase1_mixture"],
            },
        )
        print(f"Wrote {args.output_phase1}")
    if args.output_phase2:
        _write_json(
            args.output_phase2,
            {
                "comment": f"Iso-share annealing Phase-2 mixture (alpha={result['phase2_frac']:.4f})",
                "sources": result["phase2_mixture"],
            },
        )
        print(f"Wrote {args.output_phase2}")
    if args.output_report:
        _write_json(args.output_report, result)
        print(f"Wrote {args.output_report}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Constrained 4-source RegMix & iso-share annealing toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-design", help="Generate Fedorov D-optimal 16-point slate")
    p_gen.add_argument("--sources", type=str, default=",".join(DEFAULT_SOURCES))
    p_gen.add_argument("--num-points", type=int, default=16)
    p_gen.add_argument("--anchor", type=str, default=None)
    p_gen.add_argument("--anchor-seeds", type=int, default=3)
    p_gen.add_argument("--bounds", type=str, default=None, help="JSON path or inline JSON of {source: [lo, hi]}")
    p_gen.add_argument("--interior-pins", type=str, default=None, help="JSON list of pinned mixtures")
    p_gen.add_argument("--candidate-step", type=float, default=0.02)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--output", type=str, default=None)
    p_gen.set_defaults(func=_cmd_generate_design)

    p_fit = sub.add_parser("fit", help="Fit dual WLS-Ridge surrogate and predict constrained optimum")
    p_fit.add_argument("--input", nargs="+", required=True, help="JSON/JSONL run tables or dirs of *dev_loss.json")
    p_fit.add_argument("--sources", type=str, default=",".join(DEFAULT_SOURCES))
    p_fit.add_argument("--anchor", type=str, default=None)
    p_fit.add_argument("--bounds", type=str, default=None, help="JSON path or inline JSON of {source: [lo, hi]}")
    p_fit.add_argument("--supply-bpe", type=str, default=None, help="JSON path or inline JSON of {source: clean_bpe}")
    p_fit.add_argument("--pt-tokens", type=int, default=DEFAULT_PT_TOKENS)
    p_fit.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM_FACTOR)
    p_fit.add_argument("--prose-delta", type=float, default=DEFAULT_PROSE_DELTA)
    p_fit.add_argument("--grid-step", type=float, default=0.01)
    p_fit.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    p_fit.add_argument("--bootstrap-seed", type=int, default=42)
    p_fit.add_argument("--output-mixture", type=str, default=None)
    p_fit.add_argument("--output-report", type=str, default=None)
    p_fit.set_defaults(func=_cmd_fit)

    p_conf = sub.add_parser("confirm", help="Evaluate paired multi-seed confirmation gate")
    p_conf.add_argument("--input", type=str, required=True, help="JSON file of paired seed results")
    p_conf.add_argument("--min-seeds", type=int, default=DEFAULT_CONFIRM_MIN_SEEDS)
    p_conf.add_argument("--min-delta", type=float, default=DEFAULT_CONFIRM_MIN_DELTA)
    p_conf.add_argument("--se-mult", type=float, default=DEFAULT_CONFIRM_SE_MULT)
    p_conf.add_argument("--max-prose-regression", type=float, default=DEFAULT_PROSE_DELTA)
    p_conf.add_argument("--max-dev-suite-regression", type=float, default=0.0)
    p_conf.add_argument("--output", type=str, default=None)
    p_conf.set_defaults(func=_cmd_confirm)

    p_ann = sub.add_parser("anneal-mixtures", help="Compute exact iso-share Phase-1 / Phase-2 mixtures")
    p_ann.add_argument("--target-mixture", type=str, required=True)
    p_ann.add_argument("--phase2-mixture", type=str, required=True)
    p_ann.add_argument("--phase2-frac", type=float, required=True, help="Fraction alpha in (0, 1) spent in Phase 2")
    p_ann.add_argument("--output-phase1", type=str, default=None)
    p_ann.add_argument("--output-phase2", type=str, default=None)
    p_ann.add_argument("--output-report", type=str, default=None)
    p_ann.set_defaults(func=_cmd_anneal_mixtures)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
