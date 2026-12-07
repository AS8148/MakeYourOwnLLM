import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fit_mixture_regression import (
    ANCHOR_WEIGHTS_MAP,
    DEFAULT_PT_TOKENS,
    DEFAULT_SOURCES,
    aggregate_runs_by_mixture,
    compute_iso_share_annealing,
    design_matrix_model_a,
    design_matrix_model_b,
    evaluate_confirmation,
    fit_regmix,
    fit_wls_ridge,
    generate_d_optimal_design,
    load_run_records,
    resolve_bounds,
    select_best_surrogate,
    weights_vec,
)
from scripts.fit_mixture_regression import (
    main as regmix_main,
)


def _bruteforce_loo(X: np.ndarray, y: np.ndarray, n_weights: np.ndarray, penalty_diag: np.ndarray, lam: float) -> np.ndarray:
    """Reference brute-force leave-one-out predictions by refitting without each row i."""
    M = X.shape[0]
    preds = np.empty(M, dtype=float)
    P = lam * np.diag(penalty_diag)
    for i in range(M):
        mask = np.ones(M, dtype=bool)
        mask[i] = False
        Xi = X[mask]
        yi = y[mask]
        wi = n_weights[mask]
        A = Xi.T @ (wi[:, None] * Xi) + P
        beta_i = np.linalg.solve(A, Xi.T @ (wi * yi))
        preds[i] = float(X[i] @ beta_i)
    return preds


class MixtureRegressionTests(unittest.TestCase):
    def test_generate_d_optimal_design_pins_anchor_and_interior_pins(self):
        interior_pin = {
            "fineweb_pt15": 0.25,
            "final_finemath_complement": 0.25,
            "final_finemath_checked": 0.15,
            "final_codeparrot_clean": 0.35,
        }
        design = generate_d_optimal_design(
            num_points=16,
            anchor_seeds=3,
            interior_pins=[interior_pin],
            seed=42,
        )
        self.assertEqual(design["num_points"], 16)
        self.assertEqual(len(design["points"]), 16)
        self.assertTrue(math.isfinite(design["d_opt_logdet"]))
        self.assertLess(design["info_matrix_cond"], 1e4)

        # M00 is anchor with 3 seeds; M01 is the interior pin
        m0 = design["points"][0]
        self.assertEqual(m0["id"], "M00")
        self.assertTrue(m0["pinned"])
        self.assertEqual(m0["seeds"], 3)
        for s, val in ANCHOR_WEIGHTS_MAP.items():
            self.assertAlmostEqual(m0["weights"][s], val, places=4)

        m1 = design["points"][1]
        self.assertTrue(m1["pinned"])
        for s, val in interior_pin.items():
            self.assertAlmostEqual(m1["weights"][s], val, places=4)

        # Every point sums to 1 and obeys bounds including hard fineweb_pt15 >= 0.20
        for pt in design["points"]:
            self.assertAlmostEqual(sum(pt["weights"].values()), 1.0, places=4)
            self.assertGreaterEqual(pt["weights"]["fineweb_pt15"], 0.20 - 1e-6)
            for s, (lo, hi) in design["bounds"].items():
                self.assertGreaterEqual(pt["weights"][s], lo - 1e-4)
                self.assertLessEqual(pt["weights"][s], hi + 1e-4)

    def test_wls_ridge_exact_closed_form_loo_matches_bruteforce(self):
        design = generate_d_optimal_design(num_points=16, anchor_seeds=3, seed=7)
        W = np.vstack([weights_vec(pt["weights"], DEFAULT_SOURCES) for pt in design["points"]])
        n_weights = np.array([pt["seeds"] for pt in design["points"]], dtype=float)
        rng = np.random.default_rng(123)
        y = 0.85 + 0.4 * (W[:, 1] - 0.26) ** 2 + 0.6 * (W[:, 2] - 0.14) ** 2 + rng.normal(0.0, 0.005, size=len(W))

        for name, builder, pen in [
            ("10p", design_matrix_model_a, np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=float)),
            ("8p", design_matrix_model_b, np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)),
        ]:
            X, _, _ = builder(W, weights=n_weights)
            for lam in (0.0, 1e-2, 0.1, 1.0):
                with self.subTest(model=name, lam=lam):
                    res = fit_wls_ridge(X, y, n_weights, pen, lam)
                    self.assertTrue(res["valid"])
                    bf = _bruteforce_loo(X, y, n_weights, pen, lam)
                    np.testing.assert_allclose(res["y_loo"], bf, atol=1e-10, rtol=1e-10)

    def test_model_selection_between_10p_and_8p_and_surrogate_gate(self):
        design = generate_d_optimal_design(num_points=16, anchor_seeds=3, seed=11)
        W = np.vstack([weights_vec(pt["weights"], DEFAULT_SOURCES) for pt in design["points"]])
        n_weights = np.array([pt["seeds"] for pt in design["points"]], dtype=float)

        # Pure 3-macro + checked-ratio surface -> Model B (8p) should win cleanly and pass gate
        w_math = W[:, 1] + W[:, 2]
        w_cp = W[:, 3]
        ratio = W[:, 2] / w_math
        y_macro = 0.90 + 2.0 * (w_math - 0.40) ** 2 + 1.5 * (w_cp - 0.34) ** 2 + 0.4 * (ratio - 0.35) ** 2
        fit_b = select_best_surrogate(W, y_macro, n_weights)
        self.assertEqual(fit_b["model"], "model_b_8p")
        self.assertTrue(fit_b["surrogate_gate_passed"])
        self.assertGreater(fit_b["loo_r2"], 0.99)
        self.assertGreater(fit_b["loo_spearman"], 0.99)

        # Strong cross-term (w_comp * w_cp) that Model B lacks -> Model A (10p) should win cleanly
        y_inter = 0.90 + 3.0 * (W[:, 1] - 0.25) * (W[:, 3] - 0.30) + 1.2 * (W[:, 2] - 0.12) ** 2
        fit_a = select_best_surrogate(W, y_inter, n_weights)
        self.assertEqual(fit_a["model"], "model_a_10p")
        self.assertTrue(fit_a["surrogate_gate_passed"])
        self.assertGreater(fit_a["loo_r2"], 0.99)

        # Pure noise -> surrogate gate must FAIL
        rng = np.random.default_rng(99)
        y_noise = 0.90 + rng.normal(0.0, 0.05, size=len(W))
        fit_noise = select_best_surrogate(W, y_noise, n_weights)
        self.assertFalse(fit_noise["surrogate_gate_passed"])

    def test_supply_bpe_ceilings_and_hard_fineweb_floor(self):
        # Hard floor fineweb_pt15 >= 0.20 enforced even if custom lower bound is 0.10
        _, _, bmap = resolve_bounds(custom_bounds={"fineweb_pt15": [0.10, 0.40]})
        self.assertEqual(bmap["fineweb_pt15"][0], 0.20)
        with self.assertRaisesRegex(ValueError, "hard floor"):
            resolve_bounds(custom_bounds={"fineweb_pt15": [0.10, 0.15]})

        # Supply ceiling w_max_prod[i] = S_i / (1.25 * T_PT)
        supply = {
            "fineweb_pt15": 11_116_500_000,
            "final_finemath_complement": 9_108_900_000,
            "final_finemath_checked": 650_000_000,  # 650M / (1.25 * 3.746562048B) ~= 0.1388
            "final_codeparrot_clean": 1_778_100_000,  # ~= 0.3797
        }
        _, _, pmap = resolve_bounds(supply_bpe=supply, pt_tokens=DEFAULT_PT_TOKENS, headroom=1.25)
        expected_chk_ceil = 650_000_000 / (1.25 * DEFAULT_PT_TOKENS)
        self.assertAlmostEqual(pmap["final_finemath_checked"][1], expected_chk_ceil, places=6)
        self.assertLess(pmap["final_finemath_checked"][1], 0.22)
        expected_cp_ceil = 1_778_100_000 / (1.25 * DEFAULT_PT_TOKENS)
        self.assertAlmostEqual(pmap["final_codeparrot_clean"][1], expected_cp_ceil, places=6)

    def test_prose_guardrail_and_heteroskedastic_bootstrap(self):
        design = generate_d_optimal_design(num_points=16, anchor_seeds=3, seed=5)
        records = []
        rng = np.random.default_rng(2026)
        for pt in design["points"]:
            w = weights_vec(pt["weights"], DEFAULT_SOURCES)
            # dev_loss strongly prefers low fineweb (0.20) and higher codeparrot (0.40)
            true_loss = 0.80 + 0.5 * (w[0] - 0.20) + 0.6 * (w[2] - 0.14) ** 2 + 0.5 * (w[3] - 0.40) ** 2
            # fineweb_val_bpb degrades steeply as fineweb drops below 0.30
            true_prose = 1.10 + 0.60 * max(0.0, 0.30 - w[0]) + 0.10 * (w[0] - 0.30) ** 2
            for s in range(pt["seeds"]):
                records.append(
                    {
                        "mixture": pt["weights"],
                        "seed": 42 + s,
                        "dev_loss": float(true_loss + rng.normal(0.0, 0.0008)),
                        "fineweb_val_bpb": float(true_prose + rng.normal(0.0, 0.0005)),
                    }
                )

        report = fit_regmix(
            records,
            prose_delta=0.03,
            grid_step=0.02,
            num_bootstrap=400,
            bootstrap_seed=42,
        )
        self.assertTrue(report["selected_surrogate"]["surrogate_gate_passed"])
        self.assertTrue(report["prose_guardrail"]["enabled"])
        self.assertLess(report["prose_guardrail"]["grid_feasible"], report["prose_guardrail"]["grid_total"])
        self.assertLessEqual(
            report["prose_guardrail"]["opt_pred_bpb"],
            report["prose_guardrail"]["prose_ceiling_bpb"] + 1e-9,
        )
        # Because prose degrades by 0.06 when fineweb=0.20 (exceeding delta=0.03), opt fineweb must stay >= ~0.24
        self.assertGreaterEqual(report["predicted_optimum"]["weights"]["fineweb_pt15"], 0.24)
        self.assertGreater(report["bootstrap"]["prob_beats_anchor"], 0.90)
        self.assertEqual(
            report["bootstrap"]["sigma_used"],
            max(report["bootstrap"]["sigma_resid_wls"], report["bootstrap"]["sigma_seed"]),
        )
        # Deterministic bootstrap reproducibility
        report2 = fit_regmix(records, prose_delta=0.03, grid_step=0.02, num_bootstrap=400, bootstrap_seed=42)
        self.assertEqual(report["bootstrap"], report2["bootstrap"])

    def test_confirmation_gate_all_branches(self):
        # 1. Clean PASS: 3/3 wins, mean_delta=0.012 >= max(0.005, 2*SE), prose +0.01 <= 0.03, suite +0.01 >= 0
        passing = [
            {"seed": 42, "anchor_dev_loss": 0.850, "candidate_dev_loss": 0.838, "anchor_fineweb_val_bpb": 1.10, "candidate_fineweb_val_bpb": 1.11, "anchor_dev_suite_score": 0.50, "candidate_dev_suite_score": 0.52},
            {"seed": 137, "anchor_dev_loss": 0.852, "candidate_dev_loss": 0.840, "anchor_fineweb_val_bpb": 1.10, "candidate_fineweb_val_bpb": 1.11, "anchor_dev_suite_score": 0.51, "candidate_dev_suite_score": 0.51},
            {"seed": 271, "anchor_dev_loss": 0.848, "candidate_dev_loss": 0.835, "anchor_fineweb_val_bpb": 1.10, "candidate_fineweb_val_bpb": 1.11, "anchor_dev_suite_score": 0.49, "candidate_dev_suite_score": 0.51},
        ]
        res_pass = evaluate_confirmation(passing)
        self.assertTrue(res_pass["passed"])
        self.assertEqual(res_pass["wins"], 3)

        # 2. Fail wins gate (2/3)
        two_of_three = [dict(r) for r in passing]
        two_of_three[2]["candidate_dev_loss"] = 0.850
        res_wins = evaluate_confirmation(two_of_three)
        self.assertFalse(res_wins["passed"])
        self.assertFalse(res_wins["gates"]["wins_gate"])

        # 3. Fail delta gate (too small: 0.002 < 0.005)
        tiny = [
            {"seed": s, "anchor_dev_loss": 0.850, "candidate_dev_loss": 0.848}
            for s in (42, 137, 271)
        ]
        res_tiny = evaluate_confirmation(tiny)
        self.assertFalse(res_tiny["passed"])
        self.assertFalse(res_tiny["gates"]["delta_gate"])

        # 4. Fail high variance (mean=0.010 >= 0.005, but SE too large so mean < 2*SE)
        noisy = [
            {"seed": 42, "anchor_dev_loss": 0.850, "candidate_dev_loss": 0.849},
            {"seed": 137, "anchor_dev_loss": 0.850, "candidate_dev_loss": 0.848},
            {"seed": 271, "anchor_dev_loss": 0.850, "candidate_dev_loss": 0.823},
        ]
        res_noisy = evaluate_confirmation(noisy)
        self.assertFalse(res_noisy["passed"])
        self.assertFalse(res_noisy["gates"]["delta_gate"])

        # 5. Fail prose guardrail (+0.05 > 0.03)
        bad_prose = [dict(r, candidate_fineweb_val_bpb=1.15) for r in passing]
        res_prose = evaluate_confirmation(bad_prose)
        self.assertFalse(res_prose["passed"])
        self.assertFalse(res_prose["gates"]["prose_guardrail"])

        # 6. Fail dev-suite guardrail (-0.02 < 0.0)
        bad_suite = [dict(r, candidate_dev_suite_score=0.45) for r in passing]
        res_suite = evaluate_confirmation(bad_suite)
        self.assertFalse(res_suite["passed"])
        self.assertFalse(res_suite["gates"]["dev_suite_guardrail"])

    def test_iso_share_annealing_exact_reconstruction_and_infeasibility(self):
        target = dict(ANCHOR_WEIGHTS_MAP)
        phase2 = {
            "fineweb_pt15": 0.10,
            "final_finemath_complement": 0.20,
            "final_finemath_checked": 0.30,
            "final_codeparrot_clean": 0.40,
        }
        res = compute_iso_share_annealing(target, phase2, phase2_frac=0.15)
        self.assertAlmostEqual(res["final_mixture_start"], 0.85, places=12)
        self.assertLess(res["max_reconstruction_error"], 1e-12)
        self.assertAlmostEqual(sum(res["phase1_mixture"].values()), 1.0, places=12)
        # Reconstruct overall target from phase1 and phase2
        for s, w_bar in target.items():
            recon = 0.85 * res["phase1_mixture"][s] + 0.15 * res["phase2_mixture"][s]
            self.assertAlmostEqual(recon, w_bar, places=12)

        # Infeasible alpha: checked is 0.12 in target, 0.30 in phase2 -> max alpha = 0.12 / 0.30 = 0.40
        with self.assertRaisesRegex(ValueError, "Infeasible iso-share annealing"):
            compute_iso_share_annealing(target, phase2, phase2_frac=0.50)

    def test_cli_subcommands_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slate_path = root / "slate.json"
            regmix_main(["generate-design", "--num-points", "12", "--output", str(slate_path)])
            slate = json.loads(slate_path.read_text())
            self.assertEqual(len(slate["points"]), 12)

            # Create synthetic runs table and run fit CLI
            runs_path = root / "runs.json"
            runs = []
            for pt in slate["points"]:
                w = weights_vec(pt["weights"], DEFAULT_SOURCES)
                loss = 0.85 + 0.8 * (w[1] - 0.26) ** 2 + 0.8 * (w[2] - 0.15) ** 2 + 0.6 * (w[3] - 0.35) ** 2
                for s in range(pt["seeds"]):
                    runs.append({"mixture": pt["weights"], "seed": s, "dev_loss": float(loss + 1e-4 * s)})
            runs_path.write_text(json.dumps(runs))

            mix_out = root / "best.json"
            rep_out = root / "report.json"
            regmix_main([
                "fit",
                "--input", str(runs_path),
                "--grid-step", "0.02",
                "--bootstrap-samples", "200",
                "--output-mixture", str(mix_out),
                "--output-report", str(rep_out),
            ])
            best_mix = json.loads(mix_out.read_text())
            self.assertAlmostEqual(sum(best_mix["sources"].values()), 1.0, places=4)

            # Confirm CLI
            pairs_path = root / "pairs.json"
            pairs_path.write_text(json.dumps([
                {"seed": s, "anchor_dev_loss": 0.90, "candidate_dev_loss": 0.88}
                for s in (42, 137, 271)
            ]))
            conf_out = root / "confirm.json"
            regmix_main(["confirm", "--input", str(pairs_path), "--output", str(conf_out)])
            self.assertTrue(json.loads(conf_out.read_text())["passed"])

            # Anneal CLI
            p1_out = root / "p1.json"
            p2_out = root / "p2.json"
            regmix_main([
                "anneal-mixtures",
                "--target-mixture", "fineweb_pt15:0.30,final_finemath_complement:0.26,final_finemath_checked:0.12,final_codeparrot_clean:0.32",
                "--phase2-mixture", "fineweb_pt15:0.10,final_finemath_complement:0.20,final_finemath_checked:0.30,final_codeparrot_clean:0.40",
                "--phase2-frac", "0.15",
                "--output-phase1", str(p1_out),
                "--output-phase2", str(p2_out),
            ])
            p1 = json.loads(p1_out.read_text())["sources"]
            p2 = json.loads(p2_out.read_text())["sources"]
            self.assertAlmostEqual(0.85 * p1["fineweb_pt15"] + 0.15 * p2["fineweb_pt15"], 0.30, places=6)

    def test_regmix_edge_cases_prose_sub10_n_prose_weights_and_validation(self):
        # 1. Anchor outside custom bounds raises clear ValueError (not RuntimeError)
        with self.assertRaisesRegex(ValueError, "outside bounds"):
            generate_d_optimal_design(custom_bounds={"fineweb_pt15": [0.35, 0.45]})
        with self.assertRaisesRegex(ValueError, "anchor_seeds"):
            generate_d_optimal_design(anchor_seeds=0)

        # 2. Non-finite dev_loss or fineweb_val_bpb is rejected cleanly
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            aggregate_runs_by_mixture([{"mixture": ANCHOR_WEIGHTS_MAP, "dev_loss": float("nan")}])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            evaluate_confirmation([{"seed": 42, "anchor_dev_loss": 0.9, "candidate_dev_loss": float("inf")}])

        # 3. Weighted multi-record aggregation respects explicit n and separate n_prose
        agg = aggregate_runs_by_mixture([
            {"mixture": ANCHOR_WEIGHTS_MAP, "dev_loss": 0.80, "n": 2, "fineweb_val_bpb": 1.10},
            {"mixture": ANCHOR_WEIGHTS_MAP, "dev_loss": 0.95, "n": 1},
        ])
        self.assertEqual(float(agg["n"][0]), 3.0)
        self.assertAlmostEqual(float(agg["y"][0]), (2 * 0.80 + 0.95) / 3.0, places=12)
        self.assertEqual(float(agg["n_prose"][0]), 2.0)
        self.assertAlmostEqual(float(agg["prose"][0]), 1.10, places=12)

        # 4. Companion prose guardrail works even when only 8 mixtures have fineweb_val_bpb (< 10)
        design = generate_d_optimal_design(num_points=12, anchor_seeds=3, seed=19)
        records = []
        for idx, pt in enumerate(design["points"]):
            w = weights_vec(pt["weights"], DEFAULT_SOURCES)
            loss = 0.80 + 0.4 * (w[0] - 0.20) + 0.5 * (w[2] - 0.14) ** 2
            prose = 1.10 + 0.70 * max(0.0, 0.30 - w[0])
            for s in range(pt["seeds"]):
                rec = {"mixture": pt["weights"], "seed": s, "dev_loss": float(loss + 1e-4 * s)}
                # Provide fineweb_val_bpb on only 8 mixtures (and only 1 of 3 anchor seeds)
                if idx < 8 and s == 0:
                    rec["fineweb_val_bpb"] = float(prose)
                records.append(rec)
        rep = fit_regmix(records, prose_delta=0.03, grid_step=0.02, num_bootstrap=100)
        self.assertTrue(rep["prose_guardrail"]["enabled"])
        self.assertEqual(rep["prose_guardrail"]["num_mixtures"], 8)

        # 5. Directory scan falls back to sibling *run_record.json when dev_loss.json omits mixture
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "m00"
            run_dir.mkdir()
            (run_dir / "m00_dev_loss.json").write_text(json.dumps({"dev_loss": 0.85}), encoding="utf-8")
            (run_dir / "m00_run_record.json").write_text(
                json.dumps({"compute_ledger": {"stages": [{"stage": "base_train", "mixture": ANCHOR_WEIGHTS_MAP}]}}),
                encoding="utf-8",
            )
            loaded = load_run_records([tmp])
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["mixture"], ANCHOR_WEIGHTS_MAP)


if __name__ == "__main__":
    unittest.main()
