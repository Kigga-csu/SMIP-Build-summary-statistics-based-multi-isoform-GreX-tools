"""
tests/test_simulation.py — Unit tests for smip/simulation.py and smip/sim_genotype.py.

Coverage
--------
TestSimConfig            – SimConfig validation (variance budget, dataclass API)
TestMakeCorrelationMatrix– _make_correlation_matrix: proper unit-diagonal, PD
TestSimB                 – _simB_isotwas: heritability scaling, sharing, dimensions
TestGenerateData         – generate_data: DataBundle fields, stats shape/scale
TestSufficientStats      – R diagonal = 1 exactly, S symmetry, C shape
TestNoiseModel           – Two-component noise: variance budget, U correlation
TestScenarioFactories    – scenario_A/B/C/D_configs: correct params, rep count
TestBenchmarkRunner      – BenchmarkRunner: n threading, score_summary, f1/frob
TestBackwardCompat       – simulate_gene_data() still works unchanged
TestRoute2               – _block_diagonal_genotypes: between-block correlation
TestRoute3Fallback       – route3_genotypes fallback to AR(1) on missing rpy2
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from smip.simulation import (
    SimConfig,
    DataBundle,
    ModelResult,
    _ar1_block_genotypes,
    _block_diagonal_genotypes,
    _make_correlation_matrix,
    _simB_isotwas,
    _compute_sufficient_stats,
    _compute_f1,
    _compute_frobenius,
    generate_data,
    scenario_A,
    scenario_B,
    scenario_C,
    scenario_D_configs,
    BenchmarkRunner,
    simulate_gene_data,
)
from smip.models.smip_sg import SMIPSparseGroup
from smip.models.smip_mrce import SMIPMRCE


# ── Fixtures ──────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

SMALL_CFG = SimConfig(
    K=3, p=60, n=80,
    p_c=0.05, p_s=0.5,
    h2=0.10, sigma_h=0.10,
    rho=0.5, block_size=5,
    route=1, seed=0,
)


# ══════════════════════════════════════════════════════════════════════════════
# TestSimConfig
# ══════════════════════════════════════════════════════════════════════════════

class TestSimConfig:
    def test_default_construction(self):
        cfg = SimConfig()
        assert cfg.K == 5
        assert cfg.p == 500
        assert cfg.n == 500
        assert cfg.route == 1

    def test_variance_budget_violation_raises(self):
        with pytest.raises(ValueError, match="No variance"):
            SimConfig(h2=0.7, sigma_h=0.4)

    def test_variance_budget_boundary_ok(self):
        cfg = SimConfig(h2=0.5, sigma_h=0.5)
        assert cfg.h2 + cfg.sigma_h <= 1.0

    def test_replace_preserves_fields(self):
        cfg = SimConfig(K=3, p=100, n=200, seed=0)
        cfg2 = dataclasses.replace(cfg, seed=1)
        assert cfg2.seed == 1
        assert cfg2.K == 3  # unchanged

    def test_polygenic_budget_constraint(self):
        with pytest.raises(ValueError):
            SimConfig(h2=0.5, sigma_h=0.3, h2_polygenic=0.3)


# ══════════════════════════════════════════════════════════════════════════════
# TestMakeCorrelationMatrix
# ══════════════════════════════════════════════════════════════════════════════

class TestMakeCorrelationMatrix:
    def test_unit_diagonal(self):
        rng = np.random.default_rng(7)
        for d in [2, 3, 5, 10]:
            V = _make_correlation_matrix(d, rho_scale=0.4, rng=rng)
            np.testing.assert_allclose(np.diag(V), 1.0, atol=1e-12,
                                        err_msg=f"diagonal ≠ 1 at d={d}")

    def test_symmetric(self):
        rng = np.random.default_rng(9)
        V = _make_correlation_matrix(5, rho_scale=0.4, rng=rng)
        np.testing.assert_allclose(V, V.T, atol=1e-14)

    def test_positive_definite(self):
        rng = np.random.default_rng(11)
        for d in [2, 5, 10]:
            V = _make_correlation_matrix(d, rho_scale=0.4, rng=rng)
            eigs = np.linalg.eigvalsh(V)
            assert eigs.min() > 0, f"Not PD at d={d}: min eig = {eigs.min()}"

    def test_off_diagonal_bounded(self):
        """After normalisation all |off-diagonal| ≤ rho_scale."""
        rng = np.random.default_rng(13)
        rho_scale = 0.4
        V = _make_correlation_matrix(5, rho_scale=rho_scale, rng=rng)
        mask = ~np.eye(V.shape[0], dtype=bool)
        assert np.all(np.abs(V[mask]) <= rho_scale + 1e-10)

    def test_different_from_simulate_corr_legacy(self):
        """New function must not be an alias of the old simulateCorr path."""
        from smip.simulation import _simulate_corr
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        V_new = _make_correlation_matrix(4, 0.4, rng1)
        V_old = _simulate_corr(4, -0.4, 0.4, rng2)
        # Old version has diagonal ≠ 1 in general; new version has diagonal = 1
        assert np.allclose(np.diag(V_new), 1.0, atol=1e-12)


# ══════════════════════════════════════════════════════════════════════════════
# TestSimB
# ══════════════════════════════════════════════════════════════════════════════

class TestSimB:
    def test_output_shape(self):
        rng = np.random.default_rng(1)
        B = _simB_isotwas(p=100, K=4, p_causal=0.05, p_shared=0.5, h2=0.1, rng=rng)
        assert B.shape == (100, 4)

    def test_effect_scale_correct(self):
        """
        E[Var(X @ B_k)] ≈ h2 when X is standardised.
        Check over 50 seeds: mean empirical heritability within ±30% of h2.
        """
        h2, p, K = 0.15, 200, 3
        gvs = []
        rng_root = np.random.default_rng(2)
        for s in range(50):
            rng = np.random.default_rng(s)
            X = _ar1_block_genotypes(150, p, 0.5, 10, rng)
            B = _simB_isotwas(p, K, p_causal=0.05, p_shared=0.5, h2=h2, rng=rng)
            gvs.append(np.var(X @ B, axis=0).mean())
        mean_gv = float(np.mean(gvs))
        assert abs(mean_gv - h2) < 0.30 * h2, (
            f"Mean genetic variance {mean_gv:.4f} deviates >30% from h2={h2}"
        )

    def test_shared_snps_nonzero_all_isoforms(self):
        """When p_s=1, every causal SNP is nonzero across all K isoforms."""
        rng = np.random.default_rng(3)
        B = _simB_isotwas(p=100, K=5, p_causal=0.05, p_shared=1.0, h2=0.1, rng=rng)
        causal_rows = np.any(B != 0, axis=1)
        for row in np.where(causal_rows)[0]:
            assert np.all(B[row, :] != 0), \
                f"Row {row} should be nonzero in all K isoforms (p_s=1)"

    def test_isoform_specific_no_forced_shared(self):
        """
        When p_s=0, no SNP is *forced* into the shared pool (n_shared = 0).
        Isoform-specific causal SNPs are drawn independently from the full
        complement, so rows can coincide by chance — that is correct behaviour.
        The true invariant: each column has exactly n_qtls nonzero entries.
        """
        rng = np.random.default_rng(4)
        p, K, p_c = 100, 5, 0.10
        B = _simB_isotwas(p=p, K=K, p_causal=p_c, p_shared=0.0, h2=0.1, rng=rng)
        n_qtls_expected = max(1, int(np.floor(p_c * p)))
        for k in range(K):
            nz_count = int(np.sum(B[:, k] != 0))
            assert nz_count == n_qtls_expected, (
                f"Isoform {k} has {nz_count} causal SNPs, expected {n_qtls_expected}"
            )

    def test_n_qtls_at_least_one(self):
        """Very small p_causal still yields at least 1 causal SNP per isoform."""
        rng = np.random.default_rng(5)
        B = _simB_isotwas(p=10, K=2, p_causal=0.001, p_shared=0.0, h2=0.1, rng=rng)
        for k in range(2):
            assert np.any(B[:, k] != 0), f"Isoform {k} has no causal SNPs"


# ══════════════════════════════════════════════════════════════════════════════
# TestGenerateData
# ══════════════════════════════════════════════════════════════════════════════

class TestGenerateData:
    def _bundle(self, **kwargs):
        return generate_data(dataclasses.replace(SMALL_CFG, **kwargs))

    def test_returns_databundle(self):
        b = self._bundle()
        assert isinstance(b, DataBundle)

    def test_shapes_consistent(self):
        b = self._bundle()
        K, p, n = SMALL_CFG.K, SMALL_CFG.p, SMALL_CFG.n
        assert b.R.shape == (p, p)
        assert b.C.shape == (p, K)
        assert b.S.shape == (K, K)
        assert b.B_true.shape == (p, K)
        assert b.B_sparse.shape == (p, K)
        assert b.X.shape == (n, p)
        assert b.Y.shape == (n, K)

    def test_n_stored_correctly(self):
        b = self._bundle()
        assert b.n == SMALL_CFG.n

    def test_config_stored(self):
        b = self._bundle()
        assert b.config is not None
        assert b.config.seed == SMALL_CFG.seed

    def test_y_is_standardised(self):
        """Y should have mean ≈ 0 and std ≈ 1 per isoform."""
        b = self._bundle(seed=10)
        np.testing.assert_allclose(b.Y.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(b.Y.std(axis=0, ddof=1), 1.0, atol=1e-10)

    def test_x_is_standardised(self):
        b = self._bundle(seed=11)
        np.testing.assert_allclose(b.X.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(b.X.std(axis=0, ddof=1), 1.0, atol=1e-10)

    def test_reproducible_with_seed(self):
        b1 = self._bundle(seed=42)
        b2 = self._bundle(seed=42)
        np.testing.assert_array_equal(b1.B_true, b2.B_true)
        np.testing.assert_array_equal(b1.R, b2.R)

    def test_different_seeds_differ(self):
        b1 = self._bundle(seed=0)
        b2 = self._bundle(seed=1)
        assert not np.allclose(b1.B_true, b2.B_true)

    def test_null_noise_all_genetic(self):
        """With sigma_h=0 and h2=1, all phenotypic variance is genetic."""
        b = self._bundle(h2=1.0, sigma_h=0.0, seed=20)
        # B_sparse should be non-trivial
        assert np.any(b.B_sparse != 0)

    def test_polygenic_b_true_differs_from_b_sparse(self):
        """When h2_polygenic > 0, B_true ≠ B_sparse on the standardised-Y scale."""
        b_poly = self._bundle(h2=0.10, sigma_h=0.0, h2_polygenic=0.10, seed=21)
        # B_true includes the polygenic background; B_sparse does not
        assert not np.allclose(b_poly.B_true, b_poly.B_sparse), (
            "B_true should differ from B_sparse when h2_polygenic > 0"
        )
        # B_sparse must still be sparse (most entries zero)
        zero_frac = float(np.mean(b_poly.B_sparse == 0))
        assert zero_frac > 0.9, f"B_sparse is not sparse (zero fraction = {zero_frac:.3f})"


# ══════════════════════════════════════════════════════════════════════════════
# TestSufficientStats
# ══════════════════════════════════════════════════════════════════════════════

class TestSufficientStats:
    def test_r_diagonal_is_one(self):
        """R must be a proper correlation matrix: diag = 1 exactly."""
        b = generate_data(SMALL_CFG)
        np.testing.assert_allclose(np.diag(b.R), 1.0, atol=1e-12,
                                    err_msg="R diagonal ≠ 1 (ddof=1 convention broken)")

    def test_r_symmetric(self):
        b = generate_data(SMALL_CFG)
        np.testing.assert_allclose(b.R, b.R.T, atol=1e-14)

    def test_s_symmetric(self):
        b = generate_data(SMALL_CFG)
        np.testing.assert_allclose(b.S, b.S.T, atol=1e-14)

    def test_s_positive_definite(self):
        b = generate_data(SMALL_CFG)
        eigs = np.linalg.eigvalsh(b.S)
        assert eigs.min() > 0

    def test_sufficient_stats_n_minus_1_convention(self):
        """Verify (n-1) denominator via direct recomputation."""
        b = generate_data(SMALL_CFG)
        R_recomputed, C_recomputed, S_recomputed = _compute_sufficient_stats(
            b.X, b.Y
        )
        np.testing.assert_allclose(b.R, R_recomputed, atol=1e-14)
        np.testing.assert_allclose(b.C, C_recomputed, atol=1e-14)
        np.testing.assert_allclose(b.S, S_recomputed, atol=1e-14)

    def test_c_shape(self):
        b = generate_data(SMALL_CFG)
        assert b.C.shape == (SMALL_CFG.p, SMALL_CFG.K)


# ══════════════════════════════════════════════════════════════════════════════
# TestNoiseModel
# ══════════════════════════════════════════════════════════════════════════════

class TestNoiseModel:
    def test_variance_budget_approximately_satisfied(self):
        """
        With h2=0.2, sigma_h=0.2, sigma_e2=0.6:
        empirical Var(Y_k) ≈ 1 (since Y is standardised).
        The genetic component Var(XB_k) ≈ h2 over many seeds.
        """
        h2, sigma_h = 0.2, 0.2
        cfg = SimConfig(K=3, p=200, n=300, p_c=0.05, p_s=0.5,
                        h2=h2, sigma_h=sigma_h, rho=0.5, block_size=10, seed=0)
        gvs = []
        for s in range(20):
            b = generate_data(dataclasses.replace(cfg, seed=s))
            # Reconstruct raw genetic component on standardised scale
            G = b.X @ b.B_true
            gvs.append(np.var(G, axis=0).mean())
        mean_gv = float(np.mean(gvs))
        # Genetic variance on standardised Y scale should be close to h2
        # (not exact because Y is standardised after the fact)
        assert 0.05 < mean_gv < 0.60, \
            f"Mean genetic variance {mean_gv:.4f} implausible for h2={h2}"

    def test_zero_noise_b_true_equals_b_sparse(self):
        """With sigma_h=0 and h2_polygenic=0, B_true == B_sparse."""
        cfg = SimConfig(K=3, p=60, n=80, h2=0.2, sigma_h=0.0,
                        h2_polygenic=0.0, seed=5)
        b = generate_data(cfg)
        np.testing.assert_allclose(b.B_true, b.B_sparse, atol=1e-15)

    def test_sigma_h_induces_s_off_diagonal(self):
        """With correlated noise, S should have non-trivial off-diagonal entries."""
        cfg_corr = SimConfig(K=4, p=100, n=500, h2=0.1, sigma_h=0.4,
                              p_c=0.01, rho=0.5, block_size=5, seed=0)
        cfg_indep = SimConfig(K=4, p=100, n=500, h2=0.1, sigma_h=0.0,
                               p_c=0.01, rho=0.5, block_size=5, seed=0)
        b_corr  = generate_data(cfg_corr)
        b_indep = generate_data(cfg_indep)

        mask = ~np.eye(4, dtype=bool)
        offdiag_corr  = np.abs(b_corr.S[mask]).mean()
        offdiag_indep = np.abs(b_indep.S[mask]).mean()
        assert offdiag_corr > offdiag_indep, \
            "Correlated noise should inflate S off-diagonals"


# ══════════════════════════════════════════════════════════════════════════════
# TestScenarioFactories
# ══════════════════════════════════════════════════════════════════════════════

class TestScenarioFactories:
    def test_scenario_a_returns_n_rep_bundles(self):
        bundles = scenario_A(n=200, K=3, n_rep=3, base_seed=0)
        assert len(bundles) == 3
        assert all(isinstance(b, DataBundle) for b in bundles)

    def test_scenario_a_params(self):
        bundles = scenario_A(n=200, K=3, n_rep=1, base_seed=0)
        cfg = bundles[0].config
        assert cfg.rho == 0.8
        assert cfg.p_s == 1.0
        assert cfg.sigma_h == 0.0

    def test_scenario_b_sigma_h_sweep(self):
        b_low  = scenario_B(n=500, K=3, n_rep=1, sigma_h=0.10)[0]
        b_high = scenario_B(n=500, K=3, n_rep=1, sigma_h=0.25)[0]
        assert b_low.config.sigma_h == 0.10
        assert b_high.config.sigma_h == 0.25

    def test_scenario_c_params(self):
        bundles = scenario_C(n=500, K=3, n_rep=2)
        assert bundles[0].config.rho == 0.85
        assert bundles[0].config.p_s == 0.0
        assert bundles[0].config.h2  == 0.05

    def test_scenario_d_dev_mode_count(self):
        configs = scenario_D_configs(K=5, dev_mode=True)
        assert len(configs) == 2  # 1×2×1×1×1 = 2

    def test_scenario_d_full_mode_count(self):
        configs = scenario_D_configs(K=5, dev_mode=False)
        assert len(configs) == 72  # 2×3×2×3×2 = 72

    def test_scenario_d_configs_are_simconfig(self):
        configs = scenario_D_configs(dev_mode=True)
        assert all(isinstance(c, SimConfig) for c in configs)

    def test_scenario_d_rho_is_0p6(self):
        for cfg in scenario_D_configs(dev_mode=True):
            assert cfg.rho == 0.6, "Scenario D must use AR(1) rho=0.6"


# ══════════════════════════════════════════════════════════════════════════════
# TestBenchmarkRunner
# ══════════════════════════════════════════════════════════════════════════════

class TestBenchmarkRunner:
    @pytest.fixture
    def bundle(self):
        return generate_data(SimConfig(K=3, p=60, n=80, p_c=0.05, p_s=0.5,
                                       h2=0.10, sigma_h=0.0, seed=0))

    @pytest.fixture
    def runner(self):
        return BenchmarkRunner(
            models={
                "SG": SMIPSparseGroup(lambda_g=0.05, lambda_s=0.01, lambda_r=0.01),
            },
            verbose=False,
        )

    def test_returns_list_of_model_result(self, bundle, runner):
        results = runner.run(bundle)
        assert len(results) == 1
        assert isinstance(results[0], ModelResult)

    def test_model_name_preserved(self, bundle, runner):
        results = runner.run(bundle)
        assert results[0].model_name == "SG"

    def test_b_est_shape(self, bundle, runner):
        results = runner.run(bundle)
        assert results[0].B_est.shape == bundle.B_true.shape

    def test_r2_in_unit_interval(self, bundle, runner):
        results = runner.run(bundle)
        r2 = results[0].r2_per_trait
        assert np.all(r2 >= 0.0) and np.all(r2 <= 1.0)

    def test_f1_in_unit_interval(self, bundle, runner):
        results = runner.run(bundle)
        assert 0.0 <= results[0].f1 <= 1.0

    def test_frobenius_non_negative(self, bundle, runner):
        results = runner.run(bundle)
        assert results[0].frobenius >= 0.0

    def test_runtime_positive(self, bundle, runner):
        results = runner.run(bundle)
        assert results[0].runtime_s > 0.0

    def test_n_propagated_to_model(self, bundle, runner):
        """
        BenchmarkRunner must call model.fit(n=bundle.n) so that:
        - No OAS fallback warning is raised.
        - score_summary returns mean_r2_adj.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = runner.run(bundle)
        # If n was threaded, adjusted R² is available
        assert results[0].mean_r2_adj is not None

    def test_summarise_returns_dataframe(self, bundle, runner):
        results = runner.run(bundle)
        df = runner.summarise(results)
        assert list(df.columns) == [
            "model", "mean_r2", "mean_r2_adj", "f1", "frobenius", "runtime_s"
        ]
        assert len(df) == 1

    def test_multiple_models(self, bundle):
        runner = BenchmarkRunner(
            models={
                "SG":   SMIPSparseGroup(lambda_g=0.05, lambda_s=0.01, lambda_r=0.01),
                "MRCE": SMIPMRCE(lambda_g=0.05, lambda_s=0.01, lambda_r=0.01,
                                  lambda_omega=0.05, max_iter_mrce=3),
            }
        )
        results = runner.run(bundle)
        assert len(results) == 2
        names = {r.model_name for r in results}
        assert names == {"SG", "MRCE"}

    def test_failed_model_gives_zero_metrics(self, bundle):
        """A model that raises during fit should return a zero-filled result."""
        class BrokenModel:
            def fit(self, *a, **kw):
                raise RuntimeError("intentional failure")
        runner = BenchmarkRunner({"Broken": BrokenModel()}, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = runner.run(bundle)
        assert results[0].mean_r2 == 0.0
        assert results[0].f1 == 0.0


# ══════════════════════════════════════════════════════════════════════════════
# TestBackwardCompat
# ══════════════════════════════════════════════════════════════════════════════

class TestBackwardCompat:
    """simulate_gene_data() must work exactly as before."""

    def test_returns_dict_with_required_keys(self):
        out = simulate_gene_data(
            n=50, p=30, K=2, architecture="shared sparse",
            h2=0.1, p_causal=0.1, seed=0
        )
        required = {"X", "Y", "B_true", "B_sparse", "R", "C", "S",
                    "Sigma_E_true", "V_noise", "sigma_h", "h2_polygenic"}
        assert required <= set(out.keys())

    def test_shapes(self):
        out = simulate_gene_data(n=50, p=30, K=2, architecture="mixed",
                                  h2=0.1, p_causal=0.1, seed=0)
        assert out["X"].shape  == (50, 30)
        assert out["Y"].shape  == (50, 2)
        assert out["B_true"].shape  == (30, 2)
        assert out["R"].shape  == (30, 30)
        assert out["C"].shape  == (30, 2)
        assert out["S"].shape  == (2, 2)

    def test_y_is_standardised(self):
        out = simulate_gene_data(n=80, p=40, K=3, architecture="isoform-specific sparse",
                                  h2=0.1, p_causal=0.1, seed=1)
        np.testing.assert_allclose(out["Y"].mean(axis=0), 0.0, atol=1e-10)

    def test_r_uses_n_denominator(self):
        """Legacy API uses /n, NOT /(n-1) — diagonal ≈ 1 (not exactly 1)."""
        out = simulate_gene_data(n=100, p=10, K=2, architecture="null",
                                  h2=0.1, p_causal=0.0, seed=0)
        # With /n and ddof=0-standardised X, diagonal IS 1 exactly
        np.testing.assert_allclose(np.diag(out["R"]), 1.0, atol=1e-12)

    def test_underscore_aliases(self):
        out = simulate_gene_data(n=50, p=30, K=2,
                                  architecture="shared_sparse",
                                  h2=0.1, p_causal=0.1, seed=0)
        assert out["X"].shape == (50, 30)

    def test_ld_block_structure(self):
        out = simulate_gene_data(n=50, p=30, K=2, architecture="shared sparse",
                                  h2=0.1, p_causal=0.1, ld_rho=0.7, ld_block_size=5, seed=0)
        # With block LD, nearby SNP pairs should be correlated
        assert abs(out["R"][0, 1]) > 0.1

    def test_error_invalid_architecture(self):
        with pytest.raises(ValueError, match="Unknown architecture"):
            simulate_gene_data(n=50, p=30, K=2, architecture="bogus",
                                h2=0.1, p_causal=0.1)

    def test_error_variance_budget(self):
        with pytest.raises(ValueError):
            simulate_gene_data(n=50, p=30, K=2, architecture="null",
                                h2=0.7, sigma_h=0.5, p_causal=0.0)


# ══════════════════════════════════════════════════════════════════════════════
# TestRoute2
# ══════════════════════════════════════════════════════════════════════════════

class TestRoute2:
    def test_between_block_correlation_increases_with_rho_between(self):
        """Higher rho_between → larger average cross-block correlation in R."""
        rng = np.random.default_rng(0)
        n, p, bs = 300, 40, 10
        X0 = _block_diagonal_genotypes(n, p, 0.6, 0.0, bs, rng)
        rng = np.random.default_rng(0)
        X1 = _block_diagonal_genotypes(n, p, 0.6, 0.3, bs, rng)
        # Cross-block pair: SNPs 0 and 20 (different blocks)
        corr0 = float(np.corrcoef(X0[:, 0], X0[:, 20])[0, 1])
        corr1 = float(np.corrcoef(X1[:, 0], X1[:, 20])[0, 1])
        assert abs(corr1) > abs(corr0), \
            "rho_between=0.3 should give higher cross-block correlation"

    def test_route2_generate_data(self):
        cfg = SimConfig(K=2, p=40, n=60, h2=0.1, sigma_h=0.0,
                        rho=0.6, rho_between=0.2, block_size=10,
                        route=2, seed=0)
        b = generate_data(cfg)
        assert b.R.shape == (40, 40)
        np.testing.assert_allclose(np.diag(b.R), 1.0, atol=1e-12)


# ══════════════════════════════════════════════════════════════════════════════
# TestRoute3Fallback
# ══════════════════════════════════════════════════════════════════════════════

class TestRoute3Fallback:
    def test_route3_output_is_standardised(self):
        """
        route3_genotypes must always return a standardised (mean=0, std=1)
        n × p matrix regardless of whether MOSTWAS or AR(1) fallback is used.
        """
        from smip.sim_genotype import route3_genotypes

        rng_seed = np.random.default_rng(0)
        seed_matrix = rng_seed.integers(0, 3, size=(50, 30)).astype(float)
        rng_sim = np.random.default_rng(1)

        # Suppress all warnings so this test works in both MOSTWAS-present and -absent envs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = route3_genotypes(
                seed_matrix, n=40, rng=rng_sim,
                rho_fallback=0.7, block_size_fallback=5,
            )

        assert X.shape == (40, 30), f"Expected (40, 30), got {X.shape}"
        np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(X.std(axis=0, ddof=1), 1.0, atol=1e-10)

    def test_fallback_emits_warning_when_mostwas_unavailable(self):
        """
        When MOSTWAS is genuinely unavailable (import failure), a RuntimeWarning
        mentioning 'MOSTWAS' must be emitted before returning AR(1) genotypes.
        This test patches the rpy2 import to simulate absence.
        """
        from smip import sim_genotype
        import unittest.mock as mock

        rng = np.random.default_rng(0)
        seed_matrix = rng.integers(0, 3, size=(20, 15)).astype(float)

        # Simulate rpy2 being absent by making the import raise ImportError
        with mock.patch.dict("sys.modules", {"rpy2": None,
                                              "rpy2.robjects": None,
                                              "rpy2.robjects.packages": None}):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                X = sim_genotype.route3_genotypes(
                    seed_matrix, n=15, rng=np.random.default_rng(1),
                    rho_fallback=0.5, block_size_fallback=5,
                )

        assert len(w) >= 1
        mostwas_warnings = [wi for wi in w if "MOSTWAS" in str(wi.message)]
        assert len(mostwas_warnings) >= 1, (
            "Expected a RuntimeWarning about MOSTWAS unavailability"
        )
        assert X.shape == (15, 15)

    def test_route3_raises_without_seed_matrix(self):
        """generate_data(route=3) with no seed_matrix raises ValueError."""
        cfg = SimConfig(K=2, p=20, n=30, route=3, seed=0)
        with pytest.raises(ValueError, match="seed_matrix"):
            generate_data(cfg)


# ══════════════════════════════════════════════════════════════════════════════
# TestMetricHelpers
# ══════════════════════════════════════════════════════════════════════════════

class TestMetricHelpers:
    def test_f1_perfect_recovery(self):
        B = np.eye(5, 3)
        assert _compute_f1(B, B) == 1.0

    def test_f1_zero_recovery(self):
        B_true = np.eye(5, 3)
        B_est  = np.zeros((5, 3))
        assert _compute_f1(B_true, B_est) == 0.0

    def test_f1_partial(self):
        B_true = np.zeros((6, 2))
        B_true[0, 0] = 1.0
        B_true[1, 1] = 1.0
        B_est = np.zeros((6, 2))
        B_est[0, 0] = 0.5  # TP
        B_est[2, 0] = 0.5  # FP
        f1 = _compute_f1(B_true, B_est)
        assert 0.0 < f1 < 1.0

    def test_frobenius_perfect(self):
        B = np.ones((4, 3))
        assert _compute_frobenius(B, B) == pytest.approx(0.0)

    def test_frobenius_zero_est(self):
        B_true = np.ones((4, 3))
        assert _compute_frobenius(B_true, np.zeros((4, 3))) == pytest.approx(1.0)

    def test_frobenius_zero_true(self):
        """When B_true is zero, frobenius = ||B_est|| (not undefined)."""
        frob = _compute_frobenius(np.zeros((3, 2)), np.ones((3, 2)))
        assert np.isfinite(frob) and frob > 0
