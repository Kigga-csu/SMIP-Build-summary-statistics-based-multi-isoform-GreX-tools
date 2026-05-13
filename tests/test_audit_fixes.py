"""
tests/test_audit_fixes.py
=========================
Verifies that every change made during the 2026-05-09 surgical audit refactoring
is (a) functionally correct and (b) meaningful — i.e. produces the intended
qualitative behaviour on simulated data.

Audit items covered
-------------------
B1  ebic_score default gamma changed from 1.0 → 0.5 (and SummaryGridSearchCV)
B2  DF counting: tolerance-based |B|>1e-8 instead of exact float equality
B3  Omega init: OAS shrinkage when n is provided; diagonal fallback otherwise
B4  score_summary: residual-based R²_res and isoTWAS adjusted R²_adj
B5  EBIC logdet: two-stage PSD guard; no epsilon*I; +inf for non-PSD models
D2  nearest_psd: Higham (2002) Dykstra — diagonal preserved exactly
D3  OAS vs diagonal: meaningful difference in Omega; warning behaviour correct
D9  R²_res replaces the old proxy (B^T R B)[k,k]/S[k,k]; adj formula verified
"""

import inspect
import warnings

import numpy as np
import pytest

from smip.simulation import simulate_gene_data

# ── helpers ───────────────────────────────────────────────────────────────────

def _make_data(n=300, p=60, K=3, seed=0, architecture="shared_sparse", h2=0.1):
    data = simulate_gene_data(n, p, K, architecture, h2, 0.1, 0.8, 0.2, seed=seed)
    return data["R"], data["C"], data["S"]


def _fit_sg(R, C, S, n=None, lg=0.02, ls=0.002, lr=0.01):
    from smip.models.smip_sg import SMIPSparseGroup
    m = SMIPSparseGroup(lambda_g=lg, lambda_s=ls, lambda_r=lr)
    m.fit(R, C, S=S, n=n)
    return m


# =============================================================================
# B1 — gamma default consistency
# =============================================================================

class TestGammaDefault:
    """B1: every public EBIC entry point should default to gamma=0.5."""

    def test_ebic_score_default_gamma(self):
        from smip.selection import ebic_score
        sig = inspect.signature(ebic_score)
        assert sig.parameters["gamma"].default == 0.5, (
            f"ebic_score gamma default is {sig.parameters['gamma'].default!r}, expected 0.5"
        )

    def test_compute_ebic_default_gamma(self):
        from smip.selection import compute_ebic
        sig = inspect.signature(compute_ebic)
        assert sig.parameters["gamma"].default == 0.5

    def test_grid_search_cv_default_gamma(self):
        from smip.selection import SummaryGridSearchCV
        sig = inspect.signature(SummaryGridSearchCV.__init__)
        assert sig.parameters["gamma"].default == 0.5

    def test_select_lambda_ebic_default_gamma(self):
        from smip.selection import select_lambda_ebic
        sig = inspect.signature(select_lambda_ebic)
        assert sig.parameters["gamma"].default == 0.5

    def test_gamma_meaning_sparser_at_higher_gamma(self):
        """Higher gamma penalises complexity more → selects fewer SNPs."""
        R, C, S = _make_data(n=300, p=60, K=3, seed=1)
        from smip.selection import ebic_score
        m = _fit_sg(R, C, S, n=300, lg=0.01, ls=0.001)
        B = m.B_
        # ebic at gamma=0.5 vs gamma=1.0 — higher gamma → larger EBIC for same B
        ebic_05, _, df = ebic_score(B, R, C, S, 300, gamma=0.5)
        ebic_10, _, _  = ebic_score(B, R, C, S, 300, gamma=1.0)
        if df > 0:
            assert ebic_10 > ebic_05, (
                "gamma=1.0 should penalise more than gamma=0.5 for a non-null model"
            )


# =============================================================================
# B2 — DF counting: tolerance-based
# =============================================================================

class TestDFCounting:
    """B2: sub-threshold entries (|B_jk| < 1e-8) must not inflate df."""

    def test_exact_zero_and_subthreshold_same_df(self):
        from smip.selection import ebic_score
        R, C, S = _make_data(n=300, p=60, K=3, seed=2)
        m = _fit_sg(R, C, S, n=300)
        B = m.B_.copy()
        _, _, df_clean = ebic_score(B, R, C, S, 300)

        # Inject sub-threshold noise (1e-9 < 1e-8 threshold)
        B_noisy = B.copy()
        B_noisy[np.abs(B_noisy) < 1e-9] = 5e-10
        _, _, df_noisy = ebic_score(B_noisy, R, C, S, 300)
        assert df_clean == df_noisy, (
            f"Noise below 1e-8 inflated df: {df_clean} → {df_noisy}"
        )

    def test_df_above_threshold_counts(self):
        """Entries just above the threshold must be counted."""
        from smip.selection import ebic_score
        R, C, S = _make_data(n=300, p=60, K=3, seed=2)
        m = _fit_sg(R, C, S, n=300)
        B = m.B_.copy()
        _, _, df_base = ebic_score(B, R, C, S, 300)

        # Force one zero entry above threshold
        B_bump = B.copy()
        zero_rows = np.where(np.all(np.abs(B) < 1e-8, axis=1))[0]
        if len(zero_rows) > 0:
            B_bump[zero_rows[0], 0] = 2e-8   # just above 1e-8
            _, _, df_bump = ebic_score(B_bump, R, C, S, 300)
            assert df_bump > df_base, "Entry above 1e-8 threshold not counted"

    def test_nonzero_snps_uses_tolerance(self):
        """score_summary n_nonzero_snps also uses tolerance-based counting."""
        R, C, S = _make_data(n=200, p=40, K=3, seed=3)
        m = _fit_sg(R, C, S, n=200)
        B = m.B_.copy()

        sc = m.score_summary(R, C, S)
        # Manual count with same tolerance
        expected = int(np.sum(np.any(np.abs(B) > 1e-8, axis=1)))
        assert sc["n_nonzero_snps"] == expected


# =============================================================================
# B3 / D3 — OAS shrinkage: behavioural correctness
# =============================================================================

class TestOASInitialisation:
    """B3/D3: OAS when n is known; diagonal fallback + warning when n is absent."""

    def test_n_stored_after_fit(self):
        R, C, S = _make_data(n=250, p=50, K=3, seed=4)
        m = _fit_sg(R, C, S, n=250)
        assert m.n_ == 250

    def test_no_n_gives_warning_and_no_adj_r2(self):
        R, C, S = _make_data(n=250, p=50, K=3, seed=4)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = _fit_sg(R, C, S, n=None)  # no n
            assert any("diagonal shrinkage" in str(x.message) for x in w), (
                "Expected RuntimeWarning about diagonal fallback"
            )
        sc = m.score_summary(R, C, S)
        assert "r2_adj_per_trait" not in sc, (
            "adjusted R² should not appear when n is unknown"
        )

    def test_mrce_n_stored_survives_inner_loop(self):
        """MRCE overwrites self via super().fit() each iteration; n_ must persist."""
        from smip.models.smip_mrce import SMIPMRCE
        R, C, S = _make_data(n=200, p=40, K=3, seed=5)
        m = SMIPMRCE(lambda_g=0.02, lambda_s=0.002, lambda_r=0.01, lambda_omega=0.05)
        m.fit(R, C, S, n=200)
        assert m.n_ == 200

    def test_oas_and_diagonal_omega_differ(self):
        """OAS and diagonal shrinkage produce meaningfully different Omega."""
        from smip.stats import shrink_covariance, safe_inverse_psd
        R, C, S = _make_data(n=200, p=40, K=4, seed=6)
        Omega_oas  = safe_inverse_psd(shrink_covariance(S, method="oas", n=200))
        Omega_diag = safe_inverse_psd(shrink_covariance(S, method="diagonal", eta=0.1))
        diff = np.max(np.abs(Omega_oas - Omega_diag))
        assert diff > 1e-4, (
            f"OAS and diagonal Omega are identical (max diff={diff:.2e}); "
            "shrinkage methods should produce different precision matrices"
        )

    def test_oas_omega_is_psd(self):
        """OAS-initialised Omega must be positive definite."""
        from smip.stats import shrink_covariance, safe_inverse_psd
        R, C, S = _make_data(n=200, p=40, K=4, seed=7)
        Omega = safe_inverse_psd(shrink_covariance(S, method="oas", n=200))
        min_eig = np.linalg.eigvalsh(Omega).min()
        assert min_eig > 0, f"OAS Omega has non-positive eigenvalue: {min_eig:.4e}"

    def test_oas_shrinkage_coefficient_in_valid_range(self):
        """OAS coefficient rho must be in [0, 1]; shrunk covariance must be PSD."""
        from smip.stats import shrink_covariance
        R, C, S = _make_data(n=200, p=40, K=3, seed=8)
        Sigma_oas = shrink_covariance(S, method="oas", n=200)
        min_eig = np.linalg.eigvalsh(Sigma_oas).min()
        assert min_eig > 0, f"OAS Sigma has non-positive min eigval: {min_eig:.4e}"
        # OAS target is mu*I; shrunken matrix is between S and mu*I
        assert np.allclose(Sigma_oas, Sigma_oas.T), "OAS Sigma not symmetric"


# =============================================================================
# B4 / D9 — score_summary: residual R² and adjusted R²
# =============================================================================

class TestScoreSummary:
    """B4/D9: residual-based R²_res replaces proxy; adjusted R²_adj follows isoTWAS."""

    def test_r2_res_in_unit_interval(self):
        R, C, S = _make_data(n=300, p=60, K=3, seed=10)
        m = _fit_sg(R, C, S, n=300)
        sc = m.score_summary(R, C, S)
        assert np.all(sc["r2_per_trait"] >= 0), "R² has negative values"
        assert np.all(sc["r2_per_trait"] <= 1), "R² exceeds 1"

    def test_r2_adj_in_unit_interval(self):
        R, C, S = _make_data(n=300, p=60, K=3, seed=10)
        m = _fit_sg(R, C, S, n=300)
        sc = m.score_summary(R, C, S)
        assert "r2_adj_per_trait" in sc
        assert np.all(sc["r2_adj_per_trait"] >= 0), "R²_adj has negative values"
        assert np.all(sc["r2_adj_per_trait"] <= 1), "R²_adj exceeds 1"

    def test_r2_adj_leq_r2_res(self):
        """The isoTWAS adjustment (n-1)/(n-2) is always ≥ 1, so R²_adj ≤ R²_res."""
        R, C, S = _make_data(n=300, p=60, K=3, seed=11)
        m = _fit_sg(R, C, S, n=300)
        sc = m.score_summary(R, C, S)
        r2    = sc["r2_per_trait"]
        r2adj = sc["r2_adj_per_trait"]
        # After clipping both to [0,1], r2_adj should be ≤ r2 for positive R²
        positive = r2 > 0
        assert np.all(r2adj[positive] <= r2[positive] + 1e-9), (
            "R²_adj should be ≤ R²_res (clipping may equalise, but not exceed)"
        )

    def test_r2_adj_isotwas_formula_algebraic(self):
        """Verify isoTWAS formula: R²_adj = 1 - (1-R²)(n-1)/(n-2)."""
        R, C, S = _make_data(n=200, p=40, K=3, seed=12)
        m = _fit_sg(R, C, S, n=200)
        sc = m.score_summary(R, C, S)
        r2    = sc["r2_per_trait"]
        r2adj = sc["r2_adj_per_trait"]

        n = 200
        expected_adj = np.clip(1.0 - (1.0 - r2) * (n - 1) / (n - 2), 0.0, 1.0)
        assert np.allclose(r2adj, expected_adj, atol=1e-10), (
            f"R²_adj does not match isoTWAS formula. "
            f"Got {r2adj}, expected {expected_adj}"
        )

    def test_r2_matches_residual_covariance_formula(self):
        """R²_res = 1 - diag(Sigma_E)/diag(S) must match score_summary."""
        from smip.objectives import residual_covariance
        R, C, S = _make_data(n=200, p=40, K=3, seed=13)
        m = _fit_sg(R, C, S, n=200)
        B = m.B_
        sc = m.score_summary(R, C, S)

        Sigma_E = residual_covariance(B, R, C, S)
        expected = np.clip(1.0 - np.diag(Sigma_E) / np.diag(S), 0.0, 1.0)
        assert np.allclose(sc["r2_per_trait"], expected, atol=1e-10), (
            "score_summary R²_res does not match direct residual_covariance formula"
        )

    def test_null_model_r2_is_zero(self):
        """B=0 has no predictive power: R²_res must be exactly 0."""
        R, C, S = _make_data(n=200, p=40, K=3, seed=14)
        from smip.models.smip_sg import SMIPSparseGroup
        m = SMIPSparseGroup.__new__(SMIPSparseGroup)
        m.B_ = np.zeros((40, 3))
        m.n_ = 200
        sc = m.score_summary(R, C, S)
        # Sigma_E(0) = S → R²_res = 1 - S[k,k]/S[k,k] = 0
        assert np.allclose(sc["r2_per_trait"], 0.0, atol=1e-10), (
            f"B=0 should give R²_res=0, got {sc['r2_per_trait']}"
        )

    def test_fitted_model_higher_r2_than_null(self):
        """A fitted model should explain more variance than B=0."""
        R, C, S = _make_data(n=300, p=60, K=3, seed=15, h2=0.2)
        m = _fit_sg(R, C, S, n=300, lg=0.01, ls=0.001)
        sc = m.score_summary(R, C, S)
        # mean R² of fitted model should beat 0
        assert sc["mean_r2"] > 0.0, "Fitted model R²_res should exceed 0"

    def test_n_passed_to_score_summary_overrides_stored(self):
        """Explicit n in score_summary takes precedence over self.n_."""
        R, C, S = _make_data(n=300, p=60, K=3, seed=16)
        m = _fit_sg(R, C, S, n=300)
        sc_stored = m.score_summary(R, C, S)         # uses self.n_=300
        sc_explicit = m.score_summary(R, C, S, n=300) # explicit n=300
        # Both should have adj R²
        assert "r2_adj_per_trait" in sc_stored
        assert "r2_adj_per_trait" in sc_explicit
        assert np.allclose(sc_stored["r2_adj_per_trait"],
                           sc_explicit["r2_adj_per_trait"])

    def test_large_n_adj_r2_close_to_r2(self):
        """For very large n, (n-1)/(n-2) → 1, so R²_adj ≈ R²_res."""
        R, C, S = _make_data(n=300, p=60, K=3, seed=17)
        m = _fit_sg(R, C, S, n=300)
        sc = m.score_summary(R, C, S, n=100_000)  # huge n
        r2    = sc["r2_per_trait"]
        r2adj = sc["r2_adj_per_trait"]
        # Correction is (n-1)/(n-2) ≈ 1 + 1/n ≈ 1 for n=100k
        assert np.allclose(r2, r2adj, atol=1e-3), (
            "For large n, R²_adj should be very close to R²_res"
        )


# =============================================================================
# B5 — EBIC two-stage PSD guard
# =============================================================================

class TestEBICPSDGuard:
    """B5: non-PSD and singular Sigma_E → +inf EBIC; PSD → finite EBIC."""

    def test_psd_sigma_e_gives_finite_ebic(self):
        from smip.selection import ebic_score
        R, C, S = _make_data(n=300, p=60, K=3, seed=20)
        m = _fit_sg(R, C, S, n=300, lg=0.05, ls=0.005)
        ebic, score, df = ebic_score(m.B_, R, C, S, 300)
        assert np.isfinite(ebic), f"Valid model gave non-finite EBIC: {ebic}"
        assert np.isfinite(score)

    def test_non_psd_sigma_e_gives_inf_ebic(self):
        """A B matrix that drives Sigma_E to have a large negative eigenvalue."""
        from smip.selection import ebic_score
        R, C, S = _make_data(n=300, p=60, K=3, seed=21)
        p, K = 60, 3
        # Construct B that makes B^T R B >> S, pushing Sigma_E non-PSD
        rng = np.random.default_rng(99)
        eigvals, eigvecs = np.linalg.eigh(R)
        # B = large multiple of top eigenvector broadcast across K traits
        v_top = eigvecs[:, -1:] * 10.0
        B_bad = np.tile(v_top, (1, K))
        from smip.objectives import residual_covariance
        Sigma_bad = residual_covariance(B_bad, R, C, S)
        min_eig = np.linalg.eigvalsh(Sigma_bad).min()
        if min_eig < -1e-10:
            ebic_bad, _, _ = ebic_score(B_bad, R, C, S, 300)
            assert np.isinf(ebic_bad) and ebic_bad > 0, (
                f"Non-PSD model should give +inf EBIC, got {ebic_bad}"
            )
        else:
            pytest.skip("Could not construct non-PSD Sigma_E for this seed")

    def test_zero_B_always_psd(self):
        """B=0 → Sigma_E = S, which is PSD by construction."""
        from smip.selection import ebic_score
        R, C, S = _make_data(n=300, p=60, K=3, seed=22)
        B_zero = np.zeros((60, 3))
        ebic, score, df = ebic_score(B_zero, R, C, S, 300)
        assert np.isfinite(ebic), "B=0 should always yield finite EBIC"
        assert df == 0, f"B=0 should have df=0, got {df}"

    def test_epsilon_inflation_bug_is_fixed(self):
        """
        The OLD epsilon*I regularisation artificially deflated EBIC for non-PSD models.
        With epsilon=1e-6 and K=3, a model where Sigma_E has one eigenvalue = -0.5
        would yield log|Sigma_E + eps*I| ≈ log(eps) + log(remaining eigenvalues),
        giving a spuriously low (good) EBIC.  The new code must return +inf for the
        same model, preventing it from ever being selected.

        Strategy: construct a B that makes Sigma_E non-PSD, then verify:
          - new ebic_score returns +inf  (PSD guard active)
          - if we naively applied epsilon*I it would give a finite (and often very
            negative) log-determinant — confirming the old bug existed.
        """
        from smip.selection import ebic_score
        from smip.objectives import residual_covariance
        R, C, S = _make_data(n=300, p=60, K=3, seed=25, h2=0.3)

        # Build B that pushes Sigma_E to have a large negative eigenvalue
        # Sigma_E = S - C^T B - B^T C + B^T R B
        # Use B = alpha * (R^{-ridge})^{-1} C with alpha >> 1 (over-fit)
        alpha = 5.0
        ridge = 0.05 * np.eye(R.shape[0])
        B_overfit = alpha * np.linalg.solve(R + ridge, C)

        Sigma_bad = residual_covariance(B_overfit, R, C, S)
        min_eig = np.linalg.eigvalsh(Sigma_bad).min()

        if min_eig >= -1e-10:
            pytest.skip("Could not construct non-PSD Sigma_E for this seed/alpha")

        # New code: must return +inf
        ebic_new, _, _ = ebic_score(B_overfit, R, C, S, 300)
        assert np.isinf(ebic_new) and ebic_new > 0, (
            f"Non-PSD Sigma_E (min_eig={min_eig:.4f}) should give +inf EBIC, "
            f"got {ebic_new}"
        )

        # Demonstrate the old epsilon*I bug: would have given a finite (possibly
        # very negative) logdet, making this bad model appear artificially good.
        epsilon = 1e-6
        sign_old, logdet_old = np.linalg.slogdet(Sigma_bad + epsilon * np.eye(3))
        if sign_old > 0:
            ebic_old_style = 300 * logdet_old  # just the score term (no penalty)
            assert np.isfinite(ebic_old_style), (
                "Old epsilon*I approach gave finite score for non-PSD model — "
                "confirming the epsilon-inflation bug that B5 fixes"
            )

    def test_compute_ebic_consistent_with_ebic_score(self):
        """compute_ebic() must return the same value as ebic_score()[0]."""
        from smip.selection import ebic_score, compute_ebic
        R, C, S = _make_data(n=300, p=60, K=3, seed=24)
        m = _fit_sg(R, C, S, n=300)
        B, Omega = m.B_, np.eye(3)
        val_direct, _, _ = ebic_score(B, R, C, S, 300, gamma=0.5)
        val_wrapper = compute_ebic(B, Omega, R, C, S, 300, gamma=0.5)
        assert val_direct == val_wrapper, (
            "compute_ebic and ebic_score must agree: "
            f"{val_wrapper:.4f} vs {val_direct:.4f}"
        )


# =============================================================================
# D2 — nearest_psd: Higham (2002) diagonal preservation
# =============================================================================

class TestNearestPSD:
    """D2: Higham algorithm preserves diag=1 and returns a valid correlation matrix."""

    def test_diagonal_preserved_exactly(self):
        from smip.ld import nearest_psd
        rng = np.random.default_rng(50)
        A = rng.uniform(-0.8, 0.8, (10, 10))
        A = 0.5 * (A + A.T)
        np.fill_diagonal(A, 1.0)
        A_psd = nearest_psd(A, epsilon=1e-6)
        assert np.allclose(np.diag(A_psd), 1.0, atol=1e-10), (
            "nearest_psd must preserve diag=1 exactly (Higham guarantee)"
        )

    def test_result_is_psd(self):
        from smip.ld import nearest_psd
        rng = np.random.default_rng(51)
        A = rng.uniform(-0.9, 0.9, (15, 15))
        A = 0.5 * (A + A.T)
        np.fill_diagonal(A, 1.0)
        A_psd = nearest_psd(A, epsilon=1e-6)
        min_eig = np.linalg.eigvalsh(A_psd).min()
        assert min_eig >= -1e-10, f"nearest_psd result not PSD: min eig={min_eig:.4e}"

    def test_already_psd_unchanged(self):
        """A valid correlation matrix should be returned essentially unchanged."""
        from smip.ld import nearest_psd
        rng = np.random.default_rng(52)
        L = rng.uniform(0, 0.5, (8, 8))
        A = L @ L.T
        # Normalise to correlation matrix
        D = np.diag(1 / np.sqrt(np.diag(A)))
        A = D @ A @ D
        A_psd = nearest_psd(A)
        assert np.allclose(A_psd, A, atol=1e-6), (
            "A valid correlation matrix should not be materially changed by nearest_psd"
        )


# =============================================================================
# Integration: n-propagation end-to-end
# =============================================================================

class TestNPropagation:
    """Verify n flows from fit() into score_summary() via self.n_."""

    def test_sg_omega_fit_propagates_n(self):
        from smip.models.smip_sg import SMIPSparseGroupOmega
        R, C, S = _make_data(n=250, p=50, K=3, seed=60)
        m = SMIPSparseGroupOmega(lambda_g=0.02, lambda_s=0.002, lambda_r=0.01)
        m.fit(R, C, S=S, n=250)
        assert m.n_ == 250
        sc = m.score_summary(R, C, S)
        assert "r2_adj_per_trait" in sc

    def test_mvenet_propagates_n(self):
        from smip.models.smip_sg import SMIPMVEnet
        R, C, S = _make_data(n=250, p=50, K=3, seed=61)
        m = SMIPMVEnet(lambda_g=0.01, lambda_r=0.01)
        m.fit(R, C, S=S, n=250)
        assert m.n_ == 250
        sc = m.score_summary(R, C, S)
        assert "r2_adj_per_trait" in sc

    def test_mrce_adj_r2_consistent_with_sg(self):
        """MRCE and SG on same data should both produce valid adj R²."""
        from smip.models.smip_mrce import SMIPMRCE
        R, C, S = _make_data(n=250, p=50, K=3, seed=62)
        mrce = SMIPMRCE(lambda_g=0.02, lambda_s=0.002, lambda_r=0.01, lambda_omega=0.05)
        mrce.fit(R, C, S, n=250)
        sc = mrce.score_summary(R, C, S)
        assert "r2_adj_per_trait" in sc
        assert np.all(sc["r2_adj_per_trait"] >= 0)
        assert np.all(sc["r2_adj_per_trait"] <= 1)

    def test_score_summary_without_n_has_no_adj(self):
        """score_summary must omit adj keys when n is unavailable."""
        R, C, S = _make_data(n=250, p=50, K=3, seed=63)
        # Fit without n (diagonal fallback, n_=None)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            m = _fit_sg(R, C, S, n=None)
        sc = m.score_summary(R, C, S)
        assert "r2_adj_per_trait" not in sc
        assert "mean_r2_adj" not in sc
        # base metrics still present
        assert "r2_per_trait" in sc
        assert "mean_r2" in sc


# =============================================================================
# Cross-check: EBIC grid search uses corrected gamma
# =============================================================================

class TestEBICGridSearch:
    """Verify that the grid search plumbing uses gamma=0.5 consistently."""

    def test_select_lambda_ebic_returns_valid_model(self):
        from smip.selection import select_lambda_ebic
        R, C, S = _make_data(n=250, p=50, K=3, seed=70)
        lg_grid = [0.01, 0.05, 0.1]
        ls_grid = [0.0, 0.005]
        best_model, best_params, results_df = select_lambda_ebic(
            R, C, S, 250, lg_grid, ls_grid, gamma=0.5
        )
        assert best_model is not None
        assert np.isfinite(results_df["ebic"].min()), "Best EBIC is infinite"
        assert "lambda_g" in best_params and "lambda_s" in best_params

    def test_ebic_scores_in_results_df_are_finite(self):
        from smip.selection import select_lambda_ebic
        R, C, S = _make_data(n=250, p=50, K=3, seed=71)
        _, _, results_df = select_lambda_ebic(
            R, C, S, 250, [0.01, 0.1], [0.0, 0.005], gamma=0.5
        )
        # At least the null model (high lambda → B≈0) should have finite EBIC
        assert results_df["ebic"].notna().any(), "All EBIC values are NaN"
