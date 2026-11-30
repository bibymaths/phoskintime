"""PRIOR-A (Phase MX M0.3): declarative priors file -> per-parameter Prior; the legacy file reproduces today's prior
exactly; mode = "none" gives no term (the data-only objective); validation; provenance; PEtab and NumPyro adapters."""
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "priors_legacy.toml"
NAMES = ["c_k[K0]", "c_k[K1]", "A_i[P0]", "A_i[P1]", "B_i[P0]", "B_i[P1]", "C_i[P0]", "C_i[P1]", "D_i[P0]",
         "D_i[P1]", "Dp_i[P0_S1]", "Dp_i[P1_T2]", "Dp_i[P1_Y3]", "E_i[P0]", "E_i[P1]", "tf_scale"]
LO = np.full(len(NAMES), 1e-4)
HI = np.full(len(NAMES), 9.0)
LEGACY_DEFAULTS = np.array([0.3, 1.0, 1.0, 1.0, 0.05, 0.05, 0.5, 0.5, 0.05, 0.05, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])
BETA = {"K0": 0.3, "K1": None}  # K1 has no KinOpt beta -> fallback 1.0
LAM = 0.1


@pytest.fixture(autouse=True)
def _x64():
    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()


def _legacy():
    from networkmodel.priors import load_spec, resolve

    return resolve(load_spec(LEGACY), NAMES, LO, HI, kinopt_beta={k: v for k, v in BETA.items() if v is not None},
                   regularization_lambda=LAM, spec_path=LEGACY)


def _spec(tmp_path, text):
    p = tmp_path / "p.toml"
    p.write_text(text)
    return p


def test_legacy_resolves_to_the_former_defaults():
    pr = _legacy()
    assert pr.mode == "penalty" and pr.aggregation == "mean" and pr.strength == LAM and pr.n == len(NAMES)
    np.testing.assert_array_equal([r["center"] for r in pr.rows], LEGACY_DEFAULTS)
    assert all(r["width"] == 1.0 and r["family"] == "normal" and r["scale"] == "linear" for r in pr.rows)
    assert all(r["source"] for r in pr.rows)


def test_legacy_term_and_gradient_are_bit_identical_to_the_old_formula():
    import jax
    import jax.numpy as jnp

    from networkmodel.backend import ensure_jax_float64

    ensure_jax_float64()
    pr = _legacy()
    d0 = jnp.asarray(LEGACY_DEFAULTS)

    def old(x):  # networkmodel/backend.py make_simple_objective before PRIOR-A
        d = x[: d0.size] - d0
        return float(LAM) * jnp.mean(d * d)

    rng = np.random.default_rng(0)
    for _ in range(20):
        x = jnp.asarray(rng.uniform(1e-4, 9.0, len(NAMES)))
        assert np.asarray(pr.term(x)) == np.asarray(old(x))
        assert np.array_equal(np.asarray(jax.grad(pr.term)(x)), np.asarray(jax.grad(old)(x)))
        assert np.asarray(jax.jit(pr.term)(x)) == np.asarray(jax.jit(old)(x))
        assert np.array_equal(np.asarray(jax.jit(jax.grad(pr.term))(x)), np.asarray(jax.jit(jax.grad(old))(x)))


def test_mode_none_has_no_term(tmp_path):
    from networkmodel.priors import load_spec, resolve

    p = _spec(tmp_path, '[global]\nmode = "none"\nsource = "data-only"\n')
    pr = resolve(load_spec(p), NAMES, LO, HI)
    assert pr.term(np.ones(len(NAMES))) is None and not pr.active


def test_zero_strength_has_no_term(tmp_path):
    from networkmodel.priors import load_spec, resolve

    pr = resolve(load_spec(LEGACY), NAMES, LO, HI, kinopt_beta={"K0": 0.3}, regularization_lambda=0.0)
    assert pr.term(np.ones(len(NAMES))) is None


@pytest.mark.parametrize("text, match", [
    ('[global]\nmode = "penalty"\nsource = "s"\n[group.A_i]\nfamily = "normal"\ncenter = 1.0\nwidth = 1.0\n'
     'source = "s"\nwaiver = "w"\n', "not covered"),
    ('[global]\nmode = "penalty"\nsource = "s"\nbogus = 1\n', "unknown keys"),
    ('[global]\nmode = "penalty"\nsource = "s"\n[group.X_i]\nfamily = "flat"\nsource = "s"\n', "unknown group"),
    ('[global]\nmode = "sometimes"\nsource = "s"\n', "mode must be"),
    ('[global]\nmode = "penalty"\n', "source"),
])
def test_spec_errors(tmp_path, text, match):
    from networkmodel.priors import PriorSpecError, load_spec, resolve

    with pytest.raises(PriorSpecError, match=match):
        resolve(load_spec(_spec(tmp_path, text)), NAMES, LO, HI)


def _all_groups(entry):
    return "".join(f"[group.{g}]\n{entry}\n" for g in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))


def test_validation_centre_mass_width_entities(tmp_path):
    from networkmodel.priors import PriorSpecError, load_spec, resolve

    head = '[global]\nmode = "penalty"\nsource = "s"\n'
    ok = 'family = "lognormal"\ncenter = "design_geomean"\nwidth = "design_range/4"\nsource = "s"\n'
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok))), NAMES, LO, HI)
    assert all(r["mass_inside_bounds"] >= 0.95 for r in pr.rows)  # +-2 sd inside the bounds
    r0 = pr.rows[0]
    assert math.isclose(r0["center"], math.sqrt(1e-4 * 9.0)) and math.isclose(r0["width"], math.log(9.0 / 1e-4) / 4)
    with pytest.raises(PriorSpecError, match="outside the bounds"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_geomean"', "20.0")))), NAMES, LO, HI)
    with pytest.raises(PriorSpecError, match="prior mass"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_range/4"', "5.0")))), NAMES, LO, HI)
    waived = ok.replace('"design_range/4"', "5.0") + 'waiver = "wide on purpose"\n'
    resolve(load_spec(_spec(tmp_path, head + _all_groups(waived))), NAMES, LO, HI)
    with pytest.raises(PriorSpecError, match="width must be > 0"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok.replace('"design_range/4"', "0.0")))), NAMES, LO, HI)
    extra = '[entity."A_i:NOPE"]\nfamily = "flat"\nsource = "s"\n'
    with pytest.raises(PriorSpecError, match="not fitted parameters"):
        resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + extra)), NAMES, LO, HI)


def test_entity_override_and_fixed_parameters(tmp_path):
    from networkmodel.priors import load_spec, resolve

    head = '[global]\nmode = "penalty"\nsource = "s"\n'
    ok = 'family = "lognormal"\ncenter = "design_geomean"\nwidth = "design_range/4"\nsource = "s"\n'
    ent = '[entity."tf_scale"]\nfamily = "flat"\nsource = "flat unless justified"\n'
    fixed = np.zeros(len(NAMES), dtype=bool)
    fixed[1] = True  # fixed (no data influence): kept in the term, not validated
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + ent)), NAMES, LO, HI, fixed=fixed)
    assert pr.rows[-1]["family"] == "flat" and math.isnan(pr.rows[1]["mass_inside_bounds"]) and pr.rows[1]["fixed"]
    fixed[2] = True  # A_i[P0]: a centre outside the bounds of a fixed parameter is not an error
    out = '[entity."A_i:P0"]\nfamily = "lognormal"\ncenter = 20.0\nwidth = 1.0\nsource = "s"\n'
    pr = resolve(load_spec(_spec(tmp_path, head + _all_groups(ok) + ent + out)), NAMES, LO, HI, fixed=fixed)
    assert pr.rows[2]["center"] == 20.0


def test_resolved_csv_round_trip(tmp_path):
    import jax.numpy as jnp

    from networkmodel.priors import Prior

    pr = _legacy()
    sha = pr.to_csv(tmp_path / "priors_resolved.csv")
    assert len(sha) == 64
    back = Prior.from_csv(tmp_path / "priors_resolved.csv")
    x = jnp.asarray(np.random.default_rng(1).uniform(1e-4, 9.0, len(NAMES)))
    assert np.asarray(back.term(x)) == np.asarray(pr.term(x))
    assert [r["parameter"] for r in back.rows] == NAMES
    meta = pr.metadata(sha)
    assert meta["resolved_sha256"] == sha and meta["spec_sha256"] and meta["mode"] == "penalty"


def _mixed(tmp_path, mode):
    from networkmodel.priors import load_spec, resolve

    txt = (f'[global]\nmode = "{mode}"\nstrength = 2.0\naggregation = "sum"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"lognormal\"\ncenter = \"design_geomean\"\nwidth = \"design_range/4\"\n"
                     f"source = \"s\"\n" for g in ("A_i", "B_i", "C_i", "D_i"))
           + '[group.c_k]\nfamily = "normal"\ncenter = 1.0\nwidth = 2.0\nsource = "s"\nwaiver = "w"\n'
           + '[group.Dp_i]\nfamily = "halfnormal"\nwidth = 3.0\nsource = "s"\nwaiver = "w"\n'
           + '[group.E_i]\nfamily = "normal"\nscale = "log"\ncenter = 0.5\nwidth = 1.5\nsource = "s"\n'
           + '[group.tf_scale]\nfamily = "flat"\nsource = "s"\n')
    return resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI)


@pytest.mark.parametrize("mode", ["penalty", "likelihood"])
def test_petab_translation_matches_the_term(tmp_path, mode):
    """−Σ log p_PEtab(θ) − term(θ) is the same constant for every θ inside the bounds."""
    from scipy import stats

    pr = _mixed(tmp_path, mode)
    tab = pr.to_petab()
    assert {"objectivePriorType", "objectivePriorParameters", "initializationPriorType",
            "initializationPriorParameters", "parameterScale", "lowerBound", "upperBound"} <= set(tab.columns)
    assert (tab["initializationPriorType"] == "parameterScaleUniform").all()

    def nlp(x):
        s = 0.0
        for xi, (_, r) in zip(x, tab.iterrows()):
            a, b = (float(v) for v in r["objectivePriorParameters"].split(";"))
            t = r["objectivePriorType"]
            if t == "normal":
                s -= stats.norm.logpdf(xi, a, b)
            elif t == "parameterScaleNormal":
                s -= stats.norm.logpdf(math.log(xi), a, b)
            elif t == "logNormal":
                s -= stats.norm.logpdf(math.log(xi), a, b) - math.log(xi)
            elif t == "uniform":
                s -= stats.uniform.logpdf(xi, a, b - a)
            else:
                raise AssertionError(t)
        return s

    rng = np.random.default_rng(3)
    diffs = []
    for _ in range(8):
        x = np.exp(rng.uniform(np.log(LO), np.log(HI)))
        diffs.append(nlp(x) - float(pr.term(x)))
    assert np.ptp(diffs) <= 1e-9 * max(1.0, abs(diffs[0]))


@pytest.mark.parametrize("mode", ["penalty", "likelihood"])
def test_numpyro_translation_matches_the_term(tmp_path, mode):
    import jax.numpy as jnp

    pr = _mixed(tmp_path, mode)
    dists = pr.to_numpyro()
    assert list(dists) == NAMES

    def nlp(x):
        s = 0.0
        for xi, (d, space) in zip(x, dists.values()):
            s -= float(d.log_prob(jnp.log(xi) if space == "log" else jnp.asarray(xi)))
        return s

    rng = np.random.default_rng(4)
    diffs = [nlp(x) - float(pr.term(x)) for x in (np.exp(rng.uniform(np.log(LO), np.log(HI))) for _ in range(8))]
    assert np.ptp(diffs) <= 1e-9 * max(1.0, abs(diffs[0]))


def test_hierarchical_lognormal_partial_pooling(tmp_path):
    import jax.numpy as jnp

    from networkmodel.priors import load_spec, resolve

    txt = ('[global]\nmode = "penalty"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"flat\"\nsource = \"s\"\n"
                     for g in ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))
           + '[group.c_k]\nfamily = "hierarchical_lognormal"\ncenter = 0.3\nwidth = 1.0\nhyper_width = 2.0\n'
             'source = "s"\nwaiver = "w"\n')
    pr = resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI)
    x = np.full(len(NAMES), 0.5)
    x[0], x[1] = 0.2, 0.8
    r = np.asarray(pr.residuals(jnp.asarray(x)))
    m = 0.5 * (math.log(0.2) + math.log(0.8))
    np.testing.assert_allclose(sorted(r), sorted([(m - math.log(0.3)) / 2.0, math.log(0.2) - m, math.log(0.8) - m]))
    with pytest.raises(ValueError, match="hierarchical"):
        pr.to_petab()


def test_objective_prior_through_the_interface(tmp_path):
    """make_simple_objective: prior=None and a mode-"none" Prior give the same (data-only) objective, bit for bit;
    the legacy Prior adds exactly its term to the data terms."""
    import jax
    import jax.numpy as jnp

    from networkmodel.backend import detect_data_mode, make_simple_objective
    from networkmodel.cache import prepare_fast_loss_data
    from networkmodel.priors import load_spec, resolve
    from tests.dummy_fixtures import networkmodel_dummy_frames

    idx, df_prot, df_rna, df_pho, time_grid = networkmodel_dummy_frames(include_rna=True, include_phospho=True)
    loss_data = prepare_fast_loss_data(idx, df_prot, df_rna, df_pho, time_grid)
    mode = detect_data_mode(loss_data=loss_data)
    y0 = np.ones(6)
    names = ["A_i[a]", "B_i[a]"]
    lo, hi = np.full(2, 1e-3), np.full(2, 5.0)
    none = resolve(load_spec(_spec(tmp_path, '[global]\nmode = "none"\nsource = "s"\n')), names, lo, hi)
    leg_txt = ('[global]\nmode = "penalty"\nstrength = 0.1\naggregation = "mean"\nsource = "s"\n'
               '[group.A_i]\nfamily = "normal"\ncenter = 1.0\nwidth = 1.0\nsource = "s"\nwaiver = "w"\n'
               '[group.B_i]\nfamily = "normal"\ncenter = 0.05\nwidth = 1.0\nsource = "s"\nwaiver = "w"\n')
    leg = resolve(load_spec(_spec(tmp_path, leg_txt)), names, lo, hi)
    kw = dict(y0=y0, networkmodel_layout=True, return_breakdown=True)
    f0 = make_simple_objective(loss_data, mode, time_grid, **kw)
    fn = make_simple_objective(loss_data, mode, time_grid, prior=none, **kw)
    fl = make_simple_objective(loss_data, mode, time_grid, prior=leg, **kw)
    th = jnp.asarray([0.1, 0.2])
    (t0, b0), (tn, bn), (tl, bl) = f0(th), fn(th), fl(th)
    assert np.asarray(t0) == np.asarray(tn) and "prior" not in bn
    g = lambda f: np.asarray(jax.grad(lambda x: f(x)[0])(th))  # noqa: E731
    assert np.array_equal(g(f0), g(fn))
    rates = jax.nn.softplus(th)
    assert np.asarray(bl["prior"]) == np.asarray(leg.term(rates))
    assert np.asarray(tl) == np.asarray(t0 + leg.term(rates))


def test_hierarchical_hyper_residual_uses_the_mean_log_centre(tmp_path):
    import jax.numpy as jnp

    from networkmodel.priors import load_spec, resolve

    txt = ('[global]\nmode = "penalty"\nsource = "s"\n'
           + "".join(f"[group.{g}]\nfamily = \"flat\"\nsource = \"s\"\n"
                     for g in ("A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"))
           + '[group.c_k]\nfamily = "hierarchical_lognormal"\ncenter = "kinopt_beta"\ncenter_fallback = 1.0\n'
             'width = 1.0\nhyper_width = 2.0\nsource = "s"\nwaiver = "w"\n')
    pr = resolve(load_spec(_spec(tmp_path, txt)), NAMES, LO, HI, kinopt_beta={"K0": 0.3})  # K1 -> fallback 1.0
    x = np.full(len(NAMES), 0.5)
    x[0], x[1] = 0.2, 0.8
    r = np.asarray(pr.residuals(jnp.asarray(x)))
    m = 0.5 * (math.log(0.2) + math.log(0.8))
    hyper = (m - 0.5 * (math.log(0.3) + math.log(1.0))) / 2.0
    assert np.any(np.isclose(r, hyper, rtol=0, atol=1e-15))
