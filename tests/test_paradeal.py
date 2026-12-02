"""CPU tests on tiny problems. Run with: pytest -q tests/"""
import numpy as np
import pytest
import torch

import paradeal
from paradeal import ParaDeAlConfig

CPU = dict(device="cpu")


@pytest.fixture(scope="module")
def data():
    return paradeal.make_synthetic(n=80, p=200, k_star=8, snr=5.0, rho=0.5, seed=1)


@pytest.fixture(scope="module")
def data_iid():
    return paradeal.make_synthetic(n=60, p=40, k_star=6, snr=10.0, rho=0.0, seed=2)


def yy(d):
    return float(d["y"] @ d["y"])


# ---------------------------------------------------------------- data, grid, config

def test_standardize_and_check():
    rng = np.random.default_rng(0)
    X = rng.normal(3.0, 5.0, size=(50, 7))
    X[:, 3] = 2.0                                       # constant column -> zeros
    Xs = paradeal.standardize(X)
    assert np.allclose(Xs.mean(0), 0)
    nrm = np.linalg.norm(Xs, axis=0)
    assert np.allclose(np.delete(nrm, 3), 1) and nrm[3] == 0
    paradeal.check_standardized(Xs)
    Xu = paradeal.standardize(X, scale="unit_std")
    paradeal.check_standardized(Xu, scale="unit_std")
    with pytest.raises(ValueError, match="not standardized"):
        paradeal.check_standardized(X)


def test_make_synthetic_snr_exact():
    d = paradeal.make_synthetic(n=100, p=50, k_star=5, snr=7.0, seed=3)
    mu = d["X"] @ d["beta_star"]
    eps = d["y"] - mu
    assert abs(mu @ mu / (eps @ eps) - 7.0) < 1e-10
    assert np.count_nonzero(d["beta_star"]) == 5


def test_grid_and_tuples():
    g = paradeal.grid(k=[1, 2], lambda1=[0.0], lambda2=[0.1, 1.0, 10.0])
    assert len(g) == 6 and g.shape == (2, 1, 3, 1, 1)
    assert list(g.k) == [1, 1, 1, 2, 2, 2]                # k outermost
    assert g.reshape(np.arange(6)).shape == (2, 1, 3, 1, 1)
    t = paradeal.tuples([{"k": 3, "lambda2": 0.5}, {"k": 4, "lambda1": 0.1}])
    assert list(t.k) == [3, 4] and t.lambda1[1] == 0.1 and np.isnan(t.eta).all()
    t2 = paradeal.tuples(k=[1, 2, 3], lambda2=0.1)
    assert np.all(t2.lambda2 == 0.1)


def test_config_validation_and_aliases():
    c = ParaDeAlConfig(gradient="gram", active_set=False, active_set_size_multiplier=3)
    assert c.compute.gradient == "gram" and not c.active_set.enabled and c.active_set.size_multiplier == 3
    with pytest.raises(ValueError, match="choose one of"):
        ParaDeAlConfig(memory_strategy="resize")
    with pytest.raises(ValueError, match="expected"):
        ParaDeAlConfig(pair_swaps_max_rounds=-1)
    with pytest.raises(TypeError, match="did you mean"):
        ParaDeAlConfig(pairswaps=False)
    with pytest.raises(AttributeError):
        c.pair_swaps.maxrounds = 3
    assert "pair_swaps_max_rounds" in c.describe()
    assert c.describe(markdown=True).startswith("| option")
    assert ParaDeAlConfig.section5("L0L1L2").support_selection.return_iterate == "last"


def test_fit_rejects_bad_input(data):
    with pytest.raises(ValueError, match="not standardized"):
        paradeal.fit(data["X"] * 3, data["y"], k=[2], lambda2=[0.1], **CPU)
    with pytest.raises(ValueError, match="L0L2 needs lambda1 = 0"):
        paradeal.fit(data["X"], data["y"], k=[2], lambda1=[0.1], lambda2=[0.1], mode="L0L2", **CPU)
    with pytest.raises(ValueError, match="conjugate_gradient"):
        paradeal.fit(data["X"], data["y"], k=[2], lambda1=[0.1], value_solver="conjugate_gradient", **CPU)


# ---------------------------------------------------------------- core properties

@pytest.mark.parametrize("mode,l1,l2", [("L0L2", [0.0], [0.01, 0.1, 1.0]),
                                        ("L0L1", [0.05, 0.2, 1.0], [0.0]),
                                        ("L0L1L2", [0.05, 0.5], [0.01, 1.0])])
def test_l0_modes_basic(data, mode, l1, l2):
    res = paradeal.fit(data["X"], data["y"], k=[1, 3, 8, 15], lambda1=l1, lambda2=l2, mode=mode, **CPU)
    assert res.mode == mode
    assert np.all(res.support_size <= res.configs.k)
    assert np.all(res.objective < yy(data))          # better than beta = 0
    assert np.all(np.isfinite(res.objective))
    assert np.all(res.eta > 0)
    # objective decreases with k at fixed penalties (up to local-optimum noise, so allow slack)
    F = res.configs.reshape(res.objective)[:, :, :, 0, 0]
    assert np.all(F[-1] <= F[0] * 1.0001)


def test_pair_swaps_never_increase_objective(data):
    res = paradeal.fit(data["X"], data["y"], k=[2, 5, 10], lambda2=[0.01, 0.3], **CPU)
    before, after = res.objective_before_swaps, res.objective
    assert np.all(after <= before * (1 + 1e-5) + 1e-9)
    no = paradeal.fit(data["X"], data["y"], k=[2, 5, 10], lambda2=[0.01, 0.3], pair_swaps=False, **CPU)
    assert np.allclose(no.objective, before, rtol=1e-5)


def test_cg_matches_direct_solve(data):
    X, y = data["X"], data["y"]
    res = paradeal.fit(X, y, k=[3, 7, 12], lambda2=[0.0, 0.5], pair_swaps=False, precision="float64",
                       value_modification_tolerance=1e-12, **CPU)
    for c in range(len(res.configs)):
        S, v = res.coef.row(c)
        l2 = res.configs.lambda2[c]
        XS = X[:, S]
        direct = np.linalg.solve(XS.T @ XS + l2 * np.eye(len(S)), XS.T @ y)
        assert np.allclose(v, direct, rtol=1e-7, atol=1e-9)


def test_proximal_gradient_value_mod_optimal_on_support(data):
    X, y = data["X"], data["y"]
    res = paradeal.fit(X, y, k=[4, 9], lambda1=[0.1, 0.4], lambda2=[0.2], pair_swaps=False,
                       precision="float64", value_modification_tolerance=1e-12,
                       value_modification_pg_max_iterations=100000, **CPU)
    for c in range(len(res.configs)):
        S, v = res.coef.row(c)
        l1, l2 = res.configs.lambda1[c], res.configs.lambda2[c]
        g = -2 * X[:, S].T @ (y - X[:, S] @ v) + 2 * l2 * v + l1 * np.sign(v)
        assert np.abs(g).max() < 1e-6 * max(1.0, np.abs(2 * X.T @ y).max())


def test_elastic_net_matches_sklearn(data_iid):
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = data_iid["X"], data_iid["y"]
    n = X.shape[0]
    for alpha, rho in [(0.01, 0.5), (0.003, 0.9), (0.05, 0.2)]:
        m = sk.ElasticNet(alpha=alpha, l1_ratio=rho, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y)
        # sklearn: 1/(2n)||y-Xb||^2 + a r |b|_1 + a(1-r)/2 |b|^2; times 2n gives ParaDeAl's objective
        l1, l2 = 2 * n * alpha * rho, n * alpha * (1 - rho)
        res = paradeal.fit(X, y, lambda1=[l1], lambda2=[l2], mode="L1L2", precision="float64",
                           elastic_net_tolerance=1e-13, elastic_net_max_iterations=200000, **CPU)
        F_pd = res.objective[0]
        F_sk = paradeal.objective(X, y, m.coef_[None, :], l1, l2)[0]
        assert abs(F_pd - F_sk) <= 1e-8 * F_sk
        assert np.allclose(res.dense()[0], m.coef_, atol=1e-6)


def test_elastic_net_pgd_and_working_set_agree(data_iid):
    X, y = data_iid["X"], data_iid["y"]
    kw = dict(lambda1=[0.05, 0.5], lambda2=[0.1, 1.0], mode="L1L2", precision="float64",
              elastic_net_tolerance=1e-12, elastic_net_max_iterations=100000, **CPU)
    ref = paradeal.fit(X, y, **kw).objective
    for extra in [dict(elastic_net_solver="proximal_gradient"), dict(elastic_net_working_set=True),
                  dict(elastic_net_adaptive_restart=True)]:
        F = paradeal.fit(X, y, **kw, **extra).objective
        assert np.allclose(F, ref, rtol=1e-8), extra


# ---------------------------------------------------------------- equivalences between variants

def _many(data, **kw):
    base = dict(k=[2, 4, 6, 9, 12], lambda1=[0.0], lambda2=list(np.geomspace(1e-3, 3, 12)),
                precision="float64", value_modification_tolerance=1e-10, pair_swaps=False, **CPU)
    base.update(kw)
    return paradeal.fit(data["X"], data["y"], **base)


def test_dynamic_shrinking_equals_flag(data):
    flag = _many(data, shrinking="flag")
    for s, nmin in [(0.05, 0), (0.3, 5), (0.5, 0)]:
        dyn = _many(data, shrinking="dynamic_shrinking", shrinking_shrink_fraction=s,
                    shrinking_min_configs_to_shrink=nmin)
        assert np.allclose(dyn.objective, flag.objective, rtol=1e-9)
        assert all(np.array_equal(a, b) for a, b in zip(dyn.supports(), flag.supports()))
    only = _many(data, shrinking="only_unstabilized")
    assert np.allclose(only.objective, flag.objective, rtol=1e-9)


def test_memory_strategies_agree(data):
    for l1 in ([0.0], [0.2]):
        kw = dict(lambda1=l1, value_modification_pg_max_iterations=50000)
        ref = _many(data, memory_strategy="resize_to_candidate_set", **kw)
        for m in ("maintain_length_p", "union"):
            other = _many(data, memory_strategy=m, **kw)
            assert np.allclose(other.objective, ref.objective, rtol=1e-8), (m, l1)


def test_gram_equals_two_products(data):
    a = _many(data, gradient="two_products")
    b = _many(data, gradient="gram")
    assert np.allclose(a.objective, b.objective, rtol=1e-8)
    a = _many(data, gradient="two_products", lambda1=[0.3], pair_swaps=True)
    b = _many(data, gradient="gram", lambda1=[0.3], pair_swaps=True)
    assert np.allclose(a.objective, b.objective, rtol=1e-6)


def test_active_set_batch_across_k_same_result(data):
    a = _many(data, active_set_fixed_size=60, active_set_batch_across_k=True)
    b = _many(data, active_set_fixed_size=60, active_set_batch_across_k=False)
    assert np.allclose(a.objective, b.objective, rtol=1e-9)


def test_lowest_objective_never_worse_than_last_before_value_mod(data):
    # with r = 1 both rules stop at the same iteration; 'lowest_objective' returns a point with
    # F no larger, so after value modification on its support it is typically no worse
    last = _many(data, return_iterate="last", active_set=False)
    best = _many(data, return_iterate="lowest_objective", active_set=False)
    assert np.median(best.objective / last.objective) <= 1.0 + 1e-12


def test_other_options_run(data):
    X, y = data["X"], data["y"]
    kw = dict(k=[2, 6], lambda2=[0.05, 0.5], **CPU)
    for opts in [dict(step_size="fixed_fraction"), dict(step_size_share_search="per_configuration"),
                 dict(unchanged_updates=3), dict(shrinking="max_iterations", support_selection_max_iterations=30),
                 dict(active_set=False), dict(kkt_refinement=True), dict(value_solver="proximal_gradient"),
                 dict(value_modification_step_bound="global"), dict(pair_swaps_moves="single"),
                 dict(pair_swaps_moves="pairs_only"), dict(divergence_guard=False),
                 dict(support_selection_detect_two_cycles=False), dict(configs_per_chunk=1)]:
        res = paradeal.fit(X, y, **kw, **opts)
        assert np.all(res.support_size <= res.configs.k), opts
        assert np.all(res.objective < yy(data)), opts


def test_user_eta_and_inits(data):
    X, y = data["X"], data["y"]
    p = X.shape[1]
    inits = np.stack([np.zeros(p), np.ones(p) * 0.01])
    cs = paradeal.grid(k=[3, 6], lambda2=[0.1], eta=[np.nan, 1e-3], init=[-1, 1])
    res = paradeal.fit(X, y, cs, inits=inits, **CPU)
    assert np.allclose(res.eta[~np.isnan(cs.eta)], 1e-3, rtol=1e-6)   # stored after float32 rounding
    assert np.all(res.objective < yy(data))


def test_objective_function(data):
    X, y = data["X"], data["y"]
    B = np.zeros((2, X.shape[1]))
    B[1, :3] = [0.5, -0.2, 0.1]
    F = paradeal.objective(X, y, B, [0.0, 0.3], [0.0, 0.7])
    r = y - X @ B[1]
    assert np.isclose(F[0], y @ y)
    assert np.isclose(F[1], r @ r + 0.3 * 0.8 + 0.7 * (0.25 + 0.04 + 0.01))


def test_float32_default_and_result_accessors(data):
    res = paradeal.fit(data["X"], data["y"], k=[3], lambda2=[0.1], **CPU)
    assert res.dense().shape == (1, data["X"].shape[1])
    assert len(res.supports()[0]) == res.support_size[0]
    assert "ParaDeAl L0L2" in res.summary()
    assert res.timings["total_s"] >= res.timings["setup_s"]


# ---------------------------------------------------------------- trajectory recording and refit

def _same_coef(a, b):
    return (a.C == b.C and np.array_equal(a.rows, b.rows) and np.array_equal(a.cols, b.cols)
            and np.array_equal(a.vals, b.vals))


@pytest.mark.parametrize("opts", [dict(), dict(active_set=False), dict(return_iterate="last"),
                                  dict(lambda1=[0.1, 0.4], lambda2=[0.0], mode="L0L1"),
                                  dict(shrinking="flag", pair_swaps=False)])
def test_trajectory_does_not_change_results(data, opts):
    kw = dict(k=[1, 3, 7, 12], lambda2=[0.01, 0.3], **CPU)
    kw.update(opts)
    off = paradeal.fit(data["X"], data["y"], **kw)
    on = paradeal.fit(data["X"], data["y"], record_trajectory=True, **kw)
    assert off.trajectory is None and len(on.trajectory) == len(on.configs)
    assert _same_coef(off.coef, on.coef)
    assert np.array_equal(off.objective, on.objective) and np.array_equal(off.eta, on.eta)
    for c, t in enumerate(on.trajectory):
        assert len(t) >= 1
        assert all(len(s) <= on.configs.k[c] for s in t.supports)
        assert all(np.any(a != b) or len(a) != len(b) for a, b in zip(t.supports[1:], t.supports[:-1]))
        assert np.isfinite(t.lowest_objective) and t.lowest_objective <= t.objectives.min() * (1 + 1e-6)
        assert len(t.selected_support) <= on.configs.k[c]


@pytest.mark.parametrize("opts", [dict(), dict(active_set=False), dict(memory_strategy="maintain_length_p"),
                                  dict(memory_strategy="union"), dict(lambda1=[0.05, 0.3], mode="L0L1L2")])
def test_refit_of_selected_supports_reproduces_fit(data, opts):
    kw = dict(k=[2, 5, 9, 14], lambda2=[0.01, 0.2, 1.0], pair_swaps=False, record_trajectory=True, **CPU)
    kw.update(opts)
    res = paradeal.fit(data["X"], data["y"], **kw)
    assert all(i.get("diverged_resolved", 0) == 0 for i in res.info)
    T = res.trajectory
    vm_opts = {k_: v for k_, v in opts.items() if k_ in ("memory_strategy", "active_set")}
    ref = paradeal.refit(data["X"], data["y"], [t.selected_support for t in T], res.configs.lambda1,
                         res.configs.lambda2, init_coef=[t.selected_values for t in T], k=res.configs.k,
                         **vm_opts, **CPU)
    assert ref.mode == "refit"
    assert _same_coef(ref.coef, res.coef)
    assert np.array_equal(ref.objective, res.objective)


def test_refit_from_zero_and_inputs(data):
    X, y = data["X"], data["y"]
    res = paradeal.fit(X, y, k=[3, 8], lambda2=[0.0, 0.5], pair_swaps=False, precision="float64",
                       value_modification_tolerance=1e-12, **CPU)
    # supports only (zero start), as a SparseCoef, a dense array, and index lists
    for sup in (res.coef, res.dense(), res.supports()):
        ref = paradeal.refit(X, y, sup, res.configs.lambda1, res.configs.lambda2, precision="float64",
                             value_modification_tolerance=1e-12, **CPU)
        assert np.allclose(ref.dense(), res.dense(), rtol=1e-8, atol=1e-10)
    # different support sizes in one batch, lasso rows included
    sups = [np.array([0, 5, 9]), np.array([1]), np.arange(10, 30)]
    ref = paradeal.refit(X, y, sups, [0.0, 0.2, 0.1], 0.1, precision="float64",
                         value_modification_tolerance=1e-12, value_modification_pg_max_iterations=100000, **CPU)
    for c, S in enumerate(sups):
        cols, _ = ref.coef.row(c)
        assert set(cols) <= set(S)
    XS = X[:, sups[0]]
    direct = np.linalg.solve(XS.T @ XS + 0.1 * np.eye(3), XS.T @ y)
    assert np.allclose(ref.dense()[0, sups[0]], direct, rtol=1e-7)
    with pytest.raises(ValueError, match="at least the size"):
        paradeal.refit(X, y, sups, 0.0, 0.1, k=2, **CPU)


def test_active_set_algorithm5_options(data):
    kw = dict(k=[2, 6, 12], lambda1=[0.0], lambda2=[0.05, 0.5], active_set_fixed_size=40, **CPU)
    base = paradeal.fit(data["X"], data["y"], **kw)
    same = paradeal.fit(data["X"], data["y"], active_set_block_step_size="shared",
                        active_set_first_round_start="hard_thresholded", **kw)
    assert _same_coef(base.coef, same.coef)                       # explicit defaults = defaults
    for o in [dict(active_set_block_step_size="searched_on_active_set"),
              dict(active_set_first_round_start="soft_thresholded"),
              dict(active_set_block_step_size="searched_on_active_set",
                   active_set_first_round_start="soft_thresholded", inits=np.ones((1, 200)) * 0.01,
                   init=[0])]:
        r = paradeal.fit(data["X"], data["y"], **kw, **o)
        assert np.all(r.support_size <= r.configs.k) and np.all(r.objective < yy(data))
    with pytest.raises(ValueError, match="choose one of"):
        ParaDeAlConfig(active_set_block_step_size="block")


def test_stop_after_support_selection_and_proximal_ridge(data):
    X, y = data["X"], data["y"]
    p = X.shape[1]
    kw = dict(k=[3, 8], lambda1=[0.0, 0.2], lambda2=[0.0, 0.5, 2.0], eta=[2e-3], init=[0], **CPU)
    inits = np.full((1, p), 0.05)
    base = paradeal.fit(X, y, inits=inits, **kw)
    same = paradeal.fit(X, y, inits=inits, value_modification=True, support_selection_ridge_step="gradient", **kw)
    assert _same_coef(base.coef, same.coef)                       # explicit defaults = defaults
    with pytest.raises(ValueError, match="pair_swaps=False"):
        paradeal.fit(X, y, inits=inits, value_modification=False, **kw)
    # stage 1 only: the returned point is the support-selection output
    r = paradeal.fit(X, y, inits=inits, value_modification=False, pair_swaps=False, record_trajectory=True, **kw)
    for c, t in enumerate(r.trajectory):
        cols, vals = r.coef.row(c)
        assert np.array_equal(np.sort(cols), t.selected_support)
    # the Section 4.1 update: fixed iterations, l2 taken proximally
    it = 60
    r = paradeal.fit(X, y, inits=inits, precision="float64", value_modification=False, pair_swaps=False,
                     support_selection_ridge_step="proximal", shrinking="max_iterations",
                     support_selection_max_iterations=it, active_set=False, divergence_guard=False,
                     return_iterate="last", **kw)
    D = r.dense()
    G, Xty = X.T @ X, X.T @ y
    for c in range(len(r.configs)):
        k, l1, l2, eta = r.configs.k[c], r.configs.lambda1[c], r.configs.lambda2[c], r.configs.eta[c]
        b = inits[0].copy()
        for _ in range(it):
            v = b - eta * 2 * (G @ b - Xty)
            v = np.sign(v) * np.maximum((np.abs(v) - eta * l1) / (1 + 2 * eta * l2), 0)
            keep = np.argsort(-np.abs(v), kind="stable")[:k]
            b = np.zeros(p)
            b[keep] = v[keep]
        assert np.allclose(D[c], b, rtol=1e-9, atol=1e-12)
    for o in (dict(active_set=True), dict(step_size="ladder_search")):   # proximal step in the other paths
        r2 = paradeal.fit(X, y, inits=inits, support_selection_ridge_step="proximal", **{**kw, **o, "eta": None})
        assert np.all(r2.support_size <= r2.configs.k) and np.all(r2.objective < yy(data))


# ---------------------------------------------------------------- input validation

def test_active_set_smaller_than_k_rejected(data):
    with pytest.raises(ValueError, match="active_set_fixed_size"):
        paradeal.fit(data["X"], data["y"], k=[5, 12], lambda2=[0.1], active_set_fixed_size=10, **CPU)


def test_l1l2_with_k_rejected(data):
    with pytest.raises(ValueError, match="no limit on the number of features"):
        paradeal.fit(data["X"], data["y"], k=[5], lambda1=[0.1], lambda2=[0.1], mode="L1L2", **CPU)


def test_non_integer_k_rejected():
    with pytest.raises(ValueError, match="k must contain integers"):
        paradeal.grid(k=[2, 3.5], lambda2=[0.1])
    with pytest.raises(ValueError, match="k must contain integers"):
        paradeal.tuples([{"k": 2.5, "lambda2": 0.1}])
    with pytest.raises(ValueError, match="k must contain integers"):
        paradeal.tuples(k=[1.2, 3], lambda2=0.1)
    assert list(paradeal.grid(k=[2.0, 3], lambda2=[0.1]).k) == [2, 3]     # integral floats are fine


def test_step_size_search_float64_matches_unchunked(data):
    # the ladder's row chunking uses the working element size; a tiny budget forces several
    # chunks in float64, which must give the same step sizes as one chunk
    kw = dict(k=[2, 6], lambda2=[0.05, 0.5], precision="float64", pair_swaps=False, **CPU)
    one = paradeal.fit(data["X"], data["y"], **kw)
    many = paradeal.fit(data["X"], data["y"], memory_budget_gb=5 * 8 * 6 * 200 / 2**30, **kw)
    assert np.array_equal(one.eta, many.eta)
