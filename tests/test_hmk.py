"""HMK 01: hierarchical Markov regimes on MNQ (discussions/MNQ_Hierarchical_Markov/001)."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from equity_trading import hmk as H
from equity_trading import micro_bars as MB
from equity_trading.futures import CHICAGO

D = dt.date


def _sim(T=20000, seed=0):
    """2-state child chain whose transition matrix depends on a known 2-state parent (one-hot)."""
    rng = np.random.default_rng(seed)
    A = np.array([[[0.95, 0.05], [0.30, 0.70]], [[0.70, 0.30], [0.05, 0.95]]])
    mu, sd = np.array([-5.0, 5.0]), np.array([4.0, 4.0])
    parent = (np.arange(T) // 500) % 2
    s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = rng.choice(2, p=A[parent[t], s[t - 1]])
    y = rng.normal(mu[s], sd[s])
    W = np.zeros((T, 2)); W[np.arange(T), parent] = 1
    return y, W, A, mu


def test_em_recovers_parent_dependent_transitions():
    y, W, A, mu = _sim()
    m = H.fit(y, np.ones(len(y), bool), W, H.HMKConfig(K=2, n_starts=3))
    assert np.allclose(m.mu, mu, atol=0.3)
    assert np.allclose(m.A, A, atol=0.04)


def test_filter_is_causal():
    y, W, _, _ = _sim(3000)
    m = H.fit(y, np.ones(len(y), bool), W, H.HMKConfig(K=2, n_starts=1))
    obs = np.ones(len(y), bool)
    _, p1 = H.filter_run(m, y, obs, W)
    y2 = y.copy(); y2[2000:] = 100.0
    _, p2 = H.filter_run(m, y2, obs, W)
    assert np.allclose(p1[:2001], p2[:2001])             # P(s_t | F_{t-1}) for t <= 2000 ignores y_2000 onwards
    assert np.allclose(p1.sum(1), 1)


def _day_minutes(day, iid=1, price=10000.0):
    open_ = pd.Timestamp(day - dt.timedelta(days=1), tz=CHICAGO) + pd.Timedelta(hours=17)
    ts = (open_ + pd.to_timedelta(np.arange(H.SESSION_MIN), unit="min")).tz_convert("UTC")
    c = price + 0.25 * np.arange(H.SESSION_MIN)
    return pd.DataFrame({"close": c, "volume": 1, "instrument_id": iid}, index=pd.DatetimeIndex(ts, name="ts"))


def test_session_bars_grid_and_roll():
    m1 = pd.concat([_day_minutes(D(2021, 3, 8)), _day_minutes(D(2021, 3, 9), iid=2, price=11000.0)])
    b = H.session_bars(m1)
    assert len(b["1h"]) == 46 and len(b["15m"]) == 184 and len(b["1d"]) == 2
    h = b["1h"]
    assert not h.obs[h["first"]].any()                   # first bar of each day never observed
    assert h.loc[1, "ret_bp"] == pytest.approx(1e4 * np.log((10000 + 0.25 * 119) / (10000 + 0.25 * 59)))
    assert not b["1d"].obs.iloc[1]                       # contract switch between the two days
    assert h.ts.iloc[0] == pd.Timestamp("2021-03-07 23:00", tz="UTC")


def test_positions_costs():
    cfg = H.HMKConfig()
    df = pd.DataFrame({"trade_date": [D(2021, 1, 4)] * 4, "k": [0, 1, 2, 3], "close": [100, 101, 100, 102.0],
                       "e_bp": [0, 1.0, -1.0, -1.0], "first": [True, False, False, False],
                       "obs": [False, True, True, True]})
    p = H.daily_pnl(df, cfg).iloc[0]
    # long bar 1 (+4 ticks), short bar 2 (+4), short bar 3 (-8): gross 0; units: 1 entry + 2 flip + 1 exit = 4
    assert p.gross == 0 and p.units == 4
    assert p.net_market == pytest.approx(-4 * cfg.half_rt_market)
    assert p.long_gross == pytest.approx(8.0)


def test_guard_2026():
    with pytest.raises(RuntimeError):
        H.guard(D(2026, 1, 1))


SYN = H.HMKConfig(n_starts=2, refits_discovery=(D(2020, 7, 1),), discovery=(D(2020, 7, 1), D(2020, 12, 31)))


def _syn_eval(tmp_path, effect):
    H.write_synthetic(tmp_path, D(2019, 11, 1), D(2020, 12, 31), effect=effect)
    bars = H.session_bars(MB.load_1m("MNQ", D(2019, 11, 1), D(2021, 1, 1)), SYN)
    wf = H.walk_forward(bars, SYN, SYN.refits_discovery, SYN.discovery[1])
    return H.evaluate(wf["pred"]["1h_H3"], wf["pred"]["1h_U"], SYN, "1h_H3")


def test_planted_structure_is_found(tmp_path):
    r = _syn_eval(tmp_path, 2.0)
    assert r["bss"] > 0 and r["g2_p"] < 0.05 and r["net_ticks_day"] > 0


def test_null_has_no_skill(tmp_path):
    r = _syn_eval(tmp_path, 0.0)
    assert r["g2_p"] > 0.05


def test_rolling_states_rule():
    r = np.r_[np.full(20, 30.0), np.full(20, -30.0)]          # +30 bp x 20 = +6% -> bull; then down
    st, ok = H.rolling_states(r)
    assert not ok[:19].any() and ok[19:].all()
    assert st[19] == 2 and st[-1] == 0
    assert st[30] == 1                                         # mixed window: +30 x 9 - 30 x 11 = -0.6%


def test_random_walk_persistence_is_mechanical():
    """On iid returns the 20-bar rule looks sticky; the shuffle null matches it and non-overlapping blocks lose it."""
    r = np.random.default_rng(1).normal(3, 120, 4000)
    rep = H.chain_report(r, n_null=30)
    assert rep["diag"]["bull"] > 0.7
    assert abs(rep["diag"]["bull"] - rep["null_shuffle_diag_mean"]["bull"]) < 0.05
    assert rep["P_nonoverlap"].loc["bull", "bull"] < 0.4
    assert np.allclose(rep["P"].sum(1), 1)


def test_band_scaled():
    assert H.band_scaled("1d") == pytest.approx(0.05)
    assert H.band_scaled("1h") == pytest.approx(0.05 * np.sqrt(60 / 1380))


def test_band_for_window_matches_daily_rule():
    assert H.band_for_window("1d", 20) == pytest.approx(0.05)
    assert H.band_for_window("1h", 40) == pytest.approx(0.05 * np.sqrt(40 * 60 / (20 * 1380)))


def test_hmm_report_runs_and_is_causal():
    rng = np.random.default_rng(2)
    r = np.r_[rng.normal(4, 30, 1500), rng.normal(-4, 30, 1500), rng.normal(0, 30, 1500)]
    mask = np.ones(len(r), bool)
    rep = H.hmm_report(r, 40, mask, H.HMKConfig(n_starts=2), n_null=2)
    assert np.allclose(rep["P"].sum(1), 1)
    assert rep["state_mean_pct"].is_monotonic_increasing
    st1, _, m = H.hmm_states(r, 40, mask, H.HMKConfig(n_starts=1))
    r2 = r.copy(); r2[3000:] = 0
    x1, ok1 = H.rolling_sum_bp(r, 40); x2, ok2 = H.rolling_sum_bp(r2, 40)
    W = np.ones((len(r), 1))
    a1, _ = H.filter_run(m, np.where(ok1, x1, 0), ok1, W); a2, _ = H.filter_run(m, np.where(ok2, x2, 0), ok2, W)
    assert np.allclose(a1[:3000], a2[:3000])


def test_tier_dependence_on_random_walk(tmp_path):
    """iid returns: the tiers look dependent against a circular shift (shared returns), but no more than the
    shuffled-within-slot reference."""
    H.write_synthetic(tmp_path, D(2019, 11, 1), D(2020, 9, 30), effect=0.0)
    bars = H.session_bars(MB.load_1m("MNQ", D(2019, 11, 1), D(2020, 10, 1)))
    T = H.tiers_from_15m(bars)
    r15 = T["q"].ret_bp.to_numpy(float)
    R = H.tier_returns_from(r15, T)
    assert np.allclose(np.nan_to_num(R["1h"]), np.nan_to_num(bars["1h"].ret_bp.to_numpy(float)))
    a = D(2020, 1, 1)
    masks = {"15m": (pd.Series(T["q"].trade_date).dt.date >= a).to_numpy(),
             "1h": np.array([d >= a for d in T["hour_dates"]]), "1d": np.array([d >= a for d in T["day_dates"]])}
    specs = {"1d": H.TierSpec("1d", 20, "band", 0.05), "1h": H.TierSpec("1h", 40, "band", H.band_for_window("1h", 40)),
             "15m": H.TierSpec("15m", 80, "band", H.band_for_window("15m", 80))}
    real = H.dependence(r15, T, specs, masks)
    rng = np.random.default_rng(0)
    sh = [H.dependence(H.shuffle_within_slot(r15, T["q"].slot.to_numpy(), rng), T, specs, masks)["15m|1h"]["mi"]
          for _ in range(20)]
    cs = H.circular_shift_null(r15, T, specs, masks, 20, rng)["15m|1h"]["mi"]
    assert real["15m|1h"]["mi"] > np.max(cs)                       # 'dependent' by shared returns
    assert np.mean(np.array(sh) >= real["15m|1h"]["mi"]) > 0.05     # but not beyond the shuffled reference
    P = H.cond_tables(real["15m|1d"]["counts"])
    assert np.allclose(P.sum(1), 1)


def test_vol_states_scaling():
    rng = np.random.default_rng(3)
    r = np.r_[rng.normal(0, 10, 2000), rng.normal(0, 40, 2000)]          # volatility quadruples
    st = H.vol_states(r, 20, 0.02)
    assert np.isnan(st.sigma_bp[:39]).all() and np.isfinite(st.sigma_bp[40:]).all()
    assert st.band_pct[3500] > 2 * st.band_pct[1500]                    # band widens with volatility
    a = st.iloc[1000:2000]; b = st.iloc[3000:4000]
    assert abs((a.O == 1).mean() - (b.O == 1).mean()) < 0.15            # flat share roughly stable across regimes
    assert set(st.R.unique()) <= {-1, 0, 1, 2}


def test_decision_frame_is_causal(tmp_path):
    H.write_synthetic(tmp_path, D(2019, 11, 1), D(2020, 3, 31), effect=0.0)
    bars = H.session_bars(MB.load_1m("MNQ", D(2019, 11, 1), D(2020, 4, 1)), tiers=H.HB_TFS)
    V = H.hb_variables(bars)
    F = H.decision_frame(V, D(2020, 2, 1), D(2020, 3, 31))
    for tf in H.HB_TFS:
        nc = pd.to_datetime(F[f"next_close_{tf}"], utc=True)
        assert (nc[nc.notna()] > F.tau[nc.notna()]).all()                  # target bar closes after tau
    assert F.aligned_5m.all()
    assert F.aligned_1d.sum() == F.trade_date.nunique()                  # one aligned row per day (the day's close)
    long, summ = H.hb_tables(F)
    assert len(summ[summ.subset == "all"]) == 8 * (8 + 28)
    pair = long[long.conditioners.str.contains("&")]
    s = pair[[c for c in pair if c.startswith("naive_")]].sum(1).dropna()
    assert np.allclose(s, 1)


def test_seasonal_factor_removes_time_of_day(tmp_path):
    rng = np.random.default_rng(5)
    days = pd.date_range("2020-01-01", periods=120, freq="D")
    k = np.tile(np.arange(10), len(days))
    prof = np.where(np.arange(10) < 3, 3.0, 1.0)                        # first 3 slots 3x more volatile
    r = rng.normal(0, 10, len(k)) * prof[k]
    df = pd.DataFrame({"trade_date": np.repeat(days.date, 10), "k": k, "ret_bp": r})
    s = H.seasonal_factor(df, "1h")
    assert np.isnan(s[:20 * 10]).all()                                  # needs 20 previous days
    late = s[-10:]
    assert late[0] / late[5] == pytest.approx(9.0, rel=0.25)            # variance ratio of the slots
    st = H.vol_states2(df, "1h", 10, 0.02)
    z = st.z.to_numpy()[-500:]
    kk = k[-500:]
    assert np.nanstd(z[kk < 3]) == pytest.approx(np.nanstd(z[kk >= 3]), rel=0.25)   # z comparable across slots


def test_hb_tables2_disjoint_and_states(tmp_path):
    H.write_synthetic(tmp_path, D(2019, 11, 1), D(2020, 4, 30), effect=0.0)
    bars = H.session_bars(MB.load_1m("MNQ", D(2019, 11, 1), D(2020, 5, 1)), tiers=H.HB_TFS)
    V = H.hb_variables2(bars)
    assert set(V["5m"].O.unique()) <= {-1, 0, 1, 2, 3, 4}
    F = H.decision_frame2(V, D(2020, 3, 1), D(2020, 4, 30))
    long, summ = H.hb_tables2(F)
    assert len(summ[summ.subset == "disjoint"]) == 8 * 28
    d = summ[(summ.subset == "disjoint") & (summ.conditioners == "O_15m & O_5m") & (summ.target == "O_5m")]
    a = summ[(summ.subset == "all") & (summ.conditioners == "O_15m & O_5m") & (summ.target == "O_5m")]
    assert d.n.iloc[0] < a.n.iloc[0]                                    # rows where the 5m bar is inside the 15m bar removed
    m = H._disjoint(F, ("O_15m", "O_5m"), "O_5m")
    s15, e15 = pd.to_datetime(F.O_15m_start), pd.to_datetime(F.O_15m_end)
    s5, e5 = pd.to_datetime(F.O_5m_start), pd.to_datetime(F.O_5m_end)
    assert ((e15[m] <= s5[m]) | (e5[m] <= s15[m])).all()


def test_seasonal_factor_robust_to_early_outliers_and_empty_bars():
    rng = np.random.default_rng(6)
    days = pd.date_range("2020-01-01", periods=200, freq="D")
    k = np.tile(np.arange(10), len(days))
    prof = np.where(np.arange(10) < 3, 3.0, 1.0)
    r = rng.normal(0, 10, len(k)) * prof[k]
    r[(k == 7) & (np.arange(len(k)) < 300)] *= 40                       # crash-like moves in a quiet slot, early only
    minutes = np.ones(len(k), int)
    minutes[(k == 9) & (np.arange(len(k)) % 20 == 9)] = 0               # some empty bars
    r[minutes == 0] = 0.0
    df = pd.DataFrame({"trade_date": np.repeat(days.date, 10), "k": k, "ret_bp": r, "minutes": minutes})
    s = H.seasonal_factor(df, "1h")[-10:]
    assert s[0] / s[5] == pytest.approx(9.0, rel=0.3)
    assert s[7] / s[5] == pytest.approx(1.0, rel=0.3)                    # early outliers forgotten after 60 days
    st = H.vol_states2(df, "1h", 10, 0.02)
    assert np.isfinite(st.z.to_numpy()[np.isfinite(st.z.to_numpy())]).all()
    assert (st.O.to_numpy()[minutes == 0] == -1).all()                  # empty bars are not observations


def test_regime_defined_through_recurring_empty_slot():
    """A slot that never trades (e.g. the pre-2021 CME 15:15-15:30 CT halt) must not void the N-bar regime."""
    rng = np.random.default_rng(7)
    days = pd.date_range("2020-01-01", periods=120, freq="D")
    k = np.tile(np.arange(12), len(days))
    r = rng.normal(0, 10, len(k))
    minutes = np.where(k == 9, 0, 5)
    r[minutes == 0] = 0.0
    df = pd.DataFrame({"trade_date": np.repeat(days.date, 12), "k": k, "ret_bp": r, "minutes": minutes})
    st = H.vol_states2(df, "15m", 30, 0.01)
    late = st.iloc[-600:]
    assert (late.R >= 0).mean() == 1.0
    assert (late.O[k[-600:] == 9] == -1).all() and (late.O[k[-600:] != 9] >= 0).all()


def test_flat_runs_and_kstep():
    v = pd.DataFrame({"O": [2, 2, 3, 2, -1, 2, 0], "r_bp": [1, 1, 9, 1, np.nan, 1, -9.0],
                      "level_prev": [1.0] * 7})
    run, start = H.flat_runs(v)
    assert run.tolist() == [1, 2, 0, 1, 2, 3, 0]                       # the empty bar continues the quiet run
    assert start[5] == 3
    assert H.run_bin(np.array([0, 1, 5, 7, 12, 30])).tolist() == [0, 1, 5, 6, 7, 9]
    rng = np.random.default_rng(8)
    st = rng.integers(0, 3, 5000); slot = np.tile(np.arange(10), 500)
    t = H.kstep_tables(st, slot, np.ones(5000, bool), 3, kmax=3)
    assert np.allclose(t.groupby(["k", "from"]).P_direct.sum(), 1)
    d = H.kstep_divergence(t)
    assert (d.KL_direct_vs_markov < 0.01).all()                         # iid states: Markov and direct agree


def test_cross_flatrun_runs(tmp_path):
    H.write_synthetic(tmp_path, D(2019, 11, 1), D(2020, 3, 31), effect=0.0)
    bars = H.session_bars(MB.load_1m("MNQ", D(2019, 11, 1), D(2020, 4, 1)), tiers=H.HB_TFS)
    V = H.hb_variables2(bars)
    x = H.cross_flatrun(V, "5m", "1h", D(2020, 2, 1), D(2020, 3, 31), kmax=2)
    assert set(x.k) == {1, 2} and np.allclose(x.groupby(["k", "run"]).P_direct.sum(), 1)
    m = (pd.to_datetime(V["5m"].trade_date).dt.date >= D(2020, 2, 1)).to_numpy()
    s = H.same_tf_flatrun(V["5m"], m, kmax=2)
    assert np.allclose(s.groupby(["k", "run"]).P_direct.sum(), 1)
