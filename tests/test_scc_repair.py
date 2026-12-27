"""Comprehensive verification suite for SCC-Repair core algorithms, preprocessing, and audits.

Covers:
  1. Exhaustive small-graph Tarjan SCC boundary verification (all 1..3-node directed graphs
     plus self-loops, parallel edges, relabeling invariance, and one-shot generator iterables).
  2. 4,000-node cycle stress tests (iterative Tarjan, iterative DFS, latency benchmark:
     zero RecursionError).
  3. Edge-case & defensive validation (invalid endpoints, non-subset SCC funders, cap_k < 1,
     input-order-invariant capped tie-breaking, NaN/Inf scores, NaN group IDs, and
     Largest-Remainder capacity validation rejecting floors > caps).
  4. Independent brute-force reference check of Propositions 2 and 3, exact minimal tie
     counterexample for integer conservation vs strict |q_j - Q_j| < 1 Hamilton rounding,
     and integer-rounded subgroup oracle upper bound.
  5. Elliptic2 preprocessing regression tests: exact per-candidate Eq. (1) cross-candidate
     background edge retention and graceful empty-external-edge handling.
  6. Dynamic denominator verification for elliptic2_audit_and_replay on a non-Elliptic2 mini-bundle.
  7. IBM end-of-window batch causality, E_induced vs E_core distinction, bitwise
     label-blindness, and DFS conditional vs total empty-collapse tracking.
"""
from __future__ import annotations

import itertools
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from elliptic2_audit_and_replay import run_bundle_audit
from elliptic2_latency_benchmark import guarded_tarjan, iterative_tarjan_entry_count
from elliptic2_preprocess import build_internal_topology, scan_background_senders
from ibm_cycle_repair import (
    assign_labels,
    build_window_features,
    extract_candidates,
    hits_at_k,
    verify_batch_causality_and_label_blindness,
)
from scc_repair import (
    attainable_queue_ceiling,
    dfs_backedge_sources,
    extract_scc_funders,
    largest_remainder_quotas,
    reserved_queue_ceiling,
    reserved_quota_allocation,
    reserved_quota_integer_allocation,
    select_scc_first_capped,
    select_scc_uncapped,
    tarjan_scc_boundary,
    top_q_weights,
)


def _reach_reference_boundary(nodes, edges):
    """Independent O(n^3) Floyd-Warshall reference for Proposition 1 validation."""
    n_list = sorted(set(nodes))
    idx = {v: i for i, v in enumerate(n_list)}
    n = len(n_list)
    reach = np.eye(n, dtype=bool)
    adj = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        if u != v and u in idx and v in idx:
            adj[idx[u], idx[v]] = True
            reach[idx[u], idx[v]] = True
    for k in range(n):
        reach |= np.outer(reach[:, k], reach[k, :])
    ord_in = {n_list[j] for j in range(n) if not np.any(adj[:, j])}
    entry = {n_list[j] for j in range(n) if np.all(reach[j, reach[:, j]])}
    exit_r = {n_list[i] for i in range(n) if np.all(reach[reach[i, :], i])}
    return ord_in, entry, exit_r


def test_exhaustive_small_graphs_relabeling_and_one_shot_generator():
    for n in (1, 2, 3):
        nodes = list(range(n))
        all_pairs = [(u, v) for u in nodes for v in nodes if u != v]
        for mask in itertools.product((0, 1), repeat=len(all_pairs)):
            edges = [e for e, bit in zip(all_pairs, mask) if bit]
            noisy_edges = edges + [(0, 0)] + edges[:1]
            got = tarjan_scc_boundary(nodes, noisy_edges)
            ref = _reach_reference_boundary(nodes, edges)
            assert got == ref
            assert len(got[1]) >= 1 and len(got[2]) >= 1
            assert got[0].issubset(got[1])

    # Regression test: one-shot generator in external_incoming must preserve Prop. 1 nesting
    o_g, f_g, s_g = extract_scc_funders([0, 1], [(0, 1)], {0: iter([9])})
    assert o_g == {9} and f_g == {9} and s_g == {9}

    # Relabeling invariance on cyclic 4-node graph
    nodes = [1, 2, 3, 4]
    edges = [(1, 2), (2, 1), (2, 3), (3, 4), (4, 3)]
    ext = {1: [100], 3: [200]}
    o0, f0, s0 = extract_scc_funders(nodes, edges, ext)
    assert o0 == set() and f0 == {100} and s0 == {100, 200}
    perm = {1: 40, 2: 10, 3: 30, 4: 20}
    o1, f1, s1 = extract_scc_funders(
        [perm[v] for v in nodes],
        [(perm[a], perm[b]) for a, b in edges],
        {perm[k]: v for k, v in ext.items()},
    )
    assert (o0, f0, s0) == (o1, f1, s1)


def test_long_cycle_4000_no_recursion_error():
    n = 4000
    nodes = list(range(n))
    edges = [(i, (i + 1) % n) for i in range(n)]
    ord_in, entry, exit_r = tarjan_scc_boundary(nodes, edges)
    assert ord_in == set() and len(entry) == n and len(exit_r) == n

    dfs_s = dfs_backedge_sources(nodes, edges, seed=42)
    assert len(dfs_s) == 1
    dfs_fix = dfs_backedge_sources(nodes, edges, fixed_order=True)
    assert dfs_fix == {0}

    eu = [a for a, _ in edges]
    ev = [b for _, b in edges]
    no_ord, entry_cnt = iterative_tarjan_entry_count(eu, ev)
    assert no_ord is True and entry_cnt == n
    g_no_ord, g_cnt = guarded_tarjan(eu, ev)
    assert g_no_ord is True and g_cnt == n


def test_defensive_guards_capacity_validation_and_order_invariance():
    with pytest.raises(ValueError):
        tarjan_scc_boundary([1, 2], [(1, 3)], strict_edges=True)
    with pytest.raises(ValueError):
        select_scc_uncapped([9], [1, 2])
    with pytest.raises(ValueError):
        select_scc_first_capped([9], [1, 2], {}, cap_k=1)
    with pytest.raises(ValueError):
        select_scc_first_capped([], [1, 2], {}, cap_k=0)

    # Regression test: Hamilton API must reject initial floor exceeding subgroup capacity
    with pytest.raises(ValueError):
        largest_remainder_quotas([2.0, 0.0], 2, capacities=[1, 1])
    with pytest.raises(ValueError):
        largest_remainder_quotas([1.5, 0.5], 2, capacities=[1, 2])
    with pytest.raises(ValueError):
        largest_remainder_quotas([0.5, 0.5], 1, capacities=[-1, 2])

    # Order invariance under identical seed & frequencies
    a = select_scc_first_capped([], [1, 2, 3], {}, cap_k=2, seed=17)
    b = select_scc_first_capped([], [3, 1, 2], {}, cap_k=2, seed=17)
    assert a == b

    # NaN / Inf score and group guards
    with pytest.raises(ValueError):
        top_q_weights(np.array([0.5, np.nan, 0.2]), q=2)
    with pytest.raises(ValueError):
        reserved_quota_allocation(
            np.array([0.9, 0.5]), np.array([0.8, 0.6]), np.array([np.nan, 1.0]), q=1
        )


def test_hamilton_rounding_tie_bounds_and_prop23_oracle():
    # Minimal tie counterexample: fractional Q_A=Q_B=0.5 at Q=1 -> integer (1, 0), |q_j - Q_j| = 0.5 < 1
    q_min = largest_remainder_quotas([0.5, 0.5], 1, capacities=[1, 1])
    assert q_min.tolist() == [1, 0]
    assert np.all(np.abs(q_min - np.array([0.5, 0.5])) < 1.0)

    # 20 tied candidates (10 in Group A, 10 in Group B), Q=10 -> exact integer split (5, 5)
    base = np.ones(20, dtype=np.float64) * 0.5
    rep = np.linspace(0.1, 0.9, 20)
    groups = np.array([0] * 10 + [1] * 10)
    mask, qmap = reserved_quota_integer_allocation(base, rep, groups, q=10)
    assert int(mask.sum()) == 10
    assert qmap == {0: 5, 1: 5}

    # Random Largest-Remainder invariant check: strict |q_j - Q_j| < 1 AND integer-quota subgroup oracle
    rng = np.random.default_rng(123)
    for trial in range(200):
        n = 60
        # Half heavy ties (fractional tie-sharing matches oracle), half distinct scores (binary selection matches oracle)
        bs = np.round(rng.random(n), 1) if trial < 100 else rng.random(n)
        mod = np.zeros(n, dtype=bool)
        mod[:12] = True
        rs = bs.copy()
        rs[mod] = rng.random(12)
        y = (rng.random(n) < 0.25).astype(float)
        g = rng.integers(0, 5, size=n)
        q = int(rng.integers(1, n))
        bw = top_q_weights(bs, q)
        sel, qm = reserved_quota_integer_allocation(bs, rs, g, q)
        assert int(sel.sum()) == q
        int_oracle = 0.0
        frac_at_int_q = 0.0
        for gid, k_int in qm.items():
            gm = g == gid
            q_frac = float(bw[gm].sum())
            assert abs(k_int - q_frac) < 1.0
            assert int(sel[gm].sum()) == k_int
            int_oracle += attainable_queue_ceiling(bs[gm], y[gm], mod[gm], k_int)
            frac_at_int_q += float(top_q_weights(rs[gm], k_int) @ y[gm])
        # Under proportional tie-sharing, repaired selection at integer quotas never exceeds subgroup oracle
        assert frac_at_int_q <= int_oracle + 1e-8
        # Under distinct baseline scores, deterministic binary selection also satisfies the exact integer-quota oracle
        if trial >= 100:
            assert float(sel @ y) <= int_oracle + 1e-8

    # Independent brute-force check of Proposition 2 on small n (including A_bar = empty & Q > |A_bar| + m)
    for mod_mask in [np.array([True, True, True]), np.array([True, True, False, False])]:
        n = len(mod_mask)
        bs = np.linspace(0.1, 0.9, n)
        y = np.array([1, 0, 1, 1][:n], dtype=float)
        for q in range(0, n + 2):
            u_q = attainable_queue_ceiling(bs, y, mod_mask, q)
            best_tp = 0.0
            for vals in itertools.product((-1.0, 2.0), repeat=int(mod_mask.sum())):
                s_try = bs.copy()
                s_try[mod_mask] = vals
                best_tp = max(best_tp, float(top_q_weights(s_try, q) @ y))
            assert abs(u_q - best_tp) < 1e-9

    # Proposition 3 fractional ceiling & exact conditional gain decomposition across 200 trials
    for trial in range(200):
        n = 80
        bs = np.round(rng.random(n), 1) if trial % 4 == 0 else rng.random(n)
        mod = np.zeros(n, dtype=bool)
        mod[:12] = True
        rs = bs.copy()
        rs[mod] = rng.random(12)
        y = (rng.random(n) < 0.25).astype(float)
        g = rng.integers(0, 4, size=n)
        q = int(rng.integers(1, n + 5))

        bw = top_q_weights(bs, q)
        rw = reserved_quota_allocation(bs, rs, g, q)
        assert float(rw @ y) <= reserved_queue_ceiling(bs, y, mod, g, q) + 1e-8
        for gid in np.unique(g):
            gm = g == gid
            w = rw[gm] - bw[gm]
            d_plus = float(w[w > 0].sum())
            d_minus = float((-w[w < 0]).sum())
            assert abs(d_plus - d_minus) < 1e-8
            dtp = float(w @ y[gm])
            if d_plus > 1e-12:
                yp = float((w[w > 0] * y[gm][w > 0]).sum()) / d_plus
                ym = float(((-w[w < 0]) * y[gm][w < 0]).sum()) / d_plus
                assert abs(dtp - d_plus * (yp - ym)) < 1e-8
            else:
                assert abs(dtp) < 1e-8


def test_preprocess_per_candidate_exclusion_and_empty_background(tmp_path: Path):
    # Two separate candidates: H0={10, 11} (10->11), H1={20, 21} (20<->21)
    pd.DataFrame({"ccId": [1, 2], "ccLabel": ["licit", "suspicious"]}).to_csv(
        tmp_path / "connected_components.csv", index=False
    )
    pd.DataFrame({"ccId": [1, 1, 2, 2], "clId": [10, 11, 20, 21]}).to_csv(
        tmp_path / "nodes.csv", index=False
    )
    pd.DataFrame({"clId1": [10, 20, 21], "clId2": [11, 21, 20]}).to_csv(
        tmp_path / "edges.csv", index=False
    )
    topo = build_internal_topology(tmp_path)

    # Case A: background contains ONLY internal edges -> zero external senders, must NOT crash
    pd.DataFrame({"clId1": [10, 20, 21], "clId2": [11, 21, 20]}).to_csv(
        tmp_path / "background_edges.csv", index=False
    )
    ext_empty = scan_background_senders(tmp_path, topo)
    assert len(ext_empty["sg"]) == 0 and ext_empty["n_cross_candidate_bg"] == 0

    # Case B: cross-candidate edge 11 -> 20 (from H0 into H1) MUST be kept as external sender for H1!
    pd.DataFrame({"clId1": [10, 20, 21, 11, 99], "clId2": [11, 21, 20, 20, 10]}).to_csv(
        tmp_path / "background_edges.csv", index=False
    )
    ext_cross = scan_background_senders(tmp_path, topo)
    assert ext_cross["n_cross_candidate_bg"] == 1
    assert set(ext_cross["sender_clids"].tolist()) == {11, 99}
    # H1 (group 1) receives sender 11 at SCC entry
    s11_idx = int(np.where(ext_cross["sender_clids"] == 11)[0][0])
    m_h1 = (ext_cross["sg"] == 1) & (ext_cross["si"] == s11_idx)
    assert np.any(m_h1) and bool(ext_cross["sSCC"][m_h1][0]) is True


def test_audit_replay_dynamic_denominators_on_mini_bundle(tmp_path: Path, capsys):
    # Mini bundle with N=40, P=20, miss=12, diff_pos=10 (must print /10, NOT hardcoded /8!)
    n = 40
    y = np.zeros(n, dtype=np.int8)
    y[:20] = 1
    miss = np.zeros(n, dtype=bool)
    miss[:12] = True
    diff = np.zeros(n, dtype=bool)
    diff[:10] = True  # 10 distinguishable positives!
    lead = np.zeros(n, dtype=bool)
    lead[:4] = True

    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "reconstructions" / "frozen").mkdir(parents=True)
    (tmp_path / "restore" / "frozen").mkdir(parents=True)

    np.savez(
        tmp_path / "data/incidence.npz",
        group=np.arange(n, dtype=np.int32),
        u=np.arange(n, dtype=np.int32),
        v=np.arange(n, dtype=np.int32),
        sg=np.arange(n, dtype=np.int32),
        si=np.arange(n, dtype=np.int32),
        sORD=~miss,
        sSCC=np.ones(n, dtype=bool),
        snode=np.arange(n, dtype=np.int32),
        sind=np.arange(n, dtype=np.int32),
        src0=miss,
    )
    np.savez(
        tmp_path / "data/replay.npz",
        y=y, cc=np.arange(n, dtype=np.int64), pool=np.ones(n, dtype=bool),
        miss=miss, cyclic=miss, different=diff, lead=lead,
        major=np.arange(n, dtype=np.int32), g=np.arange(n, dtype=np.int32), s=np.arange(n, dtype=np.int32),
    )
    np.savez(tmp_path / "data/ranked.npz", s=np.vstack([lead, np.zeros((4, n), dtype=bool)]))
    te = np.arange(n, dtype=np.int32)
    np.savez(tmp_path / "data/tasks.npz", bk0_te=te, alt0_te=te)

    s0 = np.where(y == 1, 0.8, 0.1)
    s0[miss] = 0.1
    s_rep = np.where(y[miss] == 1, 0.9, 0.1)
    for part in ("bk", "alt"):
        np.savez(
            tmp_path / f"reconstructions/frozen/{part}0.npz",
            te=te, p_Complete=s0, c_Complete=np.float64(0.5),
        )
        np.savez(
            tmp_path / f"restore/frozen/{part}0.npz",
            rows=te[miss], fallback=s_rep, scc=s_rep,
        )

    run_bundle_audit(tmp_path, run_dfs=False)
    out = capsys.readouterr().out
    assert "P=10" in out and "10.0/10" in out
    assert "/8" not in out


def test_ibm_batch_causality_label_blindness_and_dfs_collapse():
    verify_batch_causality_and_label_blindness()

    # Verify bitwise identical candidates and features under all-0, all-1, and shuffled labels
    u = np.array([9, 1, 2, 2, 8, 3, 4], dtype=np.int32)
    v = np.array([1, 2, 1, 3, 3, 4, 3], dtype=np.int32)
    t = np.array([5, 10, 12, 15, 16, 1500, 1505], dtype=np.int32)
    a = np.array([3.0, 2.0, 2.0, 1.0, 4.0, 5.0, 5.0], dtype=np.float64)
    fc = np.zeros(len(u), dtype=np.int16)
    cc = np.zeros(len(u), dtype=np.int16)

    c1 = extract_candidates(u, v, t, a, win_h=24, edge_mode="induced")
    f1 = build_window_features(c1, u, v, t, a, fc, cc, n_accts=12, n_dfs=5)

    y_zero = np.zeros(len(u), dtype=np.int8)
    y_one = np.ones(len(u), dtype=np.int8)
    y_shuf = np.array([0, 1, 0, 1, 0, 0, 1], dtype=np.int8)
    assert assign_labels(c1, y_zero).sum() == 0
    assert assign_labels(c1, y_one).sum() == len(c1)

    c2 = extract_candidates(u, v, t, a, win_h=24, edge_mode="induced")
    f2 = build_window_features(c2, u, v, t, a, fc, cc, n_accts=12, n_dfs=5)
    assert np.array_equal(f1["X_int"], f2["X_int"])
    assert np.array_equal(f1["X_scc"], f2["X_scc"])
    assert np.array_equal(f1["X_all"], f2["X_all"])
    assert np.array_equal(f1["X_dfs"], f2["X_dfs"])
    assert len(assign_labels(c2, y_shuf)) == len(c1)

    # Verify DFS total empty vs additional collapse on candidate with empty F_scc and nonempty F_all
    u2 = np.array([1, 2, 2, 9], dtype=np.int32)
    v2 = np.array([2, 1, 3, 3], dtype=np.int32)  # cycle 1<->2 -> 3, external 9->3 only (F_scc=empty, F_all={9})
    t2 = np.array([10, 11, 12, 13], dtype=np.int32)
    a2 = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    z2 = np.zeros(4, dtype=np.int16)
    c_no_scc = extract_candidates(u2, v2, t2, a2, win_h=24, edge_mode="induced")
    f_no_scc = build_window_features(c_no_scc, u2, v2, t2, a2, z2, z2, n_accts=12, n_dfs=5)
    assert f_no_scc["dfs_stats"]["has_scc"] == 0
    assert f_no_scc["dfs_stats"]["run_emp_mean"] == 0.0        # additional collapse on nonempty F_scc
    assert f_no_scc["dfs_stats"]["run_emp_tot_mean"] == 1.0    # total DFS empty rate = 1/1

    # Verify label-free Hits@k helper
    assert hits_at_k(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1]), k=2) == 1.0
