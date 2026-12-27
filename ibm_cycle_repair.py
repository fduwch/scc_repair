"""Reproduce Table 11: Label-blind, end-of-window batch cyclic boundary audit on IBM HI-Small.

Reads ONLY HI-Small_Trans.csv (never HI-Small_Patterns.txt) over the 10 active ledger days
(September 1--10, 2022; calendar Days 1--10, 0-indexed day in [0, 9], excluding the post-day-10
simulator tail-off where background traffic halts).

Design & integrity guarantees:
  1. End-of-window batch auditing: Inside disjoint 24h or 48h blocks b with window close
     T_end(b) = (b + 1) * win_m - 1, candidate extraction and all expanding behavioral sender
     features share the exact same decision timestamp t <= T_end(b). Future windows (> T_end(b))
     cannot affect any candidate or feature in block b.
  2. Physical label-blind separation: ``extract_candidates`` and ``build_window_features`` do
     not accept any label array; ``assign_labels`` maps labels strictly post-extraction.
  3. Formal internal edge-set comparison: Primary results use the induced subgraph edge set
     E_induced = {(u, v) in E_b : u, v in V}, alongside a sensitivity check against the
     core-outgoing edge set E_core = {(u, v) in E_b : u in C, v in V}.
  4. Complete evaluation matrix: Reports 24h/48h x {Strict Chronological, Block-Grouped 5-Fold CV}
     x {HistGBDT, RandomForest}, retrospective Hits@P and label-free top-10% Hits@10%,
     amount-free (retaining currency/format counts) sensitivity, iterative DFS instability
     (reporting both additional collapse on nonempty F(H) and total empty rate), and
     forward zero-retraining frozen intervention on models trained on ordinary + empty-cyclic streams.
  5. Supports ``--smoke`` mode to run end-to-end on synthetic data without downloading IBM CSVs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
import time
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

from scc_repair import dfs_backedge_sources


def cum_unique(arr: np.ndarray) -> np.ndarray:
    seen: Set[int] = set()
    out = np.empty(len(arr), dtype=np.int32)
    c = 0
    for i, x in enumerate(arr.tolist()):
        if x not in seen:
            seen.add(x)
            c += 1
        out[i] = c
    return out


def safe_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(y_true) == 0 or int(y_true.sum()) == 0 or int(y_true.sum()) == len(y_true):
        return float("nan")
    return float(average_precision_score(y_true, scores))


def f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(y_true) == 0 or int(y_true.sum()) == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if len(thr) == 0:
        return 0.5
    f1 = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def hits_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(y_true) == 0 or k <= 0:
        return 0.0
    k_eff = min(int(k), len(y_true))
    order = np.argsort(-scores, kind="mergesort")
    thr = scores[order[k_eff - 1]]
    above = scores > thr
    eq = scores == thr
    rem = k_eff - int(above.sum())
    w = np.zeros(len(y_true), dtype=np.float64)
    w[above] = 1.0
    w[eq] = rem / int(eq.sum())
    return float(w @ y_true)


def build_causal_profiles(
    u_id: np.ndarray,
    v_id: np.ndarray,
    tm: np.ndarray,
    am: np.ndarray,
    fmt_code: np.ndarray,
    cur_code: np.ndarray,
    need_mask: np.ndarray,
):
    """Build monotonic expanding account history profiles. Requires tm sorted non-decreasing."""
    if len(tm) > 1 and np.any(tm[1:] < tm[:-1]):
        raise ValueError("Transaction timestamps tm must be sorted non-decreasing")

    om = need_mask[u_id]
    ou, ov, ot, oa, ofmt, ocur = u_id[om], v_id[om], tm[om], am[om], fmt_code[om], cur_code[om]
    oo = np.argsort(ou, kind="mergesort")
    ou, ov, ot, oa, ofmt, ocur = ou[oo], ov[oo], ot[oo], oa[oo], ofmt[oo], ocur[oo]
    uo, ost, ocnt = np.unique(ou, return_index=True, return_counts=True)
    out_prof = {}
    for a, st, cnt in zip(uo.tolist(), ost.tolist(), ocnt.tolist()):
        ts = ot[st:st + cnt]
        ams = oa[st:st + cnt]
        out_prof[a] = (
            ts,
            np.cumsum(ams),
            np.cumsum(ams * ams),
            np.maximum.accumulate(ams),
            cum_unique(ov[st:st + cnt]),
            cum_unique(ofmt[st:st + cnt]),
            cum_unique(ocur[st:st + cnt]),
        )

    im = need_mask[v_id]
    iv, iu, it, ia = v_id[im], u_id[im], tm[im], am[im]
    io = np.argsort(iv, kind="mergesort")
    iv, iu, it, ia = iv[io], iu[io], it[io], ia[io]
    ui, ist, icnt = np.unique(iv, return_index=True, return_counts=True)
    in_prof = {}
    for a, st, cnt in zip(ui.tolist(), ist.tolist(), icnt.tolist()):
        ts = it[st:st + cnt]
        ams = ia[st:st + cnt]
        in_prof[a] = (ts, np.cumsum(ams), cum_unique(iu[st:st + cnt]))
    return out_prof, in_prof


def acct_vec_at(a: int, t_cut: int, out_prof: dict, in_prof: dict) -> np.ndarray:
    """11-dim expanding behavioral vector strictly over transactions with timestamp <= t_cut.

    Indices [1, 2, 3, 4, 9] use log1p(Amount Paid); [0, 5, 6, 7, 8, 10] are currency-agnostic.
    """
    vec = np.zeros(11, dtype=np.float64)
    if a in out_prof:
        ts, csa, csa2, cma, cuv, cuf, cuc = out_prof[a]
        k = int(np.searchsorted(ts, t_cut, side="right"))
        if k > 0:
            assert ts[k - 1] <= t_cut, "Causality violation: future outgoing transfer read"
            mu = csa[k - 1] / k
            var = max(0.0, csa2[k - 1] / k - mu * mu)
            vec[0] = np.log1p(k)
            vec[1] = csa[k - 1]
            vec[2] = mu
            vec[3] = np.sqrt(var)
            vec[4] = cma[k - 1]
            vec[5] = np.log1p(cuv[k - 1])
            vec[6] = cuf[k - 1]
            vec[7] = cuc[k - 1]
    if a in in_prof:
        ts, csa, cuu = in_prof[a]
        k = int(np.searchsorted(ts, t_cut, side="right"))
        if k > 0:
            assert ts[k - 1] <= t_cut, "Causality violation: future incoming transfer read"
            vec[8] = np.log1p(k)
            vec[9] = csa[k - 1] / k
            vec[10] = np.log1p(cuu[k - 1])
    return vec


# Column indices for currency-agnostic (no-amount) sensitivity check:
# Internal features (9 dims): [0..4] structural/time, [5..8] amount moments -> keep [0..4]
# Sender features (34 dims): 3x11 moments (mean/std/max) + log1p(|S|)
# Keep non-amount dims [0, 5, 6, 7, 8, 10] in each 11-dim block + dim 33.
INT_NOAMT_COLS = [0, 1, 2, 3, 4]
SND_NOAMT_COLS = (
    [0, 5, 6, 7, 8, 10]
    + [11 + j for j in (0, 5, 6, 7, 8, 10)]
    + [22 + j for j in (0, 5, 6, 7, 8, 10)]
    + [33]
)


def extract_candidates(
    u_id: np.ndarray,
    v_id: np.ndarray,
    tm: np.ndarray,
    am: np.ndarray,
    win_h: int,
    *,
    edge_mode: str = "induced",
) -> List[dict]:
    """Strictly label-blind candidate extraction inside disjoint end-of-window blocks.

    Accepts NO label array. Extracts all non-trivial SCCs (2 <= |C| <= 20) plus same-window
    1-hop non-returning downstream out-neighbors.

    edge_mode:
      - ``"induced"`` (primary): E_induced = {(u, v) in E_b : u in V and v in V}
      - ``"core"`` (sensitivity): E_core = {(u, v) in E_b : u in C and v in V}
    """
    if edge_mode not in ("induced", "core"):
        raise ValueError(f"Unsupported edge_mode: {edge_mode}")
    if len(tm) == 0:
        return []
    if len(tm) > 1 and np.any(tm[1:] < tm[:-1]):
        raise ValueError("Transaction timestamps tm must be sorted non-decreasing")

    win_m = win_h * 60
    blocks = tm // win_m
    n_blk = int(blocks.max()) + 1
    cands: List[dict] = []

    for b in range(n_blk):
        b_idx = np.flatnonzero(blocks == b)
        if len(b_idx) == 0:
            continue
        t_end = (b + 1) * win_m - 1
        eu, ev, et, ea = u_id[b_idx], v_id[b_idx], tm[b_idx], am[b_idx]
        adj_set: Dict[int, Set[int]] = defaultdict(set)
        edge_rows: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        nodes: Set[int] = set()
        for row_i, a, c_n in zip(b_idx.tolist(), eu.tolist(), ev.tolist()):
            adj_set[a].add(c_n)
            edge_rows[(a, c_n)].append(row_i)
            nodes.add(a)
            nodes.add(c_n)
        adj_u = {x: sorted(nbrs) for x, nbrs in adj_set.items()}

        # Iterative Tarjan SCC
        index: Dict[int, int] = {}
        low: Dict[int, int] = {}
        on_s: Set[int] = set()
        st: List[int] = []
        ic = 0
        sccs: List[List[int]] = []
        for s in sorted(nodes):
            if s in index:
                continue
            call: List[Tuple[int, int]] = [(s, 0)]
            index[s] = low[s] = ic
            ic += 1
            st.append(s)
            on_s.add(s)
            while call:
                x, ptr = call[-1]
                nbrs = adj_u.get(x, ())
                if ptr < len(nbrs):
                    call[-1] = (x, ptr + 1)
                    nxt = nbrs[ptr]
                    if nxt not in index:
                        index[nxt] = low[nxt] = ic
                        ic += 1
                        st.append(nxt)
                        on_s.add(nxt)
                        call.append((nxt, 0))
                    elif nxt in on_s and index[nxt] < low[x]:
                        low[x] = index[nxt]
                else:
                    call.pop()
                    if call:
                        px = call[-1][0]
                        if low[x] < low[px]:
                            low[px] = low[x]
                    if low[x] == index[x]:
                        comp: List[int] = []
                        while True:
                            w = st.pop()
                            on_s.remove(w)
                            comp.append(w)
                            if w == x:
                                break
                        if len(comp) >= 2:
                            sccs.append(sorted(comp))

        for comp in sccs:
            if len(comp) > 20:
                continue
            cset = set(comp)
            down: Set[int] = set()
            for x in comp:
                for nxt in adj_u.get(x, ()):
                    if nxt not in cset and not any(nn in cset for nn in adj_u.get(nxt, ())):
                        down.add(nxt)
            vset = cset | down
            src_iter = sorted(vset) if edge_mode == "induced" else comp
            edges: List[Tuple[int, int]] = []
            e_idx_list: List[int] = []
            for a in src_iter:
                for bn in adj_u.get(a, ()):
                    if bn in vset:
                        edges.append((a, bn))
                        e_idx_list.extend(edge_rows[(a, bn)])
            e_idx = np.asarray(e_idx_list, dtype=np.int64)
            ts = tm[e_idx]
            amts = am[e_idx]
            cands.append({
                "blk": b,
                "t_end": t_end,
                "t_min": int(ts.min()),
                "t_max": int(ts.max()),
                "entry": cset,
                "verts": vset,
                "edges": edges,
                "edge_idx": e_idx,
                "int_f": [
                    float(len(cset)),
                    float(len(down)),
                    float(len(vset)),
                    float(len(e_idx)),
                    float(np.log1p(int(ts.max()) - int(ts.min()))),
                    float(np.mean(amts)),
                    float(np.std(amts)),
                    float(np.max(amts)),
                    float(np.sum(amts)),
                ],
            })
    return cands


def assign_labels(cands: List[dict], ye: np.ndarray) -> np.ndarray:
    """Assign binary labels strictly post-extraction from candidate internal edge indices."""
    return np.array([int(np.any(ye[c["edge_idx"]] == 1)) for c in cands], dtype=np.int32)


def extract_ordinary_training_subgraphs(
    u_id: np.ndarray,
    v_id: np.ndarray,
    tm: np.ndarray,
    am: np.ndarray,
    win_h: int,
    max_blk: int,
    *,
    max_per_block: int = 1200,
    seed: int = 2026,
) -> List[dict]:
    """Extract label-blind ordinary-source weakly connected components (2 <= |V| <= 20) for frozen-repair training.

    A component enters this cohort whenever it contains at least one zero-in-degree vertex in
    the current window; downstream cycles may still exist inside a component (tracked separately
    in diagnostics via Tarjan SCC). Because these are full weakly connected components within
    window b, any external incoming senders must come from earlier windows (< b).
    """
    win_m = win_h * 60
    blocks = tm // win_m
    rng = np.random.default_rng(seed)
    out: List[dict] = []

    for b in range(max_blk + 1):
        b_idx = np.flatnonzero(blocks == b)
        if len(b_idx) == 0:
            continue
        t_end = (b + 1) * win_m - 1
        eu, ev = u_id[b_idx], v_id[b_idx]
        undir: Dict[int, List[int]] = defaultdict(list)
        adj_set: Dict[int, Set[int]] = defaultdict(set)
        edge_rows: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        nodes: Set[int] = set()
        for row_i, a, c_n in zip(b_idx.tolist(), eu.tolist(), ev.tolist()):
            adj_set[a].add(c_n)
            undir[a].append(c_n)
            undir[c_n].append(a)
            edge_rows[(a, c_n)].append(row_i)
            nodes.add(a)
            nodes.add(c_n)

        visited: Set[int] = set()
        blk_cands: List[dict] = []
        for s in sorted(nodes):
            if s in visited:
                continue
            comp: List[int] = []
            q = [s]
            visited.add(s)
            while q:
                x = q.pop()
                comp.append(x)
                for nxt in undir.get(x, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            if not (2 <= len(comp) <= 20):
                continue
            vset = set(comp)
            in_deg = {x: 0 for x in comp}
            e_idx_list: List[int] = []
            for a in comp:
                for bn in adj_set.get(a, ()):
                    if bn in vset:
                        in_deg[bn] += 1
                        e_idx_list.extend(edge_rows[(a, bn)])
            ord_src = {x for x, d in in_deg.items() if d == 0}
            if not ord_src or not e_idx_list:
                continue
            # Check strict acyclicity via Kahn topological peel for diagnostic reporting
            deg_tmp = dict(in_deg)
            q_k = [x for x, d in deg_tmp.items() if d == 0]
            peeled = 0
            while q_k:
                cur_x = q_k.pop()
                peeled += 1
                for bn in adj_set.get(cur_x, ()):
                    if bn in vset:
                        deg_tmp[bn] -= 1
                        if deg_tmp[bn] == 0:
                            q_k.append(bn)
            is_strict_dag = (peeled == len(comp))
            e_idx = np.asarray(e_idx_list, dtype=np.int64)
            ts = tm[e_idx]
            amts = am[e_idx]
            blk_cands.append({
                "blk": b,
                "t_end": t_end,
                "entry": ord_src,
                "verts": vset,
                "edge_idx": e_idx,
                "is_strict_dag": is_strict_dag,
                "int_f": [
                    float(len(ord_src)),
                    float(len(vset) - len(ord_src)),
                    float(len(vset)),
                    float(len(e_idx)),
                    float(np.log1p(int(ts.max()) - int(ts.min()))),
                    float(np.mean(amts)),
                    float(np.std(amts)),
                    float(np.max(amts)),
                    float(np.sum(amts)),
                ],
            })
        if len(blk_cands) > max_per_block:
            pick = np.sort(rng.choice(len(blk_cands), size=max_per_block, replace=False))
            blk_cands = [blk_cands[i] for i in pick.tolist()]
        out.extend(blk_cands)
    return out


def build_window_features(
    cands: List[dict],
    u_id: np.ndarray,
    v_id: np.ndarray,
    tm: np.ndarray,
    am: np.ndarray,
    fmt_code: np.ndarray,
    cur_code: np.ndarray,
    n_accts: int,
    *,
    n_dfs: int = 20,
    compute_dfs: bool = True,
) -> dict:
    """Compute strictly label-blind end-of-window sender sets and 34-dim expanding features (t <= T_end)."""
    n_cands = len(cands)
    if n_cands == 0:
        raise ValueError("Cannot build features for empty candidate list")

    need_v = np.zeros(n_accts, dtype=bool)
    for c_idx, c in enumerate(cands):
        for x in c["verts"]:
            need_v[x] = True
    in_m = need_v[v_id]
    iv, iu, it = v_id[in_m], u_id[in_m], tm[in_m]
    vo = np.argsort(iv, kind="mergesort")
    iv, iu, it = iv[vo], iu[vo], it[vo]
    uv, vst, vcnt = np.unique(iv, return_index=True, return_counts=True)
    v_in = {int(v): (iu[st:st + cnt], it[st:st + cnt]) for v, st, cnt in zip(uv, vst, vcnt)}

    need_s = np.zeros(n_accts, dtype=bool)
    dfs_v_var = dfs_s_var = dfs_any_emp = dfs_all_emp = dfs_fix_emp = 0
    dfs_run_emp = np.zeros(n_dfs, dtype=np.int32)
    dfs_run_emp_tot = np.zeros(n_dfs, dtype=np.int32)
    dfs_fix_emp_tot = 0
    dfs_run_jacc = np.zeros(n_dfs, dtype=np.float64)
    has_scc_cnt = 0

    for c_idx, c in enumerate(cands):
        t_cut = c["t_end"]
        vset = c["verts"]
        eset = c["entry"]
        fscc: Set[int] = set()
        fall: Set[int] = set()
        n_ext: Dict[int, Set[int]] = {}
        for x in vset:
            if x not in v_in:
                continue
            su, stt = v_in[x]
            pos = int(np.searchsorted(stt, t_cut, side="right"))
            if pos == 0:
                continue
            assert stt[pos - 1] <= t_cut, "End-of-window causality violation on external senders"
            ext = {int(s) for s in np.unique(su[:pos]).tolist() if int(s) not in vset}
            if ext:
                n_ext[x] = ext
                fall.update(ext)
                if x in eset:
                    fscc.update(ext)
        c["F_scc"] = fscc
        c["F_all"] = fall
        for s in fall:
            need_s[s] = True

        if compute_dfs:
            vlist = sorted(vset)
            # Fixed ascending-ID DFS
            fv = dfs_backedge_sources(vlist, c["edges"], fixed_order=True)
            fs_fix = {s for x in fv for s in n_ext.get(x, ())}
            if len(fs_fix) == 0:
                dfs_fix_emp_tot += 1
                if len(fscc) > 0:
                    dfs_fix_emp += 1

            v_sets, s_sets, draws = set(), set(), []
            c_emp = 0
            if len(fscc) > 0:
                has_scc_cnt += 1
            for r in range(n_dfs):
                dv = dfs_backedge_sources(vlist, c["edges"], seed=2026_000 + r * 100_000 + c_idx)
                ds = {s for x in dv for s in n_ext.get(x, ())}
                v_sets.add(frozenset(dv))
                s_sets.add(frozenset(ds))
                draws.append(ds)
                if len(ds) == 0:
                    dfs_run_emp_tot[r] += 1
                    if len(fscc) > 0:
                        c_emp += 1
                        dfs_run_emp[r] += 1
                union_sz = len(ds | fscc)
                dfs_run_jacc[r] += (len(ds & fscc) / union_sz) if union_sz > 0 else 1.0
            dfs_v_var += int(len(v_sets) > 1)
            dfs_s_var += int(len(s_sets) > 1)
            dfs_any_emp += int(c_emp > 0)
            dfs_all_emp += int(len(fscc) > 0 and c_emp == n_dfs)
            c["F_dfs"] = draws

    out_p, in_p = build_causal_profiles(u_id, v_id, tm, am, fmt_code, cur_code, need_s)
    vc: Dict[Tuple[int, int], np.ndarray] = {}

    def agg(ss: Set[int], t_cut: int) -> np.ndarray:
        out = np.zeros(34, dtype=np.float64)
        if not ss:
            return out
        rows = []
        for a in sorted(ss):
            k = (a, t_cut)
            if k not in vc:
                vc[k] = acct_vec_at(a, t_cut, out_p, in_p)
            rows.append(vc[k])
        mat = np.vstack(rows)
        out[:11] = mat.mean(0)
        out[11:22] = mat.std(0)
        out[22:33] = mat.max(0)
        out[33] = np.log1p(len(ss))
        return out

    X_int = np.array([c["int_f"] for c in cands], dtype=np.float64)
    X_scc = np.vstack([agg(c["F_scc"], c["t_end"]) for c in cands])
    X_all = np.vstack([agg(c["F_all"], c["t_end"]) for c in cands])
    X_dfs = (
        np.array([[agg(c["F_dfs"][d], c["t_end"]) for c in cands] for d in range(n_dfs)])
        if compute_dfs
        else None
    )
    dfs_stats = dict(
        v_var=dfs_v_var,
        s_var=dfs_s_var,
        has_scc=has_scc_cnt,
        run_emp_mean=float(dfs_run_emp.mean()),
        run_emp_sd=float(dfs_run_emp.std(ddof=1)) if n_dfs > 1 else 0.0,
        run_emp_tot_mean=float(dfs_run_emp_tot.mean()),
        run_emp_tot_sd=float(dfs_run_emp_tot.std(ddof=1)) if n_dfs > 1 else 0.0,
        any_emp=dfs_any_emp,
        all_emp=dfs_all_emp,
        fix_emp=dfs_fix_emp,
        fix_emp_tot=dfs_fix_emp_tot,
        mean_jacc=float(dfs_run_jacc.mean() / n_cands),
    )
    return dict(X_int=X_int, X_scc=X_scc, X_all=X_all, X_dfs=X_dfs, dfs_stats=dfs_stats)


def window_matched_shuffle(X_snd: np.ndarray, blks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute sender feature vectors strictly within identical window blocks."""
    out = X_snd.copy()
    for b in np.unique(blks):
        idx = np.flatnonzero(blks == b)
        if len(idx) > 1:
            out[idx] = X_snd[rng.permutation(idx)]
    return out


def verify_batch_causality_and_label_blindness() -> None:
    """Unit test proving: (1) t > T_end(b) cannot alter block b; (2) labels cannot alter candidates or X."""
    u = np.array([8, 1, 2, 1, 1, 3, 3], dtype=np.int32)
    v = np.array([1, 2, 1, 3, 4, 4, 1], dtype=np.int32)
    t = np.array([9, 10, 11, 12, 12, 12, 1441], dtype=np.int32)  # last edge is in block 1 (> T_end(0)=1439)
    a = np.array([5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 999.0], dtype=np.float64)
    f = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int16)
    c = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int16)

    c_full = extract_candidates(u, v, t, a, win_h=24, edge_mode="induced")
    c_prefix = extract_candidates(u[:-1], v[:-1], t[:-1], a[:-1], win_h=24, edge_mode="induced")
    assert len(c_full) == len(c_prefix) == 1
    assert c_full[0]["verts"] == c_prefix[0]["verts"] == {1, 2, 3, 4}
    assert c_full[0]["edges"] == c_prefix[0]["edges"]

    feat_full = build_window_features(c_full, u, v, t, a, f, c, n_accts=10, n_dfs=4)
    feat_pref = build_window_features(c_prefix, u[:-1], v[:-1], t[:-1], a[:-1], f[:-1], c[:-1], n_accts=10, n_dfs=4)
    assert np.array_equal(feat_full["X_int"], feat_pref["X_int"])
    assert np.array_equal(feat_full["X_scc"], feat_pref["X_scc"])
    assert np.array_equal(feat_full["X_all"], feat_pref["X_all"])

    # Verify E_induced vs E_core distinction on downstream edge 3->4 (index 5)
    y_edge = np.array([0, 0, 0, 0, 0, 1, 0], dtype=np.int8)
    c_core = extract_candidates(u[:-1], v[:-1], t[:-1], a[:-1], win_h=24, edge_mode="core")
    assert assign_labels(c_prefix, y_edge)[0] == 1, "E_induced must include downstream edge 3->4"
    assert assign_labels(c_core, y_edge)[0] == 0, "E_core excludes downstream edge 3->4"


def _eval_split(
    name: str,
    X_int: np.ndarray,
    X_scc: np.ndarray,
    X_all: np.ndarray,
    X_dfs: np.ndarray | None,
    y: np.ndarray,
    blk: np.ndarray,
    diff: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    mk,
    *,
    no_amount: bool = False,
    run_dfs_and_shuffle: bool = True,
) -> dict:
    xi = X_int[:, INT_NOAMT_COLS] if no_amount else X_int
    xs = X_scc[:, SND_NOAMT_COLS] if no_amount else X_scc
    xa = X_all[:, SND_NOAMT_COLS] if no_amount else X_all
    xd_all = (X_dfs[:, :, SND_NOAMT_COLS] if no_amount else X_dfs) if (run_dfs_and_shuffle and X_dfs is not None) else None
    xz = np.zeros_like(xs)
    p_te = int(y[te].sum())
    n_te = int(te.sum()) if te.dtype == bool else len(te)
    k10 = max(1, int(round(0.10 * n_te)))
    dm = diff[te]

    # 1. Empty (internal only)
    c_e = mk(); c_e.fit(xi[tr], y[tr])
    t_e = f1_threshold(y[va], c_e.predict_proba(xi[va])[:, 1])
    p_e = c_e.predict_proba(xi[te])[:, 1]

    # 2. All senders
    Xa = np.hstack([xi, xa])
    c_a = mk(); c_a.fit(Xa[tr], y[tr])
    t_a = f1_threshold(y[va], c_a.predict_proba(Xa[va])[:, 1])
    p_a = c_a.predict_proba(Xa[te])[:, 1]

    # 3. SCC-Repair
    Xs = np.hstack([xi, xs])
    c_s = mk(); c_s.fit(Xs[tr], y[tr])
    t_s = f1_threshold(y[va], c_s.predict_proba(Xs[va])[:, 1])
    p_s = c_s.predict_proba(Xs[te])[:, 1]

    # 4. Frozen empty
    p_fz = c_s.predict_proba(np.hstack([xi[te], xz[te]]))[:, 1]

    res = {}
    for tag, pr, thr in [
        ("Empty (internal only)", p_e, t_e),
        ("Frozen empty", p_fz, t_s),
        ("All senders S(V)", p_a, t_a),
        ("SCC-Repair F(H)", p_s, t_s),
    ]:
        tp = float(((pr >= thr) & (y[te] == 1)).sum())
        fp = float(((pr >= thr) & (y[te] == 0)).sum())
        res[tag] = (
            safe_ap(y[te], pr), safe_ap(y[te][dm], pr[dm]), tp, fp,
            hits_at_k(y[te], pr, p_te), hits_at_k(y[te], pr, k10),
        )

    if run_dfs_and_shuffle and xd_all is not None:
        rng_sh = np.random.default_rng(77)
        sh_ap, sh_dap, sh_tp, sh_fp, sh_hq, sh_h10 = [], [], [], [], [], []
        for _ in range(50):
            xsh = window_matched_shuffle(xs[te], blk[te], rng_sh)
            psh = c_s.predict_proba(np.hstack([xi[te], xsh]))[:, 1]
            sh_ap.append(safe_ap(y[te], psh))
            sh_dap.append(safe_ap(y[te][dm], psh[dm]))
            sh_tp.append(int(((psh >= t_s) & (y[te] == 1)).sum()))
            sh_fp.append(int(((psh >= t_s) & (y[te] == 0)).sum()))
            sh_hq.append(hits_at_k(y[te], psh, p_te))
            sh_h10.append(hits_at_k(y[te], psh, k10))

        dfs_ap, dfs_dap, dfs_tp, dfs_fp, dfs_hq, dfs_h10 = [], [], [], [], [], []
        for d in range(xd_all.shape[0]):
            Xd = np.hstack([xi, xd_all[d]])
            cd = mk(); cd.fit(Xd[tr], y[tr])
            td = f1_threshold(y[va], cd.predict_proba(Xd[va])[:, 1])
            pd_ = cd.predict_proba(Xd[te])[:, 1]
            dfs_ap.append(safe_ap(y[te], pd_))
            dfs_dap.append(safe_ap(y[te][dm], pd_[dm]))
            dfs_tp.append(int(((pd_ >= td) & (y[te] == 1)).sum()))
            dfs_fp.append(int(((pd_ >= td) & (y[te] == 0)).sum()))
            dfs_hq.append(hits_at_k(y[te], pd_, p_te))
            dfs_h10.append(hits_at_k(y[te], pd_, k10))

        res["DFS break (20 orders)"] = (
            float(np.nanmean(dfs_ap)), float(np.nanmean(dfs_dap)),
            float(np.mean(dfs_tp)), float(np.mean(dfs_fp)),
            float(np.mean(dfs_hq)), float(np.mean(dfs_h10)),
        )
        res["Shuffled (50 draws)"] = (
            float(np.nanmean(sh_ap)), float(np.nanmean(sh_dap)),
            float(np.mean(sh_tp)), float(np.mean(sh_fp)),
            float(np.mean(sh_hq)), float(np.mean(sh_h10)),
        )
    res["_k10"] = k10
    return res


def _eval_block_grouped_cv(
    X_int: np.ndarray,
    X_scc: np.ndarray,
    X_all: np.ndarray,
    X_dfs: np.ndarray | None,
    y: np.ndarray,
    blk: np.ndarray,
    diff: np.ndarray,
    mk,
    *,
    no_amount: bool = False,
    run_dfs_and_shuffle: bool = True,
) -> dict:
    """Disjoint window-block grouped 5-fold CV (chronological latest training block as val)."""
    xi = X_int[:, INT_NOAMT_COLS] if no_amount else X_int
    xs = X_scc[:, SND_NOAMT_COLS] if no_amount else X_scc
    xa = X_all[:, SND_NOAMT_COLS] if no_amount else X_all
    xd_all = (X_dfs[:, :, SND_NOAMT_COLS] if no_amount else X_dfs) if (run_dfs_and_shuffle and X_dfs is not None) else None
    xz = np.zeros_like(xs)
    n_cands = len(y)
    n_dfs = xd_all.shape[0] if xd_all is not None else 0
    n_splits = min(5, len(np.unique(blk)))
    gkf = GroupKFold(n_splits=n_splits)

    pe_o, pa_o, ps_o, pfz_o = np.zeros(n_cands), np.zeros(n_cands), np.zeros(n_cands), np.zeros(n_cands)
    pdfs_o = np.zeros((n_dfs, n_cands)) if n_dfs > 0 else None
    psh_o = np.zeros((50, n_cands)) if run_dfs_and_shuffle else None
    tp_e = fp_e = tp_a = fp_a = tp_s = fp_s = tp_fz = fp_fz = 0.0
    tp_d = np.zeros(n_dfs); fp_d = np.zeros(n_dfs)
    tp_sh = np.zeros(50); fp_sh = np.zeros(50)
    rng_sh = np.random.default_rng(77)

    Xa = np.hstack([xi, xa])
    Xs = np.hstack([xi, xs])
    val_fallback_count = 0

    for tr_i, te_i in gkf.split(xi, y, groups=blk):
        tr_blks = np.sort(np.unique(blk[tr_i]))
        va_blk = tr_blks[-1]
        for b_cand in tr_blks[::-1]:
            if int(y[tr_i[blk[tr_i] == b_cand]].sum()) > 0:
                va_blk = b_cand
                break
        va_i = tr_i[blk[tr_i] == va_blk]
        tri = tr_i[blk[tr_i] != va_blk]
        if len(tri) == 0 or int(y[tri].sum()) == 0 or int(y[tri].sum()) == len(tri):
            val_fallback_count += 1
            tri, va_i = tr_i, tr_i

        for Xmat, oof_arr, mode in [(xi, pe_o, "e"), (Xa, pa_o, "a"), (Xs, ps_o, "s")]:
            clf = mk(); clf.fit(Xmat[tri], y[tri])
            thr = f1_threshold(y[va_i], clf.predict_proba(Xmat[va_i])[:, 1])
            pr = clf.predict_proba(Xmat[te_i])[:, 1]
            oof_arr[te_i] = pr
            tp_v = float(((pr >= thr) & (y[te_i] == 1)).sum())
            fp_v = float(((pr >= thr) & (y[te_i] == 0)).sum())
            if mode == "e":
                tp_e += tp_v; fp_e += fp_v
            elif mode == "a":
                tp_a += tp_v; fp_a += fp_v
            else:
                tp_s += tp_v; fp_s += fp_v
                pfz = clf.predict_proba(np.hstack([xi[te_i], xz[te_i]]))[:, 1]
                pfz_o[te_i] = pfz
                tp_fz += float(((pfz >= thr) & (y[te_i] == 1)).sum())
                fp_fz += float(((pfz >= thr) & (y[te_i] == 0)).sum())
                if run_dfs_and_shuffle and psh_o is not None:
                    for si in range(50):
                        xsh = window_matched_shuffle(xs[te_i], blk[te_i], rng_sh)
                        pshf = clf.predict_proba(np.hstack([xi[te_i], xsh]))[:, 1]
                        psh_o[si, te_i] = pshf
                        tp_sh[si] += float(((pshf >= thr) & (y[te_i] == 1)).sum())
                        fp_sh[si] += float(((pshf >= thr) & (y[te_i] == 0)).sum())

        if run_dfs_and_shuffle and xd_all is not None and pdfs_o is not None:
            for d in range(n_dfs):
                Xd = np.hstack([xi, xd_all[d]])
                cd = mk(); cd.fit(Xd[tri], y[tri])
                td = f1_threshold(y[va_i], cd.predict_proba(Xd[va_i])[:, 1])
                pr = cd.predict_proba(Xd[te_i])[:, 1]
                pdfs_o[d, te_i] = pr
                tp_d[d] += float(((pr >= td) & (y[te_i] == 1)).sum())
                fp_d[d] += float(((pr >= td) & (y[te_i] == 0)).sum())

    p_tot = int(y.sum())
    k10 = max(1, int(round(0.10 * n_cands)))
    res = {}
    for tag, pr, tp, fp in [
        ("Empty (internal only)", pe_o, tp_e, fp_e),
        ("Frozen empty", pfz_o, tp_fz, fp_fz),
        ("All senders S(V)", pa_o, tp_a, fp_a),
        ("SCC-Repair F(H)", ps_o, tp_s, fp_s),
    ]:
        res[tag] = (
            safe_ap(y, pr), safe_ap(y[diff], pr[diff]), tp, fp,
            hits_at_k(y, pr, p_tot), hits_at_k(y, pr, k10),
        )
    if run_dfs_and_shuffle and pdfs_o is not None and psh_o is not None:
        res["DFS break (20 orders)"] = (
            float(np.nanmean([safe_ap(y, pdfs_o[d]) for d in range(n_dfs)])),
            float(np.nanmean([safe_ap(y[diff], pdfs_o[d, diff]) for d in range(n_dfs)])),
            float(tp_d.mean()), float(fp_d.mean()),
            float(np.mean([hits_at_k(y, pdfs_o[d], p_tot) for d in range(n_dfs)])),
            float(np.mean([hits_at_k(y, pdfs_o[d], k10) for d in range(n_dfs)])),
        )
        res["Shuffled (50 draws)"] = (
            float(np.nanmean([safe_ap(y, psh_o[s]) for s in range(50)])),
            float(np.nanmean([safe_ap(y[diff], psh_o[s, diff]) for s in range(50)])),
            float(tp_sh.mean()), float(fp_sh.mean()),
            float(np.mean([hits_at_k(y, psh_o[s], p_tot) for s in range(50)])),
            float(np.mean([hits_at_k(y, psh_o[s], k10) for s in range(50)])),
        )
    res["_k10"] = k10
    res["_val_fallback_count"] = val_fallback_count
    return res


def _print_table(title: str, res: dict, n_pos: int) -> None:
    k10 = res.get("_k10", 0)
    fb_str = f" [val_fallback={res['_val_fallback_count']}]" if "_val_fallback_count" in res else ""
    print(f"\n  {title}{fb_str}")
    for tag in [
        "Empty (internal only)", "Frozen empty", "Shuffled (50 draws)",
        "DFS break (20 orders)", "All senders S(V)", "SCC-Repair F(H)",
    ]:
        ap_v, dap_v, tp_v, fp_v, hq_v, h10_v = res[tag]
        print(
            f"    {tag:24s} | AP={ap_v:.4f} | DiffAP={dap_v:.4f} | "
            f"TP={tp_v:4.1f}/{n_pos} | FP={fp_v:4.1f} | Hits@P={hq_v:4.1f}/{n_pos} | Hits@10%(Q={k10})={h10_v:4.1f}/{n_pos}"
        )


def evaluate_window(
    u_id: np.ndarray,
    v_id: np.ndarray,
    tm: np.ndarray,
    am: np.ndarray,
    ye: np.ndarray,
    fmt_code: np.ndarray,
    cur_code: np.ndarray,
    n_accts: int,
    win_h: int,
) -> None:
    # Primary: induced internal edges E_induced
    cands = extract_candidates(u_id, v_id, tm, am, win_h, edge_mode="induced")
    y = assign_labels(cands, ye)

    # Sensitivity: core-outgoing internal edges E_core
    cands_core = extract_candidates(u_id, v_id, tm, am, win_h, edge_mode="core")
    y_core = assign_labels(cands_core, ye)
    label_flips = int((y != y_core).sum())
    edge_diff_cnt = sum(int(len(a["edges"]) != len(b["edges"])) for a, b in zip(cands, cands_core))

    feats = build_window_features(cands, u_id, v_id, tm, am, fmt_code, cur_code, n_accts, n_dfs=20)
    X_int, X_scc, X_all, X_dfs = feats["X_int"], feats["X_scc"], feats["X_all"], feats["X_dfs"]
    ds = feats["dfs_stats"]
    N = len(cands)
    blk = np.array([c["blk"] for c in cands], dtype=np.int32)
    diff = np.array([c["F_scc"] != c["F_all"] for c in cands], dtype=bool)
    has_scc = np.array([len(c["F_scc"]) > 0 for c in cands], dtype=bool)

    tr_end = 5 if win_h == 24 else 2
    va_blk = 6 if win_h == 24 else 3
    tr = blk <= tr_end
    va = blk == va_blk
    te = blk > va_blk
    assert max(cands[i]["t_end"] for i in np.where(tr)[0]) < min(cands[i]["t_min"] for i in np.where(va)[0])
    assert max(cands[i]["t_end"] for i in np.where(va)[0]) < min(cands[i]["t_min"] for i in np.where(te)[0])

    # Audit entity overlap between chronological train+val and test
    trva_core = {x for i in np.where(tr | va)[0] for x in cands[i]["entry"]}
    te_core_hit = sum(int(bool(cands[i]["entry"] & trva_core)) for i in np.where(te)[0])
    trva_snd = {s for i in np.where(tr | va)[0] for s in cands[i]["F_all"]}
    te_snd_hit = sum(int(bool(cands[i]["F_all"] & trva_snd)) for i in np.where(te)[0])

    print(f"\n================ IBM HI-Small End-of-Window Batch Audit ({win_h}h, Active Days 1--10) ================")
    print(f"  Candidates N={N} (E_induced P={y.sum()}, prev={y.mean():.4f} | E_core P={y_core.sum()}, label flips={label_flips}, edge-set diffs={edge_diff_cnt})")
    print(f"  has_F_scc={has_scc.sum()}/{N} | Distinguishable F(H)!=S(V): {diff.sum()} (P={y[diff].sum()})")
    hs_denom = max(1, ds["has_scc"])
    print(
        f"  DFS instability (20 orders): vertex varies={ds['v_var']}/{N} ({ds['v_var']/N*100:.1f}%) | "
        f"sender varies={ds['s_var']}/{N} ({ds['s_var']/N*100:.1f}%) | "
        f"additional collapse (F_scc!=empty): {ds['run_emp_mean']/N*100:.1f}% +/- {ds['run_emp_sd']/N*100:.1f}% of N "
        f"({ds['run_emp_mean']/hs_denom*100:.1f}% of {ds['has_scc']} nonempty-SCC) | "
        f"total DFS empty={ds['run_emp_tot_mean']/N*100:.1f}% +/- {ds['run_emp_tot_sd']/N*100:.1f}% | "
        f"fixed-ID addl-empty={ds['fix_emp']}/{N} ({ds['fix_emp']/N*100:.1f}%, total={ds['fix_emp_tot']}/{N}) | "
        f"any-20 addl-empty={ds['any_emp']}/{N} ({ds['any_emp']/N*100:.1f}%) | "
        f"all-20 addl-empty={ds['all_emp']}/{N} ({ds['all_emp']/N*100:.1f}%) | mean Jaccard={ds['mean_jacc']:.4f}"
    )
    print(
        f"  Strict Chrono: Train={tr.sum()} (P={y[tr].sum()}) | Val={va.sum()} (P={y[va].sum()}) | "
        f"Test={te.sum()} (P={y[te].sum()}, F!=S={diff[te].sum()}/P={y[te & diff].sum()}) | "
        f"Chrono test overlap w/ train+val: core acct={te_core_hit}/{te.sum()}, ext sender={te_snd_hit}/{te.sum()}"
    )

    models = [
        ("HistGBDT", lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42)),
        ("RandomForest", lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ]

    for mname, mk in models:
        res_ch = _eval_split(mname, X_int, X_scc, X_all, X_dfs, y, blk, diff, tr, va, te, mk)
        _print_table(f"[{mname}] STRICT CHRONOLOGICAL (E_induced, t <= T_end(b)):", res_ch, int(y[te].sum()))

        res_cv = _eval_block_grouped_cv(X_int, X_scc, X_all, X_dfs, y, blk, diff, mk)
        _print_table(f"[{mname}] DISJOINT BLOCK-GROUPED 5-FOLD CV (E_induced):", res_cv, int(y.sum()))

        # Amount-free (retaining currency/format counts) chronological & block-CV sensitivity
        res_ch_na = _eval_split(mname, X_int, X_scc, X_all, None, y, blk, diff, tr, va, te, mk, no_amount=True, run_dfs_and_shuffle=False)
        res_cv_na = _eval_block_grouped_cv(X_int, X_scc, X_all, None, y, blk, diff, mk, no_amount=True, run_dfs_and_shuffle=False)
        print(
            f"    [{mname} Amount-Free (Retaining Currency/Format Counts)] Chrono AP: Empty={res_ch_na['Empty (internal only)'][0]:.4f}, "
            f"All={res_ch_na['All senders S(V)'][0]:.4f}, SCC={res_ch_na['SCC-Repair F(H)'][0]:.4f} | "
            f"Block-CV AP: Empty={res_cv_na['Empty (internal only)'][0]:.4f}, "
            f"All={res_cv_na['All senders S(V)'][0]:.4f}, SCC={res_cv_na['SCC-Repair F(H)'][0]:.4f}"
        )

    # E_core sensitivity summary (if any edges or labels differ)
    if label_flips > 0 or edge_diff_cnt > 0:
        feats_c = build_window_features(cands_core, u_id, v_id, tm, am, fmt_code, cur_code, n_accts, compute_dfs=False)
        for mname, mk in models:
            rc = _eval_split(mname, feats_c["X_int"], feats_c["X_scc"], feats_c["X_all"], None, y_core, blk, diff, tr, va, te, mk, run_dfs_and_shuffle=False)
            rcv = _eval_block_grouped_cv(feats_c["X_int"], feats_c["X_scc"], feats_c["X_all"], None, y_core, blk, diff, mk, run_dfs_and_shuffle=False)
            print(
                f"  [E_core Sensitivity - {mname}] Chrono AP: Empty={rc['Empty (internal only)'][0]:.4f}, "
                f"All={rc['All senders S(V)'][0]:.4f}, SCC={rc['SCC-Repair F(H)'][0]:.4f} | "
                f"Block-CV AP: Empty={rcv['Empty (internal only)'][0]:.4f}, "
                f"All={rcv['All senders S(V)'][0]:.4f}, SCC={rcv['SCC-Repair F(H)'][0]:.4f}"
            )

    # Forward Zero-Retraining Frozen Intervention:
    # Train ONCE on ordinary-source training subgraphs + empty-sender cyclic training subgraphs,
    # then FREEZE the model and restore empty vs DFS vs All vs SCC on held-out cyclic test subgraphs.
    ord_cands = extract_ordinary_training_subgraphs(u_id, v_id, tm, am, win_h, max_blk=va_blk)
    if ord_cands:
        y_ord = assign_labels(ord_cands, ye)
        f_ord = build_window_features(ord_cands, u_id, v_id, tm, am, fmt_code, cur_code, n_accts, compute_dfs=False)
        blk_ord = np.array([c["blk"] for c in ord_cands], dtype=np.int32)
        ord_tr = blk_ord <= tr_end
        ord_va = blk_ord == va_blk
        X_ord = np.hstack([f_ord["X_int"], f_ord["X_scc"]])  # ordinary zero-in-degree senders!
        X_cyc_empty = np.hstack([X_int, np.zeros_like(X_scc)])
        X_tr_dep = np.vstack([X_ord[ord_tr], X_cyc_empty[tr]])
        y_tr_dep = np.concatenate([y_ord[ord_tr], y[tr]])
        X_va_dep = np.vstack([X_ord[ord_va], X_cyc_empty[va]])
        y_va_dep = np.concatenate([y_ord[ord_va], y[va]])
        ord_nonempty = np.array([len(c["F_scc"]) > 0 for c in ord_cands], dtype=bool)
        ord_strict_dag = np.array([c["is_strict_dag"] for c in ord_cands], dtype=bool)
        ord_b0 = blk_ord == 0
        k10_te = max(1, int(round(0.10 * int(te.sum()))))
        print(
            f"\n  [FORWARD FROZEN INTERVENTION] Deployed train={len(y_tr_dep)} "
            f"(ordinary={int(ord_tr.sum())}/P={int(y_ord[ord_tr].sum())}, prev={y_ord[ord_tr].mean()*100:.2f}%, "
            f"nonempty-ext={ord_nonempty[ord_tr].mean()*100:.1f}%, blk0-nonempty={ord_nonempty[ord_b0].mean()*100:.1f}%, "
            f"strict-DAG={ord_strict_dag[ord_tr].mean()*100:.1f}% + "
            f"cyclic-empty={int(tr.sum())}/P={int(y[tr].sum())}, prev={y[tr].mean()*100:.2f}%, "
            f"cyclic-test-nonempty-SCC={has_scc[te].mean()*100:.1f}%)"
        )
        dm = diff[te]
        p_te = int(y[te].sum())
        for mname, mk in models:
            clf = mk(); clf.fit(X_tr_dep, y_tr_dep)
            thr = f1_threshold(y_va_dep, clf.predict_proba(X_va_dep)[:, 1])
            p_emp = clf.predict_proba(X_cyc_empty[te])[:, 1]
            p_all = clf.predict_proba(np.hstack([X_int[te], X_all[te]]))[:, 1]
            p_scc = clf.predict_proba(np.hstack([X_int[te], X_scc[te]]))[:, 1]
            p_dfs_list = [clf.predict_proba(np.hstack([X_int[te], X_dfs[d, te]]))[:, 1] for d in range(X_dfs.shape[0])]
            dfs_ap_m = float(np.nanmean([safe_ap(y[te], p_d) for p_d in p_dfs_list]))
            dfs_h10_m = float(np.mean([hits_at_k(y[te], p_d, k10_te) for p_d in p_dfs_list]))
            print(
                f"    Frozen {mname:12s} | "
                f"Empty AP={safe_ap(y[te], p_emp):.4f} (H@10%={hits_at_k(y[te], p_emp, k10_te):.1f}, TP={int(((p_emp>=thr)&(y[te]==1)).sum())}/{p_te}, FP={int(((p_emp>=thr)&(y[te]==0)).sum())}) | "
                f"DFS meanAP={dfs_ap_m:.4f} (H@10%={dfs_h10_m:.1f}) | "
                f"All AP={safe_ap(y[te], p_all):.4f} (H@10%={hits_at_k(y[te], p_all, k10_te):.1f}, TP={int(((p_all>=thr)&(y[te]==1)).sum())}/{p_te}, FP={int(((p_all>=thr)&(y[te]==0)).sum())}) | "
                f"SCC AP={safe_ap(y[te], p_scc):.4f} (DiffAP={safe_ap(y[te][dm], p_scc[dm]):.4f}, H@10%={hits_at_k(y[te], p_scc, k10_te):.1f}, TP={int(((p_scc>=thr)&(y[te]==1)).sum())}/{p_te}, FP={int(((p_scc>=thr)&(y[te]==0)).sum())})"
            )


def run_smoke() -> None:
    """Generate synthetic 10-day cyclic+ordinary transaction log and verify the full IBM pipeline."""
    verify_batch_causality_and_label_blindness()
    rng = np.random.default_rng(2026)
    rows_u, rows_v, rows_t, rows_a, rows_y, rows_f, rows_c = [], [], [], [], [], [], []
    # 10 days (minutes 0..14399), create 14 cyclic subgraphs + 12 ordinary chains per day
    n_accts = 2500
    bad_funders = list(range(1, 25))
    good_funders = list(range(25, 250))
    nxt_node = 300
    for day in range(10):
        base_t = day * 1440
        for j in range(14):
            is_pos = int(j < 3)
            t0 = base_t + 60 + j * 80
            a, b, d = nxt_node, nxt_node + 1, nxt_node + 2
            nxt_node += 3
            funder = int(rng.choice(bad_funders if is_pos else good_funders))
            down_s = int(rng.choice(good_funders))
            # External history & entry transfer
            rows_u += [funder, down_s, a, b, b]
            rows_v += [a, d, b, a, d]
            rows_t += [max(0, t0 - 5), t0, t0 + 1, t0 + 2, t0 + 3]
            amt = float(rng.uniform(8.0, 12.0) if is_pos else rng.uniform(1.0, 4.0))
            rows_a += [amt, 2.0, amt, amt, amt]
            rows_y += [0, 0, is_pos, is_pos, 0]
            rows_f += [is_pos, 0, is_pos, is_pos, 0]
            rows_c += [0, 1, 0, 0, 0]
        for j in range(10):
            is_pos = int(j < 2)
            t0 = base_t + 50 + j * 100
            a, b = nxt_node, nxt_node + 1
            nxt_node += 2
            funder = int(rng.choice(bad_funders if is_pos else good_funders))
            rows_u += [funder, a]
            rows_v += [a, b]
            rows_t += [t0, t0 + 2]
            amt = float(rng.uniform(8.0, 12.0) if is_pos else rng.uniform(1.0, 4.0))
            rows_a += [amt, amt]
            rows_y += [0, is_pos]
            rows_f += [is_pos, is_pos]
            rows_c += [0, 0]

    ord_t = np.argsort(np.asarray(rows_t, dtype=np.int32), kind="mergesort")
    u_id = np.asarray(rows_u, dtype=np.int32)[ord_t]
    v_id = np.asarray(rows_v, dtype=np.int32)[ord_t]
    tm = np.asarray(rows_t, dtype=np.int32)[ord_t]
    am = np.asarray(rows_a, dtype=np.float64)[ord_t]
    ye = np.asarray(rows_y, dtype=np.int8)[ord_t]
    fc = np.asarray(rows_f, dtype=np.int16)[ord_t]
    cc = np.asarray(rows_c, dtype=np.int16)[ord_t]
    print(f"[SMOKE] Synthetic IBM log: {len(u_id)} transfers, {nxt_node} accounts | Batch causality & label-blind tests PASSED")
    evaluate_window(u_id, v_id, tm, am, ye, fc, cc, nxt_node, win_h=24)


def main(ibm_dir: str) -> None:
    verify_batch_causality_and_label_blindness()
    t0 = time.perf_counter()
    trans_path = os.path.join(ibm_dir, "HI-Small_Trans.csv")
    if not os.path.isfile(trans_path):
        raise FileNotFoundError(f"Missing {trans_path}")

    req_cols = [
        "Timestamp", "From Bank", "Account", "To Bank", "Account.1",
        "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
    ]
    df = pd.read_csv(
        trans_path,
        usecols=req_cols,
        dtype={
            "From Bank": str, "Account": str, "To Bank": str, "Account.1": str,
            "Payment Currency": str, "Payment Format": str, "Is Laundering": np.int8,
        },
    )
    df["u"] = df["From Bank"] + ":" + df["Account"]
    df["v"] = df["To Bank"] + ":" + df["Account.1"]
    ts_dt = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
    df["tmin"] = ((ts_dt - pd.Timestamp("2022-09-01")) // pd.Timedelta("1min")).astype(np.int32)
    df["day"] = (df["tmin"] // 1440).astype(np.int16)
    df["amt"] = np.log1p(np.maximum(df["Amount Paid"].to_numpy(dtype=np.float64), 0.0))

    # Strict calendar Days 1--10 (0-indexed days 0..9), non-self transfers only
    ns = df[(df["u"] != df["v"]) & (df["day"] >= 0) & (df["day"] <= 9)].copy()
    ns.sort_values("tmin", kind="mergesort", inplace=True)
    ns.reset_index(drop=True, inplace=True)

    all_accts = pd.Index(ns["u"].unique()).union(pd.Index(ns["v"].unique()))
    u_id = all_accts.get_indexer(ns["u"]).astype(np.int32)
    v_id = all_accts.get_indexer(ns["v"]).astype(np.int32)
    tm = ns["tmin"].to_numpy()
    am = ns["amt"].to_numpy()
    ye = ns["Is Laundering"].to_numpy()
    fmt_code = pd.Categorical(ns["Payment Format"]).codes.astype(np.int16)
    cur_code = pd.Categorical(ns["Payment Currency"]).codes.astype(np.int16)
    print(
        f"Loaded {len(ns):,} active Days 1--10 (day in [0,9]) edges ({time.perf_counter()-t0:.1f}s) | "
        f"Batch causality & label-blind unit tests PASSED"
    )

    for wh in (24, 48):
        evaluate_window(u_id, v_id, tm, am, ye, fmt_code, cur_code, len(all_accts), wh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IBM HI-Small end-of-window batch cyclic boundary audit")
    grp_m = ap.add_mutually_exclusive_group(required=True)
    grp_m.add_argument("--ibm-dir", help="Directory containing HI-Small_Trans.csv")
    grp_m.add_argument("--smoke", action="store_true", help="Run synthetic smoke test without IBM CSV")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        main(args.ibm_dir)
