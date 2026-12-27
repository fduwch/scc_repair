"""Reproduce Elliptic2 single-core iterative Tarjan SCC topology-check latency benchmark.

Measures pure-Python single-thread CPU latency for internal-graph topology checking and
iterative Tarjan SCC condensation on pre-indexed Elliptic2 subgraphs (excluding external
attribute I/O and downstream model inference).

Key integrity guarantees:
  - Uses iterative Tarjan (no RecursionError on arbitrarily deep cycles).
  - Never uses ``allow_pickle=True``.
  - Explicitly asserts zero self-loops, zero cross-subgraph internal edges, and zero
    zero-edge graphs across all loaded subgraphs, and verifies exact equivalence between
    ``{v : deg^-_H(v) == 0} == empty`` and ``src0`` / ``ORD_in(H) == empty`` / ``replay['miss']``
    whenever those optional arrays are present in ``--bundle-data``.
  - Supports ``--smoke`` mode to benchmark synthetic subgraphs without external data.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from typing import List, Tuple

# Enforce single-threaded numeric backend before importing NumPy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np


def iterative_tarjan_entry_count(
    edges_u: List[int],
    edges_v: List[int],
) -> Tuple[bool, int]:
    """Iterative Tarjan SCC condensation returning (no_zero_in_degree_vertex, |I(H)|)."""
    adj: dict[int, List[int]] = {}
    in_deg: dict[int, int] = {}
    seen: set[Tuple[int, int]] = set()
    simple_u: List[int] = []
    simple_v: List[int] = []

    for a, b in zip(edges_u, edges_v):
        if a not in adj:
            adj[a] = []
            in_deg[a] = 0
        if b not in adj:
            adj[b] = []
            in_deg[b] = 0
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        adj[a].append(b)
        in_deg[b] += 1
        simple_u.append(a)
        simple_v.append(b)

    has_zero_in = any(d == 0 for d in in_deg.values())

    index = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: List[int] = []
    comp_id: dict[int, int] = {}
    n_comp = 0

    for start in adj:
        if start in indices:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index
        index += 1
        stack.append(start)
        on_stack.add(start)
        while call_stack:
            v, ptr = call_stack[-1]
            nbrs = adj[v]
            if ptr < len(nbrs):
                call_stack[-1] = (v, ptr + 1)
                w = nbrs[ptr]
                if w not in indices:
                    indices[w] = lowlink[w] = index
                    index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    pv = call_stack[-1][0]
                    if lowlink[v] < lowlink[pv]:
                        lowlink[pv] = lowlink[v]
                if lowlink[v] == indices[v]:
                    cid = n_comp
                    n_comp += 1
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp_id[w] = cid
                        if w == v:
                            break

    comp_indeg = [0] * n_comp
    for a, b in zip(simple_u, simple_v):
        ca, cb = comp_id[a], comp_id[b]
        if ca != cb:
            comp_indeg[cb] += 1

    entry_size = sum(1 for c in comp_id.values() if comp_indeg[c] == 0)
    return (not has_zero_in), entry_size


def guarded_tarjan(edges_u: List[int], edges_v: List[int]) -> Tuple[bool, int]:
    """Skip Tarjan whenever an internal vertex has zero internal in-degree."""
    in_deg: dict[int, int] = {}
    for a, b in zip(edges_u, edges_v):
        if a not in in_deg:
            in_deg[a] = 0
        if a == b:
            continue
        in_deg[b] = in_deg.get(b, 0) + 1
    for d in in_deg.values():
        if d == 0:
            return False, 0
    return iterative_tarjan_entry_count(edges_u, edges_v)


def _fmt_stats(times: List[float], n_graphs: int, unit_ms: bool = False) -> str:
    arr = np.asarray(times, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25, 75])
    p95 = float(np.percentile(arr, 95))
    us_per = med / n_graphs * 1e6
    if unit_ms:
        return (
            f"median {med*1e3:.2f} ms (IQR {q25*1e3:.2f}-{q75*1e3:.2f}, p95 {p95*1e3:.2f} ms | "
            f"{us_per:.2f} us/graph)"
        )
    return (
        f"median {med:.3f} s (IQR {q25:.3f}-{q75:.3f}, p95 {p95:.3f} s | "
        f"{us_per:.2f} us/graph, {n_graphs/med:,.0f} graphs/s)"
    )


def _run_bench(slices: List[Tuple[List[int], List[int]]], miss_slices: List[Tuple[List[int], List[int]]]) -> None:
    warm = min(2000, len(slices))
    for eu, ev in slices[:warm]:
        iterative_tarjan_entry_count(eu, ev)
        guarded_tarjan(eu, ev)

    t_all: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for eu, ev in slices:
            iterative_tarjan_entry_count(eu, ev)
        t_all.append(time.perf_counter() - t0)

    t_guard: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for eu, ev in slices:
            guarded_tarjan(eu, ev)
        t_guard.append(time.perf_counter() - t0)

    t_miss: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        for eu, ev in miss_slices:
            iterative_tarjan_entry_count(eu, ev)
        t_miss.append(time.perf_counter() - t0)

    print(f"Unconditional ({len(slices):,}, 5 runs):  {_fmt_stats(t_all, len(slices))}")
    print(f"Guarded       ({len(slices):,}, 5 runs):  {_fmt_stats(t_guard, len(slices))}")
    print(f"Empty cohort  ({len(miss_slices):,}, 10 runs): {_fmt_stats(t_miss, len(miss_slices), unit_ms=True)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Elliptic2 single-core Tarjan topology-check latency benchmark")
    grp_m = ap.add_mutually_exclusive_group(required=True)
    grp_m.add_argument("--bundle-data", help="Directory containing incidence.npz (and optional replay.npz)")
    grp_m.add_argument("--smoke", action="store_true", help="Benchmark synthetic subgraphs without raw data")
    args = ap.parse_args()

    print(f"Environment: {platform.platform()} | CPU: {platform.processor()} | Python: {sys.version.split()[0]}")

    if args.smoke:
        slices = [([0, 1, 2], [1, 2, 3]) if i % 25 else ([0, 1, 1], [1, 0, 2]) for i in range(5000)]
        miss_slices = [s for s in slices if guarded_tarjan(*s)[0]]
        _run_bench(slices, miss_slices)
        return

    inc = np.load(os.path.join(args.bundle_data, "incidence.npz"), allow_pickle=False)
    u = inc["u"]
    v = inc["v"]
    grp = inc["group"]
    if not np.array_equal(grp[u], grp[v]):
        raise ValueError("Internal edge connects vertices from different candidate groups")

    n_graphs = int(grp.max()) + 1
    n_self = int((u == v).sum())
    n_zero_edge = int((np.bincount(grp[u], minlength=n_graphs) == 0).sum())
    print(f"Loaded {n_graphs:,} graphs, {len(u):,} internal edges (self-loops: {n_self}, zero-edge graphs: {n_zero_edge})")
    assert n_self == 0, f"Expected zero self-loops, found {n_self}"
    assert n_zero_edge == 0, "Expected every Elliptic2 subgraph to contain at least one internal edge"

    edge_grp = grp[u]
    order = np.argsort(edge_grp, kind="mergesort")
    uniq_g, starts, counts = np.unique(edge_grp[order], return_index=True, return_counts=True)
    assert len(uniq_g) == n_graphs and np.array_equal(uniq_g, np.arange(n_graphs))
    u_s, v_s = u[order], v[order]
    slices = [(u_s[st:st + cnt].tolist(), v_s[st:st + cnt].tolist()) for st, cnt in zip(starts, counts)]

    # Verify exact equivalence of guarded zero-in-degree trigger vs archived src0 / replay miss / ORD_in
    guard_flags = np.array([guarded_tarjan(eu, ev)[0] for eu, ev in slices], dtype=bool)
    if "src0" in inc:
        assert np.array_equal(guard_flags, inc["src0"].astype(bool)), "Guard mismatch with inc['src0']"
    if "sORD" in inc and "sg" in inc:
        has_sord = np.bincount(inc["sg"][inc["sORD"].astype(bool)], minlength=n_graphs) > 0
        assert np.array_equal(guard_flags, ~has_sord), "Guard mismatch with ORD_in(H) == empty"
    rep_path = os.path.join(args.bundle_data, "replay.npz")
    if os.path.isfile(rep_path):
        rep = np.load(rep_path, allow_pickle=False)
        assert np.array_equal(guard_flags, rep["miss"].astype(bool)), "Guard mismatch with replay['miss']"
    print(f"Guard equivalence verified on all {n_graphs:,} graphs (triggered={int(guard_flags.sum()):,})")

    miss_slices = [slices[i] for i in np.flatnonzero(guard_flags)]
    _run_bench(slices, miss_slices)


if __name__ == "__main__":
    main()
