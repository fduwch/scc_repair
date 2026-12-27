"""SCC-Repair core library.

Implements:
- Iterative Tarjan strongly connected component boundary extraction (Proposition 1),
- External boundary lookup F(H) = S(I(H)) and S(V),
- Iterative DFS back-edge removal baseline (supporting fixed and random vertex orders),
- Uncapped SCC restoration F(H) and order-invariant K-capped SCC-first lookup (Algorithm 1),
- Exact oracle local-ranking queue ceiling U(Q) (Proposition 2),
- Generalized M-funder reserved-quota allocation (Proposition 3):
  analytical fractional weights guaranteeing exact group-wise workload conservation, and
  Largest-Remainder (Hamilton) integer quotas guaranteeing sum_j q_j = Q and |q_j - Q_j| < 1
  for every subgroup (with exact integer conservation whenever baseline group shares Q_j are
  integers or relative to an integer-rounded baseline).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple
import numpy as np


def _validate_1d_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return out


def _validate_groups(group_ids: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(group_ids)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"group_ids must be 1D of length {n}, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("group_ids contains NaN or infinite values")
    if arr.dtype == object:
        for val in arr:
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                raise ValueError("group_ids contains missing or NaN entries")
    return arr


def tarjan_scc_boundary(
    nodes: Iterable[int],
    edges: Sequence[Tuple[int, int]],
    *,
    strict_edges: bool = True,
) -> Tuple[Set[int], Set[int], Set[int]]:
    """Compute ordinary zero-in-degree sources, SCC entry region I(H), and exit region O(H).

    Self-loops (u == v) are stripped and parallel internal edges are deduplicated before
    computing internal degrees and SCC condensation. Uses an iterative Tarjan traversal
    so arbitrarily long cycles do not hit Python recursion limits.

    Parameters
    ----------
    nodes : iterable of int
        Internal vertices V of candidate subgraph H = (V, E).
    edges : sequence of (int, int)
        Directed internal transfers (u, v).
    strict_edges : bool, default=True
        If True, raises ValueError when an edge references a vertex outside ``nodes``.
        If False, ignores edges with endpoints outside ``nodes``.
    """
    node_set = set(nodes)
    adj: Dict[int, List[int]] = {v: [] for v in node_set}
    in_deg: Dict[int, int] = {v: 0 for v in node_set}
    simple_edges: List[Tuple[int, int]] = []
    seen_edges: Set[Tuple[int, int]] = set()

    for u, v in edges:
        if u not in node_set or v not in node_set:
            if strict_edges:
                raise ValueError(f"Edge ({u}, {v}) references vertex outside nodes")
            continue
        if u == v or (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        simple_edges.append((u, v))
        adj[u].append(v)
        in_deg[v] += 1

    ord_in = {v for v, d in in_deg.items() if d == 0}

    index = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: Set[int] = set()
    stack: List[int] = []
    comp_id: Dict[int, int] = {}
    n_comp = 0

    for start in node_set:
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

    comp_in = [0] * n_comp
    comp_out = [0] * n_comp
    for u, v in simple_edges:
        cu, cv = comp_id[u], comp_id[v]
        if cu != cv:
            comp_out[cu] += 1
            comp_in[cv] += 1

    entry_region = {v for v in node_set if comp_in[comp_id[v]] == 0}
    exit_region = {v for v in node_set if comp_out[comp_id[v]] == 0}
    return ord_in, entry_region, exit_region


def extract_scc_funders(
    nodes: Iterable[int],
    internal_edges: Sequence[Tuple[int, int]],
    external_incoming: Mapping[int, Iterable[int]],
    *,
    strict_edges: bool = True,
) -> Tuple[Set[int], Set[int], Set[int]]:
    """Return external sender sets (ORD_in(H), F(H), S(V)) for subgraph H = (V, E).

    Any external vertex inside V is filtered out in accordance with Eq. (1).
    Materializes each incoming iterable once so one-shot generators are handled safely.
    Complexity is O(|V| + |E| + sum_{v in V} d^-_bg(v)).
    """
    node_set = set(nodes)
    ord_in, entry_region, _ = tarjan_scc_boundary(
        node_set, internal_edges, strict_edges=strict_edges
    )

    ext_clean: Dict[int, Set[int]] = {
        v: {u for u in external_incoming.get(v, ()) if u not in node_set}
        for v in node_set
    }

    ord_senders = {u for v in ord_in for u in ext_clean[v]}
    scc_senders = {u for v in entry_region for u in ext_clean[v]}
    all_senders = {u for v in node_set for u in ext_clean[v]}
    return ord_senders, scc_senders, all_senders


def dfs_backedge_sources(
    nodes: Sequence[int],
    edges: Sequence[Tuple[int, int]],
    seed: int = 0,
    *,
    fixed_order: bool = False,
) -> Set[int]:
    """Iterative DFS back-edge removal baseline under fixed or seeded random traversal order.

    Removes every back-edge encountered during DFS and returns the zero-in-degree vertices
    of the residual DAG. Uses an explicit stack so deep cycles never hit recursion limits.
    """
    order = sorted(set(nodes))
    node_set = set(order)
    adj_sets: Dict[int, Set[int]] = {v: set() for v in order}
    for u, v in edges:
        if u != v and u in node_set and v in node_set:
            adj_sets[u].add(v)
    adj: Dict[int, List[int]] = {v: sorted(adj_sets[v]) for v in order}

    if not fixed_order:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
        for v in order:
            rng.shuffle(adj[v])

    color: Dict[int, int] = {v: 0 for v in order}  # 0=white, 1=gray, 2=black
    kept_in: Dict[int, int] = {v: 0 for v in order}

    for start in order:
        if color[start] != 0:
            continue
        color[start] = 1
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        while call_stack:
            u, ptr = call_stack[-1]
            nbrs = adj[u]
            if ptr < len(nbrs):
                call_stack[-1] = (u, ptr + 1)
                w = nbrs[ptr]
                if color[w] == 0:
                    kept_in[w] += 1
                    color[w] = 1
                    call_stack.append((w, 0))
                elif color[w] == 2:
                    kept_in[w] += 1
            else:
                color[u] = 2
                call_stack.pop()

    return {v for v, d in kept_in.items() if d == 0}


def select_scc_uncapped(
    scc_funders: Sequence[int],
    all_funders: Sequence[int] | None = None,
    *,
    fallback_if_empty: bool = False,
    validate_subset: bool = True,
) -> List[int]:
    """Uncapped SCC restoration returning F(H) strictly without downstream overflow.

    Raises ValueError if ``validate_subset=True`` and ``scc_funders`` is not a subset of
    ``all_funders``. If F(H) is empty, returns [] unless ``fallback_if_empty=True``.
    """
    uniq_scc = sorted(set(scc_funders))
    if all_funders is not None:
        all_set = set(all_funders)
        if validate_subset and not set(uniq_scc).issubset(all_set):
            raise ValueError("scc_funders must be a subset of all_funders")
        if not uniq_scc and fallback_if_empty:
            return sorted(all_set)
    return uniq_scc


def select_scc_first_capped(
    scc_funders: Sequence[int],
    all_funders: Sequence[int],
    train_freq: Mapping[int, int],
    cap_k: int,
    seed: int = 0,
) -> List[int]:
    """Order-invariant K-record lookup prioritizing F(H) ahead of S(V)\\F(H) by frequency.

    Canonicalizes candidate sets by ascending ID before generating seeded tie-break keys
    so results are strictly invariant to input list permutation.
    """
    if cap_k < 1:
        raise ValueError(f"cap_k must be >= 1, got {cap_k}")
    scc_set = set(scc_funders)
    all_set = set(all_funders)
    if not scc_set.issubset(all_set):
        raise ValueError("scc_funders must be a subset of all_funders")

    rng = np.random.default_rng(seed)

    def sort_tier(items: Iterable[int]) -> List[int]:
        uniq = sorted(items)
        tie = {u: float(rng.random()) for u in uniq}
        return sorted(uniq, key=lambda u: (-train_freq.get(u, 0), tie[u], u))

    ordered = sort_tier(scc_set) + sort_tier(all_set - scc_set)
    return ordered[:cap_k]


def top_q_weights(scores: np.ndarray, q: float) -> np.ndarray:
    """Fractional top-q selection weights with proportional sharing across tied cutoffs."""
    scores_arr = _validate_1d_finite(scores, "scores")
    if not np.isfinite(q) or q < 0.0:
        raise ValueError(f"q must be finite and >= 0, got {q}")
    n = len(scores_arr)
    if n == 0 or q == 0.0:
        return np.zeros(n, dtype=np.float64)
    if q >= n:
        return np.ones(n, dtype=np.float64)

    def _int_sel(k: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        if k <= 0:
            return out
        if k >= n:
            return np.ones(n, dtype=np.float64)
        order = np.argsort(-scores_arr, kind="mergesort")
        thr = scores_arr[order[k - 1]]
        above = scores_arr > thr
        eq = scores_arr == thr
        out[above] = 1.0
        rem = k - int(above.sum())
        out[eq] = rem / int(eq.sum())
        return out

    f = int(np.floor(q + 1e-10))
    rem = q - f
    if abs(rem) < 1e-10:
        return _int_sel(f)
    return (1.0 - rem) * _int_sel(f) + rem * _int_sel(f + 1)


def attainable_queue_ceiling(
    base_scores: np.ndarray,
    labels: np.ndarray,
    modifiable_mask: np.ndarray,
    q: float,
) -> float:
    """Exact oracle local-ranking queue ceiling U(Q) from Proposition 2."""
    scores = _validate_1d_finite(base_scores, "base_scores")
    y = _validate_1d_finite(labels, "labels")
    m_mask = np.asarray(modifiable_mask, dtype=bool)
    if len(y) != len(scores) or m_mask.ndim != 1 or len(m_mask) != len(scores):
        raise ValueError("base_scores, labels, and modifiable_mask must have equal 1D length")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary (0 or 1)")
    if not np.isfinite(q) or q < 0.0:
        raise ValueError(f"q must be finite and >= 0, got {q}")

    n = len(scores)
    if n == 0 or q == 0.0:
        return 0.0
    q_eff = min(float(q), float(n))
    m = float(y[m_mask].sum())
    r = min(q_eff, m)
    unchanged_scores = scores[~m_mask]
    unchanged_y = y[~m_mask]
    if len(unchanged_scores) == 0:
        return r
    c_val = float(top_q_weights(unchanged_scores, q_eff - r) @ unchanged_y)
    return r + c_val


def largest_remainder_quotas(
    fractional_quotas: Sequence[float],
    total_q: int,
    capacities: Sequence[int] | None = None,
) -> np.ndarray:
    """Convert fractional group quotas Q_j summing to integer Q via Largest Remainder (Hamilton).

    Provably guarantees sum_j q_j = total_q and |q_j - Q_j| < 1 strictly for every subgroup j.
    Note that when cutoff ties yield fractional Q_j, no integer queue can conserve fractional
    shares exactly; exact integer conservation holds whenever all Q_j are already integers
    or relative to an integer-rounded baseline.
    """
    fq = _validate_1d_finite(np.asarray(fractional_quotas, dtype=np.float64), "fractional_quotas")
    if total_q < 0:
        raise ValueError(f"total_q must be >= 0, got {total_q}")
    if np.any(fq < -1e-9):
        raise ValueError("fractional_quotas must be non-negative")
    fq = np.maximum(fq, 0.0)
    if abs(float(fq.sum()) - float(total_q)) > 1e-6:
        raise ValueError(f"sum(fractional_quotas)={fq.sum():.6f} != total_q={total_q}")

    floors = np.floor(fq + 1e-12).astype(np.int64)
    rem = fq - floors
    shortfall = int(total_q - int(floors.sum()))
    if shortfall < 0:
        raise ValueError("Floor sum exceeded total_q")

    if capacities is not None:
        caps = np.asarray(capacities, dtype=np.int64)
        if caps.ndim != 1 or len(caps) != len(fq):
            raise ValueError("capacities must be 1D and match fractional_quotas length")
        if np.any(caps < 0):
            raise ValueError("capacities must be non-negative")
        if int(caps.sum()) < total_q:
            raise ValueError(f"Total subgroup capacity {int(caps.sum())} < total_q={total_q}")
        if np.any(fq > caps + 1e-9) or np.any(floors > caps):
            raise ValueError("Fractional quota or initial floor exceeds subgroup capacity")
        eligible = np.flatnonzero(floors < caps)
    else:
        eligible = np.arange(len(fq))

    if shortfall > 0:
        if len(eligible) < shortfall:
            raise ValueError("Insufficient subgroup capacities to allocate total_q")
        # Descending fractional remainder; deterministic ascending group index tie-break
        order = sorted(eligible.tolist(), key=lambda j: (-float(rem[j]), j))
        for j in order[:shortfall]:
            floors[j] += 1

    assert int(floors.sum()) == int(total_q)
    assert np.all(np.abs(floors - fq) < 1.0)
    if capacities is not None:
        assert np.all(floors <= caps)
    return floors


def reserved_quota_allocation(
    base_scores: np.ndarray,
    repaired_scores: np.ndarray,
    group_ids: np.ndarray,
    q: float,
) -> np.ndarray:
    """Analytical fractional M-funder reserved-quota allocation (Proposition 3)."""
    bs = _validate_1d_finite(base_scores, "base_scores")
    rs = _validate_1d_finite(repaired_scores, "repaired_scores")
    if len(bs) != len(rs):
        raise ValueError("base_scores and repaired_scores must have equal length")
    groups = _validate_groups(group_ids, len(bs))

    base_w = top_q_weights(bs, q)
    out = np.zeros_like(base_w)
    for g in np.unique(groups):
        mask = groups == g
        q_g = float(base_w[mask].sum())
        out[mask] = top_q_weights(rs[mask], q_g)
        assert abs(float(out[mask].sum()) - q_g) < 1e-8
    return out


def reserved_quota_integer_allocation(
    base_scores: np.ndarray,
    repaired_scores: np.ndarray,
    group_ids: np.ndarray,
    q: int,
) -> Tuple[np.ndarray, Dict[object, int]]:
    """Operational integer M-funder reserved-quota queue using Largest-Remainder rounding.

    Returns a binary 0/1 selection mask summing to min(q, n) and the integer quota per group,
    guaranteeing |q_j - Q_j| < 1 relative to fractional baseline shares Q_j.
    """
    bs = _validate_1d_finite(base_scores, "base_scores")
    rs = _validate_1d_finite(repaired_scores, "repaired_scores")
    if len(bs) != len(rs):
        raise ValueError("base_scores and repaired_scores must have equal length")
    groups = _validate_groups(group_ids, len(bs))
    n = len(bs)
    q_int = min(int(q), n)
    if q_int < 0:
        raise ValueError(f"q must be >= 0, got {q}")

    base_w = top_q_weights(bs, float(q_int))
    uniq_g = np.unique(groups)
    frac_q = [float(base_w[groups == g].sum()) for g in uniq_g]
    caps = [int((groups == g).sum()) for g in uniq_g]
    int_q = largest_remainder_quotas(frac_q, q_int, capacities=caps)

    selected = np.zeros(n, dtype=bool)
    quota_map: Dict[object, int] = {}
    for g, k_g in zip(uniq_g, int_q.tolist()):
        quota_map[g.item() if hasattr(g, "item") else g] = k_g
        if k_g <= 0:
            continue
        idx = np.flatnonzero(groups == g)
        # Descending repaired score, deterministic ascending candidate index tie-break
        order = np.lexsort((idx, -rs[idx]))
        selected[idx[order[:k_g]]] = True
    assert int(selected.sum()) == q_int
    return selected, quota_map


def reserved_queue_ceiling(
    base_scores: np.ndarray,
    labels: np.ndarray,
    modifiable_mask: np.ndarray,
    group_ids: np.ndarray,
    q: float,
) -> float:
    """Exact group-wise oracle ceiling U_reserved^(M)(Q) from Proposition 3, Eq. (6)."""
    bs = _validate_1d_finite(base_scores, "base_scores")
    y = _validate_1d_finite(labels, "labels")
    m_mask = np.asarray(modifiable_mask, dtype=bool)
    groups = _validate_groups(group_ids, len(bs))
    if len(y) != len(bs) or m_mask.ndim != 1 or len(m_mask) != len(bs):
        raise ValueError("base_scores, labels, and modifiable_mask must have equal 1D length")

    base_w = top_q_weights(bs, q)
    total = 0.0
    for g in np.unique(groups):
        mask = groups == g
        q_g = float(base_w[mask].sum())
        total += attainable_queue_ceiling(bs[mask], y[mask], m_mask[mask], q_g)
    return total
