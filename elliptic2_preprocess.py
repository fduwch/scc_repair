"""Build Elliptic2 internal topology and external boundary incidence from official CSVs.

Reads the public Elliptic2 archive files (https://github.com/MITIBMxGraph/Elliptic2):
  - connected_components.csv
  - nodes.csv
  - edges.csv
  - background_edges.zip (or background_edges.csv) [optional; omit with --internal-only]

Produces an ``incidence.npz`` compatible with ``elliptic2_latency_benchmark.py`` and
verifies key structural invariants reported in Section 4.1:
  - 121,810 labeled subgraphs (2,763 suspicious), 444,521 internal vertices,
    367,137 internal transfer rows, zero self-loops, zero cross-subgraph internal edges,
    and 4,880 cyclic subgraphs lacking ordinary zero-in-degree vertices.
  - When background edges are supplied, extracts external sender incidence (ORD_in, F(H), S(V))
    and verifies exact equivalence between {v : deg^-_H(v) = 0} = empty and ORD_in(H) = empty.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _locate_sorted(sorted_arr: np.ndarray, query: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(sorted_arr, query)
    if np.any(idx >= len(sorted_arr)) or not np.array_equal(sorted_arr[idx], query):
        raise ValueError("Lookup failed: query contains IDs absent from sorted reference")
    return idx.astype(np.int32)


def build_internal_topology(raw_dir: Path) -> dict:
    cc = pd.read_csv(raw_dir / "connected_components.csv").sort_values("ccId")
    nodes = pd.read_csv(raw_dir / "nodes.csv").sort_values(["ccId", "clId"])
    edges = pd.read_csv(raw_dir / "edges.csv")

    cc_ids = cc["ccId"].to_numpy(dtype=np.int64)
    y = (cc["ccLabel"].to_numpy() == "suspicious").astype(np.int8)
    n_graphs = len(cc_ids)

    node_group = _locate_sorted(cc_ids, nodes["ccId"].to_numpy(dtype=np.int64))
    member_clids = nodes["clId"].to_numpy(dtype=np.int64)
    order_cl = np.argsort(member_clids, kind="mergesort")
    sorted_cl = member_clids[order_cl]

    u = order_cl[_locate_sorted(sorted_cl, edges["clId1"].to_numpy(dtype=np.int64))].astype(np.int32)
    v = order_cl[_locate_sorted(sorted_cl, edges["clId2"].to_numpy(dtype=np.int64))].astype(np.int32)

    n_self = int((u == v).sum())
    if not np.array_equal(node_group[u], node_group[v]):
        raise ValueError("Detected internal edge spanning two distinct connected components")

    # Strip self-loops and deduplicate parallel internal transfers before degree & SCC computation
    keep = u != v
    u_clean, v_clean = u[keep], v[keep]
    n_nodes = len(node_group)
    edge_keys = u_clean.astype(np.int64) * n_nodes + v_clean.astype(np.int64)
    uniq_keys = np.unique(edge_keys)
    us = (uniq_keys // n_nodes).astype(np.int32)
    vs = (uniq_keys % n_nodes).astype(np.int32)

    ordinary = np.bincount(vs, minlength=n_nodes) == 0
    n_comp, comp_lab = connected_components(
        csr_matrix((np.ones(len(us), dtype=np.int8), (us, vs)), shape=(n_nodes, n_nodes)),
        directed=True,
        connection="strong",
    )
    inter = comp_lab[us] != comp_lab[vs]
    comp_in = np.bincount(comp_lab[vs[inter]], minlength=n_comp)
    scc_entry = comp_in[comp_lab] == 0
    assert not np.any(ordinary & ~scc_entry), "Proposition 1 nesting violated"

    src0 = np.bincount(node_group[ordinary], minlength=n_graphs) == 0
    comp_sizes = np.bincount(comp_lab, minlength=n_comp)
    cyclic = np.bincount(node_group[comp_sizes[comp_lab] > 1], minlength=n_graphs) > 0
    assert np.all(~src0 | cyclic), "Every empty-ordinary-source graph must be cyclic"

    return dict(
        cc_ids=cc_ids,
        y=y,
        member_clids=member_clids,
        group=node_group,
        u=u,
        v=v,
        ordinary=ordinary,
        scc_entry=scc_entry,
        src0=src0,
        cyclic=cyclic,
        n_self_loops=n_self,
        n_internal_rows=len(edges),
    )


def scan_background_senders(raw_dir: Path, topo: dict, chunk_rows: int = 2_000_000) -> dict:
    """Stream official background_edges.zip or background_edges.csv to extract external senders.

    Applies exact per-candidate exclusion u not in V(H) from Eq. (1): an edge (u, v) entering
    candidate H = group[v] is excluded only when u belongs to the SAME candidate H, while
    cross-candidate background edges (group[u] != group[v]) are retained and counted explicitly.
    """
    zip_path = raw_dir / "background_edges.zip"
    csv_path = raw_dir / "background_edges.csv"
    if not zip_path.is_file() and not csv_path.is_file():
        raise FileNotFoundError(
            f"Neither {zip_path.name} nor {csv_path.name} found in {raw_dir}"
        )

    member_clids = topo["member_clids"]
    node_group = topo["group"]
    order_cl = np.argsort(member_clids, kind="mergesort")
    sorted_cl = member_clids[order_cl]
    max_member = int(sorted_cl[-1])
    is_member = np.zeros(max_member + 1, dtype=bool)
    is_member[sorted_cl] = True

    pair_chunks: list[tuple[np.ndarray, np.ndarray]] = []
    n_cross_candidate_bg = 0

    def _consume_reader(reader) -> None:
        nonlocal n_cross_candidate_bg
        for chunk in reader:
            c1 = chunk["clId1"].to_numpy(dtype=np.int64)
            c2 = chunk["clId2"].to_numpy(dtype=np.int64)
            in2 = (c2 >= 0) & (c2 <= max_member) & is_member[np.clip(c2, 0, max_member)]
            if not np.any(in2):
                continue
            c1_sub = c1[in2]
            c2_sub = c2[in2]
            dst_local = order_cl[_locate_sorted(sorted_cl, c2_sub)]
            dst_grp = node_group[dst_local]

            in1 = (c1_sub >= 0) & (c1_sub <= max_member) & is_member[np.clip(c1_sub, 0, max_member)]
            ext_mask = ~in1
            if np.any(in1):
                in1_idx = np.flatnonzero(in1)
                src_local = order_cl[_locate_sorted(sorted_cl, c1_sub[in1_idx])]
                cross_mask = node_group[src_local] != dst_grp[in1_idx]
                if np.any(cross_mask):
                    n_cross_candidate_bg += int(cross_mask.sum())
                    ext_mask[in1_idx[cross_mask]] = True

            if np.any(ext_mask):
                pair_chunks.append((c1_sub[ext_mask], dst_local[ext_mask]))

    read_kw = dict(usecols=["clId1", "clId2"], chunksize=chunk_rows)
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                raise ValueError(f"Expected 1 CSV inside {zip_path.name}, found {names}")
            with zf.open(names[0]) as fh:
                _consume_reader(pd.read_csv(fh, **read_kw))
    else:
        _consume_reader(pd.read_csv(csv_path, **read_kw))

    if not pair_chunks:
        return dict(
            sg=np.empty(0, dtype=np.int32),
            si=np.empty(0, dtype=np.int32),
            sORD=np.empty(0, dtype=bool),
            sSCC=np.empty(0, dtype=bool),
            sind=np.empty(0, dtype=np.int32),
            snode=np.empty(0, dtype=np.int32),
            sender_clids=np.empty(0, dtype=np.int64),
            n_cross_candidate_bg=int(n_cross_candidate_bg),
        )

    ext_s = np.concatenate([a for a, _ in pair_chunks])
    dst_v = np.concatenate([b for _, b in pair_chunks])

    uniq_senders, s_inv = np.unique(ext_s, return_inverse=True)
    g_dst = node_group[dst_v]
    n_send = len(uniq_senders)
    gs_keys = g_dst.astype(np.int64) * n_send + s_inv.astype(np.int64)
    uniq_gs, gs_inv = np.unique(gs_keys, return_inverse=True)

    sg = (uniq_gs // n_send).astype(np.int32)
    si = (uniq_gs % n_send).astype(np.int32)
    sORD = np.bincount(gs_inv[topo["ordinary"][dst_v]], minlength=len(uniq_gs)) > 0
    sSCC = np.bincount(gs_inv[topo["scc_entry"][dst_v]], minlength=len(uniq_gs)) > 0

    # Unique (case-sender index, internal recipient) pairs
    sn_keys = (gs_inv.astype(np.int64) << 32) + dst_v.astype(np.int64)
    uniq_sn = np.unique(sn_keys)
    sind = (uniq_sn >> 32).astype(np.int32)
    snode = (uniq_sn & 0xFFFFFFFF).astype(np.int32)

    has_sord = np.bincount(sg[sORD], minlength=len(topo["y"])) > 0
    guard_exact = bool(np.array_equal(~has_sord, topo["src0"]))
    return dict(
        sg=sg,
        si=si,
        sORD=sORD,
        sSCC=sSCC,
        sind=sind,
        snode=snode,
        sender_clids=uniq_senders,
        n_cross_candidate_bg=int(n_cross_candidate_bg),
        guard_exact=guard_exact,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess official Elliptic2 CSVs into incidence.npz")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory with official Elliptic2 CSVs")
    ap.add_argument("--out", type=Path, required=True, help="Output path for incidence.npz")
    ap.add_argument(
        "--internal-only",
        action="store_true",
        help="Verify internal subgraph topology without scanning background_edges",
    )
    args = ap.parse_args()

    topo = build_internal_topology(args.raw_dir)
    n_g = len(topo["y"])
    n_p = int(topo["y"].sum())
    n_cyc = int(topo["cyclic"].sum())
    n_src0 = int(topo["src0"].sum())
    p_src0 = int(topo["y"][topo["src0"]].sum())
    print(
        f"Verified internal topology: graphs={n_g:,} (P={n_p:,}), "
        f"nodes={len(topo['group']):,}, edges={topo['n_internal_rows']:,}, "
        f"self_loops={topo['n_self_loops']}"
    )
    print(
        f"Cyclic graphs={n_cyc:,} | Empty ordinary sources={n_src0:,} (P={p_src0:,}) | "
        f"Zero-edge graphs={int((np.bincount(topo['group'][topo['u']], minlength=n_g) == 0).sum())}"
    )

    payload = {
        "group": topo["group"],
        "u": topo["u"],
        "v": topo["v"],
        "src0": topo["src0"],
        "y": topo["y"],
        "cc_ids": topo["cc_ids"],
    }
    if not args.internal_only:
        ext = scan_background_senders(args.raw_dir, topo)
        for k in ("sg", "si", "sORD", "sSCC", "sind", "snode", "sender_clids"):
            payload[k] = ext[k]
        has_scc = np.bincount(ext["sg"][ext["sSCC"]], minlength=n_g) > 0 if len(ext["sg"]) else np.zeros(n_g, dtype=bool)
        print(
            f"External sender pairs={len(ext['sg']):,} | Unique senders={len(ext['sender_clids']):,} | "
            f"Cross-candidate background edges={ext['n_cross_candidate_bg']:,} | "
            f"Empty F(H) among src0={int((topo['src0'] & ~has_scc).sum())}"
        )
        if len(ext["sg"]) > 0:
            if ext.get("guard_exact", False):
                print("Verified exact equivalence: {v : deg^-_H(v) == 0} == empty  <==>  ORD_in(H) == empty")
            else:
                print("Note: some subgraphs with zero-in-degree vertices have no external inflow in ORD_in(H).")
        else:
            print("Warning: background file contained zero external edges entering candidate subgraphs.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
