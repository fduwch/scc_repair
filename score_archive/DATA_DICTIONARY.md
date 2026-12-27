# Elliptic2 Score-Replay Archive Data Dictionary

This archive contains author-generated graph-topology indices, split manifests, transaction-isolation maps, and frozen-model probability predictions required to independently verify Tables 3, 4, 5, 6 (8-case distinguishable breakdown), 8, 9, and Table 10 (frozen rows), Section 5.1 DFS instability, Section 5.4 latency, Fig. 4 oracle queue ceilings, and all paired cluster-bootstrap intervals.

**Upstream data policy:** This archive redistributes **zero** raw 43-dimensional Elliptic2 entity feature tables (`background_nodes.zip`) or raw background transaction tables (`background_edges.zip`). All raw Elliptic2 CSVs remain publicly available under the upstream MITIBMxGraph license at <https://github.com/MITIBMxGraph/Elliptic2>.

## Directory Structure and Schemas

### `data/` (5 files)
- `incidence.npz`: Derived internal subgraph topology and external sender incidence over all 121,810 Elliptic2 subgraphs (reconstructible from official CSVs via `elliptic2_preprocess.py`):
  - `group` `(444521, int32)`: subgraph index `[0..121809]` of each internal vertex.
  - `u`, `v` `(367137, int32)`: directed internal transfer endpoints (local vertex indices).
  - `sg`, `si` `(400469, int32)`: unique `(subgraph_index, compact_sender_index)` external sender incidences.
  - `sORD`, `sSCC` `(400469, bool)`: membership in `ORD_in(H)` and `F(H) = S(I(H))`.
  - `snode`, `sind` `(444064, int32)`: internal recipient vertex and parent `(sg, si)` incidence index.
  - `src0` `(121810, bool)`: indicator that `{v : deg^-_H(v) == 0}` is empty.
- `replay.npz`: Subgraph-level labels, cohort indicators, and primary-sender cluster assignments:
  - `y` `(121810, int8)`: binary suspicious label (`2,763` positives total; `2,199` in main 10-fold pool).
  - `cc` `(121810, int64)`: official Elliptic2 `ccId`.
  - `pool` `(121810, bool)`: main 97,448-subgraph 10-fold evaluation cohort.
  - `miss` `(121810, bool)`: empty ordinary-sender indicator (`4,880` total; `3,908` in main pool).
  - `cyclic` `(121810, bool)`: indicator of at least one non-trivial internal SCC.
  - `different` `(121810, bool)`: indicator of `F(H) != S(V)` (`631` in main pool empty cohort, `8` positives).
  - `lead` `(121810, bool)`: membership in leading external funder cohort (`590` main-pool positives).
  - `major` `(121810, int32)`: deterministic primary-sender cluster ID (`818` clusters on main pool).
  - `g`, `s`, `scc`, `fallback` `(400469,)`: aligned sender incidence flags.
- `ranked.npz`: Training-selected top-5 external funders (`best`, `actors`, and `(5, 121810)` boolean role masks `s`, `r`, `v`).
- `tasks.npz`: Stratified outer 10-fold train/val/test row indices for Partition 1 (`bk0..9`), Partition 2 (`alt0..9`), transaction-isolated folds (`tx0..9`), RevTrack split (`rt`), and held-out remainder (`outside_te`).
- `purge.npz`: Cross-subgraph shared transaction-ID incidence map (`row`, `tx` across all `42,905` shared transaction IDs) and leading-funder role masks (`s`, `r`, `v`), enabling executable zero-shared-transaction assertions.

### `reconstructions/frozen/` (20 files: `bk0..9.npz`, `alt0..9.npz`)
Complete unmodified Buu and Kim reconstructions for both 10-fold partitions. Each file stores:
- `va`, `te`: validation and test row indices.
- `weights`: validation-AP-selected mixture weights `(alpha, beta, ...)`.
- `v_RF`, `v_DS`, `v_Path`, `v_Complete`, `c_Complete`: validation branch probabilities and validation-F1 threshold (allowing independent re-verification of `alpha`, `beta`, and `c_Complete`).
- `p_RF`, `p_DS`, `p_Path`, `p_Complete`: test branch and combined probabilities.

### `restore/frozen/` (20 files: `bk0..9.npz`, `alt0..9.npz`)
Frozen-model zero-retraining interventions on each fold's empty-sender test subset (`rows`):
- `original`, `cutoff`: unmodified combined scores and fold threshold.
- `fallback`, `fallback_rf`, `fallback_ds`, `fallback_n`: all-sender `$S(V)$` combined/branch probabilities and sender counts.
- `scc`, `scc_rf`, `scc_ds`, `scc_n`: SCC-Repair `$F(H)$` combined/branch probabilities and sender counts.
- `permuted` `(99, |rows|)`: 99 cardinality-matched within-fold sender-set shuffles.

### `capped/frozen/` (20 files: `bk0..9.npz`, `alt0..9.npz`)
Per-candidate lookup-budget evaluations (`K = 1, 2, 4`) across five deterministic tie-break orders:
- `uniform1/2`, `frequency1/2`, `allfirst1/2` `(5, |rows|)`: combined scores for Uniform, Frequency, and SCC-first priority.
- `count_all`, `count_scc`, `count_frequency1/2`, `count_allfirst1/2`: distinct per-fold sender lookup counts; `n_all`, `n_core`: per-candidate external sender counts.

### `tx_scores/` (20 files: `bk0..9__original.npz`, `alt0..9__original.npz`)
Strict transaction-isolated 10-fold reconstructions and frozen repairs where every training and validation candidate sharing any transaction identifier with the test fold has been purged. Schema combines `tr`, `va`, `te`, validation/test branch scores, `cutoff`, and frozen `fallback` / `scc` probabilities.

### `donors/` (20 files: `bk0..9.npz`, `alt0..9.npz`)
39-draw matched-activity and binary-exposure donor substitutions on eligible empty-sender test candidates (`rows`, `exposure_ok`, `fallback`, `exposure` `(39, |rows|)`, `cutoff`).

### `focal/` (40 files: `match_{bk,alt}{0..9}.npz`, `omit_{bk,alt}{0..9}.npz`)
Controlled leading-funder exclusion (`omit_*`) and size/class/empty-sender matched controls (`match_*`) over transaction-purged folds, containing `tr`, `va`, `te`, branch scores, `cutoff`, and frozen `fallback` / `scc` probabilities (Table 8).

### `distinguishable_8_positives.csv`
Case-by-case table of all 8 structurally distinguishable positives (`F(H) != S(V)`) across Partitions 1 and 2, recording `ccId`, fold, leading-funder membership, `|F(H)|`, `|S(V)|`, threshold, empty/all/SCC scores, probability deltas, and binary detection outcomes.

### `SHA256SUMS.txt`
SHA-256 checksums for every data and metadata file in `score_archive/`. Verify with `python elliptic2_audit_and_replay.py --bundle-dir score_archive --verify-checksums`.
