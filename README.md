# SCC-Repair: Core Reference Implementation and Verified Score-Replay Archive

Accompanying software and author-generated score-replay archive for:
**Ziru You**, *"SCC-Repair: Diagnosing and repairing missing-sender failures in Bitcoin anti-money laundering screening"*, submitted to *Journal of Information Security and Applications* (JISA).

## Repository Layout

```text
scc_repair/
├── LICENSE                         # MIT license
├── CITATION.cff                    # Machine-readable citation metadata
├── requirements.txt                # Core Python dependencies
├── scc_repair.py                   # Core library: iterative Tarjan SCC, external F(H),
│                                   #   iterative DFS baseline, uncapped & K-capped SCC-first,
│                                   #   Prop. 2 oracle ceiling, Prop. 3 fractional & Hamilton
│                                   #   integer reserved-quota allocation
├── elliptic2_preprocess.py         # Official Elliptic2 CSV -> incidence.npz & topology verifier
├── elliptic2_audit_and_replay.py   # Complete Elliptic2 score-archive verification, DFS audit,
│                                   #   Tables 3-6, 8-9, 10 (frozen) & cluster bootstraps
├── elliptic2_latency_benchmark.py  # Single-core iterative Tarjan topology-check benchmark
├── ibm_cycle_repair.py             # Label-blind end-of-window batch cyclic audit on IBM HI-Small
├── score_archive/                  # Checksummed author-generated Elliptic2 score-replay archive
│   ├── DATA_DICTIONARY.md          # Complete schema and provenance documentation
│   ├── SHA256SUMS.txt              # SHA-256 manifest covering all 147 archived files
│   ├── distinguishable_8_positives.csv  # Case-by-case table of the 8 F(H) != S(V) positives
│   ├── data/                       # Derived topology, splits, top-5 masks, shared-TX purge map
│   ├── reconstructions/frozen/     # Partition 1 & 2 baseline validation/test predictions (20 folds)
│   ├── restore/frozen/             # Frozen All/SCC/branch/99-shuffle predictions (20 folds)
│   ├── capped/frozen/              # Cap K=1, 2, 4 predictions across 5 tie orders (20 folds)
│   ├── tx_scores/                  # Strict transaction-isolated folds & frozen repairs (20 folds)
│   ├── donors/                     # 39-draw matched-exposure donor substitutions (20 folds)
│   └── focal/                      # Leading-funder matched control vs exclusion fits (40 folds)
└── tests/
    └── test_scc_repair.py          # Exhaustive small-graph, 4,000-node cycle, Hamilton rounding,
                                    #   per-candidate preprocessing, dynamic audit & IBM tests
```

## Quick Start (Zero External Raw Datasets Required)

Tested on Python 3.13.9 (`numpy 2.3.5`, `pandas 2.3.3`, `scipy 1.16.3`, `scikit-learn 1.7.2`, `pytest 9.0.2`).

```bash
pip install -r requirements.txt

# 1. Run full unit & stress test suite (<3 s)
pytest -v

# 2. Verify SHA-256 integrity and reproduce all core Elliptic2 tables from bundled score_archive/
#    (~25 s with --skip-dfs; ~60 s including full 20-order DFS audit on all 3,908 subgraphs)
python elliptic2_audit_and_replay.py --bundle-dir score_archive --verify-checksums

# 3. Reproduce Section 5.4 single-core iterative Tarjan latency benchmark on all 121,810 graphs (<5 s)
python elliptic2_latency_benchmark.py --bundle-data score_archive/data

# 4. Run self-contained synthetic smoke tests
python elliptic2_audit_and_replay.py --smoke        # <1 s
python elliptic2_latency_benchmark.py --smoke       # <1 s
python ibm_cycle_repair.py --smoke                  # ~1-2 min on CPU (20 DFS x 5-fold CV fits)
```

## Public Upstream Datasets & End-to-End Raw-Data Commands

Raw third-party datasets are NOT redistributed here and remain publicly available under their upstream licenses:
- **Elliptic2**: <https://github.com/MITIBMxGraph/Elliptic2> (`connected_components.csv`, `nodes.csv`, `edges.csv`, `background_edges.zip`, `background_nodes.zip`)
- **RevTrack**: <https://github.com/MITIBMxGraph/RevTrack>
- **Elliptic++**: <https://github.com/git-disl/EllipticPlusPlus>
- **IBM AML-Data (HI-Small)**: <https://github.com/IBM/AML-Data> (`HI-Small_Trans.csv`)

### 1. Elliptic2 Official CSV Preprocessing & Structural Verification (§4.1)

```bash
# Internal topology verification only (connected_components.csv, nodes.csv, edges.csv)
python elliptic2_preprocess.py --raw-dir /path/to/elliptic2_raw --out data/incidence.npz --internal-only

# Full per-candidate external boundary extraction (also reads background_edges.zip or .csv)
python elliptic2_preprocess.py --raw-dir /path/to/elliptic2_raw --out data/incidence.npz
```

### 2. IBM HI-Small End-of-Window Batch Cyclic Audit (Tables 12–13; ~6 min on CPU)

```bash
python ibm_cycle_repair.py --ibm-dir /path/to/IBM-HI-Small
```

## Exact Paper-to-Code Reproducibility Scope

This package clearly separates **exact score-archive replay** (recomputing metrics, validation $(\alpha, \beta, \tau)$ selection, Eq. (4) branch combinations, zero-shared-transaction assertions, queue allocations, and cluster bootstraps from archived author-generated fold probabilities without retraining neural models) from **end-to-end raw-data execution**:

| Paper Artifact | Execution Mode | Script / Archive |
|---|---|---|
| Proposition 1 & Algorithm 1 (Uncapped / Cap-$K$) | Unit-tested library | `scc_repair.py` + `tests/test_scc_repair.py` |
| Propositions 2–3 (Fractional + Hamilton integer) | Unit-tested library | `scc_repair.py` + `tests/test_scc_repair.py` |
| Section 4.1 Ledger Invariants (`121,810` graphs, `4,880` empty) | End-to-end from raw Elliptic2 CSVs | `elliptic2_preprocess.py` |
| Table 3 & Persistent Misses (`164`, `58`, `46` vs `43`) | Bundled score-archive replay | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Section 5.1 Iterative DFS Instability (20 orders + fixed ID) | Bundled topology audit | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Table 4 (Empty, Shuffled, All, SCC, Branch, Donors, Cap $K=1,2$, Tx-Isolated) | Bundled score-archive replay | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Table 5 ($F \subsetneq S$ Audit) & Table 6 (8-Positive Case Breakdown) | Bundled score-archive replay | `elliptic2_audit_and_replay.py` + `score_archive/distinguishable_8_positives.csv` |
| Table 8 (Leading-Funder Matched Control vs Exclusion) | Bundled score-archive replay | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Table 9 (Pooled, Skip, Reserved $M=1, 5$, Tx-Isolated + Hamilton check) | Bundled score-archive replay | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Table 10 (Frozen Rows), Fig. 4 Oracle Ceiling & Cluster Bootstraps | Bundled score-archive replay | `elliptic2_audit_and_replay.py --bundle-dir score_archive` |
| Section 5.4 Single-Core Topology-Check Latency (`121,810` graphs) | Bundled topology benchmark | `elliptic2_latency_benchmark.py --bundle-data score_archive/data` |
| Tables 12–13 (IBM HI-Small $2 \times 2 \times 2$, Amount-Free & Forward Frozen) | End-to-end from raw `HI-Small_Trans.csv` | `ibm_cycle_repair.py --ibm-dir ...` |

*Scope note:* End-to-end neural retraining of the upstream Buu and Kim path detector, RevTrack dual-role classifiers (Table 7/Section 5.2), five-funder exclusion refits (Fig. 2–3), retrained Table 10 comparators, and chronological Elliptic++ / IBM hourly LightGBM pipelines (Table 11) require upstream model training scripts and raw feature archives outside this lightweight core package.
