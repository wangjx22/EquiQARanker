# EquiQARanker (`EquiQA-Rank` / `QA-B`)

**Strictly $\mathrm{SE}(3)$-Invariant Equilibrium-Physics & Force-Norm Quality Assessment for Antibody–Antigen Complexes.**

`EquiQARanker` (**`QA-B`**, **432,259 parameters**) scores predicted antibody–antigen backbone conformations without ground-truth references or external MSA confidence features, serving both as a standalone multi-decoy ranker and as the certified step-size judge ($Q_\theta$) inside [`ABAGRefiner`](https://github.com/wangjx22/ABAGRefiner).

---

## Architecture Highlights

1. **Strictly $\mathrm{SE}(3)$-Invariant Per-Residue Representation (67D) + Global Summary (32D)**:
   - Local-frame projections ($R_i^\top \mathbf{f}_i$) of frozen `ProteinMPNN` complex/monomer likelihood gradients and differentiable CrysA 5-atom steric repulsion gradients ($\mathbf{f}_{\mathrm{cpx}}, \mathbf{f}_{\mathrm{dlb}}, \mathbf{f}_{\mathrm{clash}}$), encoded via `log1p`, `asinh`, force-pair cosines, and 4D clash statistics.
   - Backbone stereochemistry $(\phi, \psi, \omega)$, peptide-bond errors, packing densities, and 16D cross-chain $\mathrm{C}_\beta$ distance RBF.
   - **Antigen-identity blindness**: masks all 18 standard non-Gly/Pro amino-acid identities and uses only geometric role flags (`is_ab, is_ag, cdr, iface, is_gly, is_pro`) to prevent antigen memorization.
   - Pooled 32D global thermodynamic/clash equilibrium vector concatenated at readout.
2. **Regularized Structural Bottleneck (`use_mpnn_hv=True`)**:
   - Projects normalized frozen `ProteinMPNN` encoder features (`128D → 16D`, `LayerNorm`, `Dropout=0.35`) to inject chemical microenvironment cues without overfitting novel antigens.
3. **Pocket-Scoped Message Passing & 4-Region Attention Readout**:
   - Operates on a $16\,\text{\AA}$ interface pocket ($M \le 256$, $k_{\mathrm{intra}}{=}16, k_{\mathrm{inter}}{=}20$, 129D edge invariants) with 3 `EquiFrameBlock` layers (`hidden=96`, 4 heads, `edge_dim=32`), 4-region attention pooling (Ab interface, Ag interface, full interface, pocket), and scalar + auxiliary ($\widehat{\mathrm{DockQ}}_{F_1}, \widehat{\mathrm{iRMSD}}$) heads.
4. **Anti-Goodhart Ranking Objective & Adversarial Hard Negatives**:
   - Trained with ListNet + Pair-Margin (`2.0`) + Calibration (`0.25`) losses against `y_target = dockq_f1 + 0.50*dockq - 0.15*irmsd - 0.02*lrmsd - 0.08*bb_clash_30 - 0.50*ca_clash_36`, augmented with inward-crush clash traps (`Null_{0.4, 0.7, 1.0}`) and random $\mathrm{SE}(3)$ perturbations.

---

## Verified Benchmark Results (`QA-B`, `u=800`)

| Benchmark | Method (`Top-1`) | $\mathrm{DockQ}$ ($\Delta$ vs Mean) | $\mathrm{DockQ}_{F_1}$ | $\mathrm{iRMSD}$ (\AA) | $\mathrm{BB30}$ ($\downarrow$) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Val(68)** ($K{=}10$) | Input Mean-10 | `0.6519` | `0.6433` | `1.2266` | `0.282` | 100% rejection on clash-increasing `Null_{0.4/0.8}` |
| **Val(68)** ($K{=}10$) | **`QA-B`** | **`0.7437` (`+0.0918`)** | **`0.7283`** | **`0.9856`** | `0.044` | `Val-Novel(18)`: `0.7156` (`+0.0921`); $\rho_{F_1}=+0.317$ |
| **Locked Test(519)** ($K{=}10$) | MPNN `ll_cpx_union` | `0.6807` (`+0.0288`) | `0.6596` | `1.1760` | `0.412` | Zero-shot MPNN worsens clashes (`0.400 → 0.412`) |
| **Locked Test(519)** ($K{=}10$) | **`QA-B`** | **`0.7053` (`+0.0534`)** | **`0.6887`** | **`1.0898`** | **`0.118`** | $p=6.55\times 10^{-31}$; $-71\%$ `BB30`, $-74\%$ `CA36` |
| **AF3-Dedup-430** ($K{=}5$, zero-shot) | AF3 `ranking_score` | `0.3555` (`+0.0015`) | --- | `8.3112` | `0.672` | Native AF3 score uses ipTM/pAE |
| **AF3-Dedup-430** ($K{=}5$, zero-shot) | **`QA-B`** | **`0.3587` (`+0.0046`)** | --- | `8.5208` | **`0.147`** | $-78\%$ `BB30`; beats AF3 score on `StrictDisjoint(351)` & `NovelAg(291)` |

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
```

### Usage Example

```python
from dhn_jit.models.equiqa_ranker import EquiQARanker

model = EquiQARanker(
    hidden_size=96,
    depth=3,
    num_heads=4,
    edge_dim=32,
    use_mpnn_hv=True,
    mpnn_hv_dim=128,
    mpnn_hv_bottleneck=16,
    mpnn_hv_drop=0.35,
    use_set_rank=False,
)
print(f"EquiQARanker QA-B params: {sum(p.numel() for p in model.parameters()):,}")
```

### Variant & Codename Reference

| Variant | Configuration | Role |
| :--- | :--- | :--- |
| **`QA-A`** | `use_mpnn_hv=False, use_set_rank=False` | Pure 46D physics forces + 67D invariant pocket graph |
| **`QA-B`** *(flagship)* | `use_mpnn_hv=True (128D → 16D, drop=0.35), use_set_rank=False` | Locked single-structure scorer & `gated_v3` judge (`432,259` params) |
| **`QA-C` / `QA-BC`** | `use_set_rank=True` | Cross-decoy Set-Attention ablation variants |

### Scripts

- `scripts/extract_mpnn_force_cache.py` & `scripts/extract_synth_neg_cache.py`: Extract 46D local-frame physical forces, `h_V` priors, and adversarial clash negatives.
- `scripts/train_equiqa_rank.py`: Train `QA-A`, `QA-B`, or `QA-C` with anti-Goodhart listwise/pairwise losses.
- `scripts/eval_force_equi_qa_locked_test.py` & `scripts/eval_af3_external_benchmark.py`: Evaluate ranking and gated refinement on `Locked Test(519)` and `AF3-Dedup-430`.

---

## DynEquiScorer (RC3): Dynamics-Guided SE(3)-Invariant Interface Scoring

**`DynEquiScorer`** extends `EquiQARanker (QA-B)` from single-snapshot static equilibrium scoring to **dynamics-guided persistence & inconsistency scoring**, pairing a residual dynamics gate (`use_residual_dyn=True`) with radial-snap **zero-clash wrong-epitope negatives** (`zeroclash_wrong`, `BB30=0.0000`) and the **`rc3_sharp_v2`** calibrated ranking objective.

![DynEquiScorer Architecture](docs/dyn_equi_scorer_framework.png)

### Key Innovations Beyond `QA-B`

1. **Vectorized Biophysical Potentials & 6-Axis Canonical Thermal-Agitation Probe** ([`src/dhn_jit/models/dyn_equi_scorer.py`](src/dhn_jit/models/dyn_equi_scorer.py)):
   - Computes batched Split-LJ attraction/repulsion, directional cross-chain `N-H···O=C` backbone H-bonds ([`src/dhn_jit/models/baker_biophys_potentials.py`](src/dhn_jit/models/baker_biophys_potentials.py)), local surface-normal complementarity, and a deterministic 6-axis thermal-agitation persistence probe (`±0.35 Å` normal shift, `±2.5°` tilt around `(R_canon, piv_ag)`), expanding node/edge/global invariants by `+8D / +7D / +16D`.
2. **Persistence–Inconsistency Decoupled Readout & Residual Dynamics Gate**:
   - Predicts per-edge contact persistence `w_ij ∈ (0, 1)` supervised by thermal probe survival, pooling thermally stable contacts (`z_int`) alongside **physical–thermal inconsistency** (`z_inc`, weighting `f_static · (1 − w_ij)` to flag static-tight yet thermally fragile wrong-epitope traps), fused via `μ = s_base + α · s_dyn`.
3. **Zero-Clash Wrong-Epitope Negatives (`BB30=0`) & `rc3_sharp_v2` Calibration**:
   - Radial contact-snap generation (`60°–160°` antigen rotation, `avg_BB30=0.0000`) prevents shortcut clash detection ([`scripts/gen_zeroclash_wrong.py`](scripts/gen_zeroclash_wrong.py)).
   - Capped-margin pairwise ranking (`Δy ≤ 0.55`) + cross-complex global anchor (`0.35`) + heteroscedastic Gaussian NLL (`σ`) reduces `AF3-Dedup-430` `ECE@0.23` from `0.527` (`QA-B`) to **`0.055`**.

### Verified Single-Pass Blind Holdout Benchmarks (`Val(68)`-Locked, `ties=0`)

| Model | Params (Trainable) | `Test(519)` Raw Top-1 DockQ | `Test(519)` Refined (`m_gated`) | `AF3-430` Top-1 DockQ (0 AF3 conf) | `AF3-430` `csv_DockQ` | `AF3-430` `Nov291` / `VHH41` | `AF3-430` `ECE@0.23` (`p_ind`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Input Mean (`K=10` / `K=5`) | — | `0.6519` | `0.6569` | `0.3541` | `0.3864` | — | — |
| AF3 Native `ranking_score` | — | — | — | `0.3555` | `0.3865` | `0.3794` / `0.3206` | — |
| `QA-B` (`EquiQARanker`) | `432.3K` | `0.7053` | `0.7103` | `0.3587` | `0.3907` | `0.3857` / `0.3306` | `0.527` |
| **`RC3_Single_Full`** (`W2_full`) | `662.1K` | `0.7087` | `0.7135` | `0.3584` | `0.3907` | `0.3854` / `0.3303` | `0.059` |
| **`RC3_PurePhys_Single`** (`use_mpnn_hv=False`) | `1,421.8K` | `0.6770` | `0.6814` | `0.3609` | `0.3925` | **`0.3909`** / `0.3189` | `0.189` |
| **`RC3_Ens6_Full_IPA`** (`3×Base + 3×IPA128`) | `6.26M` total | **`0.7117`** | **`0.7174`** | **`0.3611`** | **`0.3943`** | `0.3888` / **`0.3356`** | **`0.055`** |

Full metrics across all 26 training runs and Wave-2 controlled ablations are stored in [`results/rc3_overnight_summary_20261214.json`](results/rc3_overnight_summary_20261214.json).

### RC3 Pipeline Scripts

- [`scripts/precache_rc3_dynamics.py`](scripts/precache_rc3_dynamics.py): Build metastable negative pools and read-only blind-eval caches (`Test519` & `AF3-Dedup-439`).
- [`scripts/gen_zeroclash_wrong.py`](scripts/gen_zeroclash_wrong.py): Generate radial-snap zero-clash (`BB30=0`) wrong-epitope negatives.
- [`scripts/train_rc3_dynamics_qa.py`](scripts/train_rc3_dynamics_qa.py): Train `DynEquiScorer` with `rc3_sharp_v2` on `Train(833)` & `Val(68)`.
- [`scripts/select_rc3_val_champions.py`](scripts/select_rc3_val_champions.py): Strict `Val(68)`-only single & ensemble champion selection.
- [`scripts/eval_rc3_blind_benchmarks.py`](scripts/eval_rc3_blind_benchmarks.py): Single-pass blind evaluation on Raw & Refined pools with `Val(68)` extreme-value calibration and paired bootstrap tests.
