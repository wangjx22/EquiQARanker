# EquiPair-QA (`v2.4`) & EquiQARanker (`QA-B` `v1`)

**Strictly $\mathrm{SE}(3)$-Invariant All-Atom Interface Quality Assessment & Two-Scale Funnel-Renormalized Ranking for Antibody–Antigen Complexes.**

- **Technical Report & Full Benchmarks**: [docs/equipair_qa_v2_report.md](docs/equipair_qa_v2_report.md)
- **Frozen Checkpoints Manifest & Benchmark JSONs**: [results/v2/](results/v2/)

---

## `EquiPair-QA v2.4` Overview

`EquiPair-QA v2.4` upgrades `QA-B` (`v1`) from backbone-only force features to an all-atom $\mathrm{SE}(3)$-invariant architecture with zero ad-hoc clash thresholds:

1. **All-Atom Smooth Voronoi & Multipole Interface** (`src/dhn_jit/geometry/all_atom_voronoi.py`): Differentiable radial/angular kernels and $l \in \{0,1,2\}$ multipole interactions over 14-atom representations.
2. **Pocket-Cropped Pairformer & Distributional Heads** (`src/dhn_jit/models/equipair_qa.py`): Triangle multiplicative/attention updates, distributional distance & bidirectional iLDDT heads (`use_dist_heads=True`), and saturating thermodynamic priors (`thermo_v23`).
3. **Two-Scale Funnel-Renormalized Potential (`v2.4`)**: Pose-coherence order parameter $s_{\min} = \min_{i \neq j} K_{\text{pose}}(x_i, x_j)$ (`compute_funnel_coherence`) continuously interpolates between macro multi-epitope selection and micro single-funnel refinement (`combine_two_scale_scores`), paired with $s_{\min}$-gated Boltzmann + PageRank basin pooling (`score_pool_boltzmann`).
4. **Strict Mode Separation & Numerical Precision**:
   - `EquiPair-QA-Struct` (`use_cofold_conf=False`): zero co-folding confidence inputs.
   - `EquiPair-QA-Unified`: calibrated modality-normalized confidence fusion (`_psi_plddt`).
   - Evaluated in strict IEEE-754 FP32 (`allow_tf32=False`) to avoid TensorCore TF32 cancellation in `torch.cdist` (`max_abs_diff = 2.34e-5`, `0` Top-1 flips across 32 live complexes).

### `v2.4` Benchmark Summary (`Top1 DockQ (Spearman ρ)`)

| Method | `AF3-Dedup-430` (n=430) | `AF3-Ext-Val` (n=77) | `DeepRank-Ab-AF3-60` (n=60) | `Locked-Test(519)` (n=519) | `Val(68)` (n=68) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EquiPair_QA_Unified_Boltz` (v2.4)** | **0.3925** (+0.0370) | **0.4212** (+0.1753) | **0.4161** (**+0.2404**) | 0.7682 (+0.3019) | 0.7990 (+0.3975) |
| **`EquiPair_QA_Struct_Boltz` (v2.4)** | 0.3917 (+0.0498) | 0.4181 (+0.1597) | 0.4071 (+0.1835) | 0.7762 (+0.3241) | **0.8021** (+0.4059) |
| **`EquiPair_QA_Struct` (v2.4 raw)** | 0.3916 (+0.0486) | 0.4180 (+0.1442) | 0.3674 (+0.1668) | **0.7816** (**+0.3301**) | **0.8021** (**+0.4080**) |
| `QA_B_v1` | 0.3906 (+0.0470) | 0.3942 (+0.0039) | 0.3400 (+0.1101) | 0.7640 (+0.2631) | 0.7867 (+0.3002) |
| `DeepRank_Ab_EGNN` | 0.3955 (+0.0305) | 0.4100 (+0.0662) | **0.4248** (+0.1406) | 0.7511 (+0.1768) | 0.7444 (+0.1406) |
| `AbPoolRank_matched` | **0.3957** (+0.0930) | 0.4016 (+0.2182) | 0.3561 (+0.1682) | 0.7085 (-0.1087) | 0.7368 (-0.0078) |
| `ABAG_Rank_noESM` | 0.3921 (+0.0399) | 0.4147 (+0.0883) | — | — | — |
| `af3_ranking_score` / `official_rank` | 0.3863 (+0.0683) | 0.4088 (+0.0747) | 0.3109 (+0.0094) | — | — |

### Reproduction & Training Workflow (`scripts/v2/`)

```bash
# 1. Run unit tests (SE(3) invariance, batch parity, two-scale funnel renormalization)
PYTHONPATH=src python3 -m pytest -v tests

# 2. Build zero-leakage all-atom splits & ESM-2 cache
PYTHONPATH=src python3 scripts/v2/build_all_atom_splits.py ...
PYTHONPATH=src python3 scripts/v2/extract_esm2_cache.py ...

# 3. Train EquiPair-QA (macro/micro, Struct or Unified with --use_cofold_conf)
PYTHONPATH=src python3 scripts/v2/train_equipair_qa.py \
  --train_splits edm:splits/edm_v8_clean_train_allatom.pt:1.0,af3:splits/af3_ext_train_allatom.pt:1.0 \
  --esm_cache caches/esm2_seq_cache.pt \
  --val_af3 splits/af3_ext_val_allatom.pt \
  --val_edm splits/val68_allatom.pt \
  --use_thermo_prior --out_dir runs/Struct_v23_Seed42

# 4. Calibrate Two-Scale Boltzmann pooling via 5-fold antigen-cluster CV (on non-locked AF3-Ext-Val)
PYTHONPATH=src python3 scripts/v2/calibrate_boltzmann.py \
  --val_pt splits/af3_ext_val_allatom.pt --esm_cache caches/esm2_seq_cache.pt \
  --ckpts "<macro_ckpts>" --micro_ckpts "<micro_ckpts>" --out_json boltz_struct_v24.json

# 5. Evaluate external baselines & EquiPair-QA v2.4 in strict FP32
PYTHONPATH=src python3 scripts/v2/run_external_baselines.py ...
PYTHONPATH=src python3 scripts/v2/run_deeprank_ab_baseline.py ...
PYTHONPATH=src python3 scripts/v2/eval_all_benchmarks.py ...
```

---

## Legacy `EquiQARanker` (`EquiQA-Rank` / `QA-B` `v1`)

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
