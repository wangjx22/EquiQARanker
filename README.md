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
