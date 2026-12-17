"""All-atom CAPRI DockQ/iRMSD/LRMSD/fnat/clash metrics, symmetry alignment, CDR coding, and dense geometric targets."""
from __future__ import annotations

import itertools
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from dhn_jit.data.all_atom_io import AA3_TO_IDX, AllAtomComplex, RESTYPE_ATOM14_NAMES
from dhn_jit.models.equipair_qa import DIST_ERR_BIN_EDGES

AA_IDX_TO_1: Dict[int, str] = {
    0: "A", 1: "C", 2: "D", 3: "E", 4: "F",
    5: "G", 6: "H", 7: "I", 8: "K", 9: "L",
    10: "M", 11: "N", 12: "P", 13: "Q", 14: "R",
    15: "S", 16: "T", 17: "V", 18: "W", 19: "Y",
    20: "X", 21: "X",
}


def seq_from_aatype(aatype: Sequence[int]) -> str:
    return "".join(AA_IDX_TO_1.get(int(a), "X") for a in aatype)


def split_chains_from_complex(cpx: AllAtomComplex) -> List[Tuple[str, List[int], str]]:
    """Return ordered list of `(chain_id, residue_indices, 1-letter_seq)` preserving file order."""
    chains: List[Tuple[str, List[int], str]] = []
    cur_cid: Optional[str] = None
    cur_idxs: List[int] = []
    for i, cid in enumerate(cpx.chain_ids):
        if cid != cur_cid:
            if cur_idxs and cur_cid is not None:
                chains.append((cur_cid, cur_idxs, seq_from_aatype(cpx.aatype[cur_idxs].tolist())))
            cur_cid = cid
            cur_idxs = [i]
        else:
            cur_idxs.append(i)
    if cur_idxs and cur_cid is not None:
        chains.append((cur_cid, cur_idxs, seq_from_aatype(cpx.aatype[cur_idxs].tolist())))
    return chains


def infer_cdr_masks_and_codes(
    aatype: torch.Tensor,         # [N]
    chain_ids: Sequence[str],
    subchain_type: torch.Tensor,  # [N] (0=H/VHH, 1=L, 2=Ag)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Infer boolean CDR mask `[N]` and 7-class CDR code `[N]` (0=non-CDR, 1..3=H1..H3, 4..6=L1..L3)."""
    N = int(aatype.shape[0])
    cdr_code = torch.zeros((N,), dtype=torch.long)

    # Group contiguous chains
    groups: List[Tuple[int, List[int]]] = []
    cur: List[int] = []
    cur_key: Optional[Tuple[str, int]] = None
    for i in range(N):
        k = (chain_ids[i], int(subchain_type[i]))
        if k != cur_key:
            if cur and cur_key is not None:
                groups.append((cur_key[1], cur))
            cur_key = k
            cur = [i]
        else:
            cur.append(i)
    if cur and cur_key is not None:
        groups.append((cur_key[1], cur))

    for sub_t, idxs in groups:
        if sub_t not in (0, 1):
            continue
        seq = seq_from_aatype(aatype[idxs].tolist())
        L = len(seq)
        if L < 30:
            continue

        # Sequence-anchored CDR1/2/3 detection with Chothia/IMGT fallback
        def _find_char(ch: str, lo: int, hi: int, last: bool = False) -> Optional[int]:
            sub = seq[max(0, lo):min(L, hi)]
            pos = sub.rfind(ch) if last else sub.find(ch)
            return (max(0, lo) + pos) if pos >= 0 else None

        if sub_t == 0:
            # Heavy / VHH
            c1 = _find_char("C", 16, 29) or 21
            w1 = _find_char("W", 31, 45) or 35
            h1_s = c1 + 4
            h1_e = w1
            if not (5 <= (h1_e - h1_s) <= 15):
                h1_s, h1_e = 25, min(L, 35)
            h2_s = min(L, w1 + 14)
            h2_e = min(L, w1 + 30)
            if h2_e - h2_s < 5:
                h2_s, h2_e = min(L, 49), min(L, 65)
            c2 = _find_char("C", 84, 105, last=True)
            jm = re.search(r"[WF]G.G", seq[min(L, 93):min(L, 128)])
            j_pos = (min(L, 93) + jm.start()) if jm else None
            if c2 is not None and j_pos is not None and 2 <= (j_pos - (c2 + 1)) <= 28:
                h3_s, h3_e = c2 + 1, j_pos
            else:
                h3_s, h3_e = min(L, 94), min(L, 106)
            spans = [(h1_s, h1_e, 1), (h2_s, h2_e, 2), (h3_s, h3_e, 3)]
        else:
            # Light chain
            c1 = _find_char("C", 16, 29) or 22
            w1 = _find_char("W", 30, 44) or 34
            l1_s = c1 + 1
            l1_e = w1
            if not (5 <= (l1_e - l1_s) <= 18):
                l1_s, l1_e = 23, min(L, 34)
            l2_s = min(L, w1 + 15)
            l2_e = min(L, w1 + 22)
            if l2_e - l2_s < 4:
                l2_s, l2_e = min(L, 49), min(L, 56)
            c2 = _find_char("C", 80, 97, last=True)
            jm = re.search(r"[FGW]G.G", seq[min(L, 88):min(L, 116)])
            j_pos = (min(L, 88) + jm.start()) if jm else None
            if c2 is not None and j_pos is not None and 2 <= (j_pos - (c2 + 1)) <= 20:
                l3_s, l3_e = c2 + 1, j_pos
            else:
                l3_s, l3_e = min(L, 88), min(L, 97)
            spans = [(l1_s, l1_e, 4), (l2_s, l2_e, 5), (l3_s, l3_e, 6)]

        for s_p, e_p, code in spans:
            for p in range(max(0, s_p), min(L, e_p)):
                cdr_code[idxs[p]] = code

    cdr_mask = cdr_code > 0
    return cdr_mask, cdr_code


def _kabsch_np(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Find R, t minimizing || (P @ R.T + t) - Q ||_F^2 where P, Q have shape [M, 3]."""
    if P.shape[0] < 3:
        mu_p = P.mean(axis=0) if P.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        mu_q = Q.mean(axis=0) if Q.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        return np.eye(3, dtype=np.float64), mu_q - mu_p
    p64 = P.astype(np.float64, copy=False)
    q64 = Q.astype(np.float64, copy=False)
    mu_p = p64.mean(axis=0)
    mu_q = q64.mean(axis=0)
    pc = p64 - mu_p
    qc = q64 - mu_q
    H = pc.T @ qc
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    S = np.diag([1.0, 1.0, d])
    R = Vt.T @ S @ U.T
    t = mu_q - mu_p @ R.T
    return R, t


def align_reference_with_chain_map(
    decoy_cpx: AllAtomComplex,
    decoy_chain_map: Dict[str, int],  # chain_id -> role (0=Ab_H, 1=Ab_L, 2=Ag)
    ref_cpx: AllAtomComplex,
    ref_chain_roles: List[Tuple[str, int, str]],  # [(ref_chain_id, role, seq), ...]
    allow_symmetry: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align `ref_cpx` coordinates onto `decoy_cpx` residue ordering via sequence + chain-role matching.

    Handles chain renaming (e.g. AF3 chains A,B,C vs experimental auth chains H,L,A) and optional
    homomeric symmetry permutation matching (when multiple identical antigen chains exist).
    """
    from difflib import SequenceMatcher

    dec_chains = split_chains_from_complex(decoy_cpx)
    N = len(decoy_cpx.res_ids)
    gt_c14 = torch.zeros((N, 14, 3), dtype=torch.float32)
    gt_m14 = torch.zeros((N, 14), dtype=torch.bool)
    gt_rm = torch.zeros((N,), dtype=torch.bool)

    ref_by_cid: Dict[str, Tuple[int, str, List[int]]] = {}
    ref_chains_split = split_chains_from_complex(ref_cpx)
    ref_idxs_by_cid = {cid: idxs for cid, idxs, _ in ref_chains_split}
    for rcid, role, rseq in ref_chain_roles:
        if rcid in ref_idxs_by_cid:
            ref_by_cid[rcid] = (role, rseq, ref_idxs_by_cid[rcid])

    # Pair each decoy chain to available reference chain(s) of matching role & highest sequence similarity
    def _align_res_pair(dec_idxs: List[int], ref_idxs: List[int]) -> List[Tuple[int, int]]:
        ds = seq_from_aatype(decoy_cpx.aatype[dec_idxs].tolist())
        rs = seq_from_aatype(ref_cpx.aatype[ref_idxs].tolist())
        # First try exact residue number alignment if sequences match exactly and length matches
        if len(dec_idxs) == len(ref_idxs) and ds == rs:
            return list(zip(dec_idxs, ref_idxs))
        sm = SequenceMatcher(None, ds, rs, autojunk=False)
        pairs: List[Tuple[int, int]] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    pairs.append((dec_idxs[i1 + k], ref_idxs[j1 + k]))
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    if ds[i1 + k] == rs[j1 + k]:
                        pairs.append((dec_idxs[i1 + k], ref_idxs[j1 + k]))
        return pairs

    # Build candidate pairings by role (Ab_H, Ab_L, Ag)
    # Note: for same-role chains, check if multiple symmetry permutations exist
    def _best_role_assignment(role_filter: Sequence[int]) -> List[Tuple[List[int], List[int]]]:
        d_list = [(cid, idxs, seq, decoy_chain_map[cid]) for cid, idxs, seq in dec_chains if decoy_chain_map[cid] in role_filter]
        r_list = [(cid, ref_by_cid[cid][2], ref_by_cid[cid][1], ref_by_cid[cid][0]) for cid in ref_by_cid if ref_by_cid[cid][0] in role_filter]
        if not d_list or not r_list:
            return []
        # Exact sub-role first; if unmatched lengths, greedy bipartite by sequence similarity
        assigned: List[Tuple[List[int], List[int]]] = []
        used_r = set()
        for d_cid, d_idxs, d_seq, d_role in d_list:
            best_r = None
            best_score = -1.0
            for ri, (r_cid, r_idxs, r_seq, r_role) in enumerate(r_list):
                if ri in used_r:
                    continue
                role_bonus = 0.5 if d_role == r_role else 0.0
                if d_seq == r_seq:
                    sc = 1.0 + role_bonus
                else:
                    sc = SequenceMatcher(None, d_seq, r_seq, autojunk=False).ratio() + role_bonus
                if sc > best_score:
                    best_score = sc
                    best_r = ri
            if best_r is not None and best_score >= 0.35:
                used_r.add(best_r)
                assigned.append((d_idxs, r_list[best_r][1]))
        return assigned

    # If homomeric antigen chains (2..4 copies of identical sequence) exist, pick symmetry permutation minimizing CA iRMSD/DockQ
    ab_assign = _best_role_assignment((0, 1))
    d_ag = [(cid, idxs, seq) for cid, idxs, seq in dec_chains if decoy_chain_map[cid] == 2]
    r_ag = [(cid, ref_by_cid[cid][2], ref_by_cid[cid][1]) for cid in ref_by_cid if ref_by_cid[cid][0] == 2]

    cand_ag_assigns: List[List[Tuple[List[int], List[int]]]] = []
    if allow_symmetry and len(d_ag) >= 2 and len(d_ag) <= len(r_ag) <= 4:
        # Check if multiple ref chains share high similarity to d_ag[0]
        perms = list(itertools.permutations(range(len(r_ag)), len(d_ag)))
        if len(perms) <= 24:
            for perm in perms:
                ok = True
                cur_a: List[Tuple[List[int], List[int]]] = []
                for di, ri in enumerate(perm):
                    sim = SequenceMatcher(None, d_ag[di][2], r_ag[ri][2], autojunk=False).ratio()
                    if sim < 0.70:
                        ok = False
                        break
                    cur_a.append((d_ag[di][1], r_ag[ri][1]))
                if ok:
                    cand_ag_assigns.append(cur_a)
    if not cand_ag_assigns:
        cand_ag_assigns = [_best_role_assignment((2,))]

    best_pairs: List[Tuple[int, int]] = []
    best_dq = -1.0
    ab_pairs: List[Tuple[int, int]] = []
    for d_idxs, r_idxs in ab_assign:
        ab_pairs.extend(_align_res_pair(d_idxs, r_idxs))

    chain_type = torch.tensor([1 if decoy_chain_map[c] == 2 else 0 for c in decoy_cpx.chain_ids], dtype=torch.long)

    for ag_assign in cand_ag_assigns:
        ag_pairs: List[Tuple[int, int]] = []
        for d_idxs, r_idxs in ag_assign:
            ag_pairs.extend(_align_res_pair(d_idxs, r_idxs))
        all_p = ab_pairs + ag_pairs
        if not all_p:
            continue
        if len(cand_ag_assigns) == 1:
            best_pairs = all_p
            break
        # Evaluate DockQ for permutation selection
        tc = torch.zeros((N, 14, 3), dtype=torch.float32)
        tm = torch.zeros((N, 14), dtype=torch.bool)
        trm = torch.zeros((N,), dtype=torch.bool)
        di_t = torch.tensor([p[0] for p in all_p], dtype=torch.long)
        ri_t = torch.tensor([p[1] for p in all_p], dtype=torch.long)
        tc[di_t] = ref_cpx.coords14[ri_t]
        tm[di_t] = ref_cpx.atom14_mask[ri_t]
        trm[di_t] = True
        m = compute_capri_metrics(decoy_cpx.coords14, decoy_cpx.atom14_mask, tc, tm & trm.unsqueeze(-1), chain_type)
        if m["dockq"] > best_dq:
            best_dq = m["dockq"]
            best_pairs = all_p

    if not best_pairs:
        raise ValueError("Failed to align any residues between decoy and reference.")

    di_t = torch.tensor([p[0] for p in best_pairs], dtype=torch.long)
    ri_t = torch.tensor([p[1] for p in best_pairs], dtype=torch.long)
    gt_c14[di_t] = ref_cpx.coords14[ri_t]
    gt_m14[di_t] = ref_cpx.atom14_mask[ri_t]
    gt_rm[di_t] = True
    return gt_c14, gt_m14, gt_rm


def compute_capri_metrics(
    decoy_c14: torch.Tensor,   # [N, 14, 3]
    decoy_m14: torch.Tensor,   # [N, 14]
    gt_c14: torch.Tensor,      # [N, 14, 3]
    gt_m14: torch.Tensor,      # [N, 14] (masked with gt_res_mask!)
    chain_type: torch.Tensor,  # [N] (0=Ab, 1=Ag)
) -> Dict[str, float]:
    """Compute CAPRI DockQ, DockQ_F1, fnat, F1, iRMSD, LRMSD, and inter-chain BB30/CA36 clashes."""
    dc = decoy_c14.detach().cpu().numpy().astype(np.float64)
    dm = decoy_m14.detach().cpu().numpy().astype(bool)
    gc = gt_c14.detach().cpu().numpy().astype(np.float64)
    gm = gt_m14.detach().cpu().numpy().astype(bool)
    ct = chain_type.detach().cpu().numpy().astype(np.int64)

    shared_bb = dm[:, :4].all(axis=1) & gm[:, :4].all(axis=1)
    ab_idx = np.where((ct == 0) & shared_bb)[0]
    ag_idx = np.where((ct == 1) & shared_bb)[0]
    if ab_idx.size == 0 or ag_idx.size == 0:
        return {
            "dockq": 0.0, "dockq_f1": 0.0, "fnat": 0.0, "f1": 0.0,
            "irmsd": 99.0, "lrmsd": 99.0, "n_bb_clash_30": 0.0, "has_bb_clash_30": 0.0, "n_ca_clash_36": 0.0,
        }

    # Heavy-atom min cross-chain residue-pair distances on shared heavy atoms for fnat/F1 & 10A interface
    shared_am = dm & gm  # [N, 14]
    # Fast residue-level bounding box filter via CA distance < 24 A before 14x14 heavy atom check
    ca_d_ab_ag = np.linalg.norm(dc[ab_idx, 1][:, None, :] - dc[ag_idx, 1][None, :, :], axis=-1)
    ca_g_ab_ag = np.linalg.norm(gc[ab_idx, 1][:, None, :] - gc[ag_idx, 1][None, :, :], axis=-1)

    def _heavy_min_mat(coords: np.ndarray, mask: np.ndarray, ca_mat: np.ndarray, cutoff: float) -> np.ndarray:
        cand_a, cand_g = np.where(ca_mat < (cutoff + 16.0))
        out = np.full((ab_idx.size, ag_idx.size), 1e6, dtype=np.float64)
        for ia, ig in zip(cand_a, cand_g):
            ra, rg = ab_idx[ia], ag_idx[ig]
            pa = coords[ra, mask[ra]]
            pg = coords[rg, mask[rg]]
            if pa.size > 0 and pg.size > 0:
                out[ia, ig] = float(np.sqrt(((pa[:, None, :] - pg[None, :, :]) ** 2).sum(axis=-1)).min())
        return out

    d_gt_heavy = _heavy_min_mat(gc, shared_am, ca_g_ab_ag, 10.0)
    d_dec_heavy = _heavy_min_mat(dc, shared_am, ca_d_ab_ag, 5.0)

    nat_5 = d_gt_heavy < 5.0
    dec_5 = d_dec_heavy < 5.0
    n_nat = int(nat_5.sum())
    n_dec = int(dec_5.sum())
    tp = int((nat_5 & dec_5).sum())
    fnat = float(tp / n_nat) if n_nat > 0 else 0.0
    f1 = float((2.0 * tp) / (n_nat + n_dec)) if (n_nat + n_dec) > 0 else 0.0

    # Native interface residues (any cross-chain heavy atom < 10.0 A)
    nat_10 = d_gt_heavy < 10.0
    if_ab = ab_idx[nat_10.any(axis=1)]
    if_ag = ag_idx[nat_10.any(axis=0)]
    if_res = np.concatenate([if_ab, if_ag])
    if if_res.size >= 3:
        P_if = dc[if_res, :4].reshape(-1, 3)
        Q_if = gc[if_res, :4].reshape(-1, 3)
        R_if, t_if = _kabsch_np(P_if, Q_if)
        irmsd = float(np.sqrt(((P_if @ R_if.T + t_if - Q_if) ** 2).sum(axis=-1).mean()))
    else:
        irmsd = 99.0

    # LRMSD: align Receptor (Ag) backbone, measure Ligand (Ab) backbone RMSD
    P_rec = dc[ag_idx, :4].reshape(-1, 3)
    Q_rec = gc[ag_idx, :4].reshape(-1, 3)
    R_rec, t_rec = _kabsch_np(P_rec, Q_rec)
    P_lig = dc[ab_idx, :4].reshape(-1, 3)
    Q_lig = gc[ab_idx, :4].reshape(-1, 3)
    lrmsd = float(np.sqrt(((P_lig @ R_rec.T + t_rec - Q_lig) ** 2).sum(axis=-1).mean()))

    dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0
    dockq_f1 = (f1 + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0

    # Inter-chain backbone clash (<3.0 A) and CA clash (<3.6 A) on decoy coordinates
    dec_ab_all = np.where(ct == 0)[0]
    dec_ag_all = np.where(ct == 1)[0]
    n_ca36 = int((np.linalg.norm(dc[dec_ab_all, 1][:, None, :] - dc[dec_ag_all, 1][None, :, :], axis=-1) < 3.6).sum())
    cand_a, cand_g = np.where(np.linalg.norm(dc[dec_ab_all, 1][:, None, :] - dc[dec_ag_all, 1][None, :, :], axis=-1) < 8.5)
    n_bb30 = 0
    for ia, ig in zip(cand_a, cand_g):
        ra, rg = dec_ab_all[ia], dec_ag_all[ig]
        if dm[ra, :4].all() and dm[rg, :4].all():
            d2 = ((dc[ra, :4][:, None, :] - dc[rg, :4][None, :, :]) ** 2).sum(axis=-1)
            n_bb30 += int((d2 < 9.0).sum())

    return {
        "dockq": float(dockq),
        "dockq_f1": float(dockq_f1),
        "fnat": float(fnat),
        "f1": float(f1),
        "irmsd": float(irmsd),
        "lrmsd": float(lrmsd),
        "n_bb_clash_30": float(n_bb30),
        "has_bb_clash_30": float(n_bb30 > 0),
        "n_ca_clash_36": float(n_ca36),
    }


@torch.no_grad()
def compute_dense_targets(
    decoy_c14: torch.Tensor,   # [N, 14, 3]
    decoy_m14: torch.Tensor,   # [N, 14]
    gt_c14: torch.Tensor,      # [N, 14, 3]
    gt_m14: torch.Tensor,      # [N, 14]
    gt_res_mask: torch.Tensor, # [N]
    idx_pkt: torch.Tensor,     # [M]
    val_pkt: torch.Tensor,     # [M]
    ct_pkt: torch.Tensor,      # [M]
) -> Dict[str, torch.Tensor]:
    """Compute strictly SE(3)-invariant dense geometric supervision targets in pocket order."""
    M = int(idx_pkt.shape[0])
    dev = decoy_c14.device
    idx_safe = torch.where(val_pkt, idx_pkt.long(), 0)

    dc = decoy_c14[idx_safe].float()  # [M, 14, 3]
    dm = decoy_m14[idx_safe].bool() & val_pkt.unsqueeze(-1)
    gc = gt_c14[idx_safe].float()
    gm = gt_m14[idx_safe].bool() & val_pkt.unsqueeze(-1)
    grm = gt_res_mask[idx_safe].bool() & val_pkt

    # Representative CB (actual CB if present on both, else CA) for pair distance map
    use_cb_g = gm[:, 4] & dm[:, 4]
    rep_dec = torch.where(use_cb_g.unsqueeze(-1), dc[:, 4], dc[:, 1])
    rep_gt = torch.where(use_cb_g.unsqueeze(-1), gc[:, 4], gc[:, 1])

    d_dec = torch.cdist(rep_dec, rep_dec, compute_mode="donot_use_mm_for_euclid_dist")
    d_gt = torch.cdist(rep_gt, rep_gt, compute_mode="donot_use_mm_for_euclid_dist")
    dist_err = (d_dec - d_gt).abs()

    edges = torch.tensor(DIST_ERR_BIN_EDGES, dtype=torch.float32, device=dev)
    pair_gt_ok = grm.unsqueeze(1) & grm.unsqueeze(0)
    dist_bin = torch.bucketize(dist_err, edges).to(torch.int8)
    dist_bin = torch.where(pair_gt_ok, dist_bin, torch.full_like(dist_bin, -1))

    # Native 5A / 8A cross-chain heavy-atom contacts (evaluated on native coords for pocket pairs)
    cross_ok = pair_gt_ok & (ct_pkt.unsqueeze(1) != ct_pkt.unsqueeze(0))
    nat_5a = torch.zeros((M, M), dtype=torch.uint8, device=dev)
    nat_8a = torch.zeros((M, M), dtype=torch.uint8, device=dev)
    ca_gt = gc[:, 1]
    d_ca_gt = torch.cdist(ca_gt, ca_gt, compute_mode="donot_use_mm_for_euclid_dist")
    # Candidate pairs within 22A CA distance
    ci, cj = torch.nonzero(cross_ok & (d_ca_gt < 22.0), as_tuple=True)
    if ci.numel() > 0:
        pa = gc[ci]        # [P, 14, 3]
        pb = gc[cj]        # [P, 14, 3]
        ma = gm[ci]        # [P, 14]
        mb = gm[cj]        # [P, 14]
        valid_ab = ma.unsqueeze(2) & mb.unsqueeze(1)
        d_heavy = torch.sqrt(((pa.unsqueeze(2) - pb.unsqueeze(1)).square().sum(dim=-1)) + 1e-8)
        d_min = d_heavy.masked_fill(~valid_ab, 1e4).amin(dim=(-2, -1))
        nat_5a[ci, cj] = (d_min < 5.0).to(torch.uint8)
        nat_8a[ci, cj] = (d_min < 8.0).to(torch.uint8)
    gt_nat_contact = torch.stack([nat_5a, nat_8a], dim=-1)  # [M, M, 2]

    # Per-residue interface lDDT over cross-chain native neighbors < 15.0 A
    cross_nbr = cross_ok & ((d_gt < 15.0) | (d_dec < 15.0))
    err_in_thresh = (
        (dist_err < 0.5).float()
        + (dist_err < 1.0).float()
        + (dist_err < 2.0).float()
        + (dist_err < 4.0).float()
    ) * 0.25
    nbr_cnt = cross_nbr.float().sum(dim=1)
    ilddt_val = (err_in_thresh * cross_nbr.float()).sum(dim=1) / nbr_cnt.clamp_min(1.0)
    ilddt_bin = (ilddt_val * 16.0).floor().clamp(0, 15).to(torch.int8)
    has_ilddt = grm & (nbr_cnt > 0.5)
    ilddt_bin = torch.where(has_ilddt, ilddt_bin, torch.full_like(ilddt_bin, -1))

    return {
        "gt_dist_err_bin": dist_bin,
        "gt_nat_contact": gt_nat_contact,
        "gt_ilddt_bin": ilddt_bin,
    }


@torch.no_grad()
def compute_dense_targets_batch(
    decoy_c14: torch.Tensor,   # [B, N, 14, 3]
    decoy_m14: torch.Tensor,   # [B, N, 14]
    gt_c14: torch.Tensor,      # [B, N, 14, 3]
    gt_m14: torch.Tensor,      # [B, N, 14]
    gt_res_mask: torch.Tensor, # [B, N]
    idx_pkt: torch.Tensor,     # [B, M]
    val_pkt: torch.Tensor,     # [B, M]
    ct_pkt: torch.Tensor,      # [B, M]
) -> Dict[str, torch.Tensor]:
    """Vectorized batched SE(3)-invariant dense geometric targets for GPU training."""
    B, M = idx_pkt.shape
    dev = decoy_c14.device
    b_idx = torch.arange(B, device=dev).unsqueeze(1)
    idx_safe = torch.where(val_pkt, idx_pkt.long(), 0)

    dc = decoy_c14[b_idx, idx_safe].float()
    dm = decoy_m14[b_idx, idx_safe].bool() & val_pkt.unsqueeze(-1)
    gc = gt_c14[b_idx, idx_safe].float()
    gm = gt_m14[b_idx, idx_safe].bool() & val_pkt.unsqueeze(-1)
    grm = gt_res_mask[b_idx, idx_safe].bool() & val_pkt

    use_cb = gm[:, :, 4] & dm[:, :, 4]
    rep_dec = torch.where(use_cb.unsqueeze(-1), dc[:, :, 4], dc[:, :, 1])
    rep_gt = torch.where(use_cb.unsqueeze(-1), gc[:, :, 4], gc[:, :, 1])

    d_dec = torch.cdist(rep_dec, rep_dec, compute_mode="donot_use_mm_for_euclid_dist")
    d_gt = torch.cdist(rep_gt, rep_gt, compute_mode="donot_use_mm_for_euclid_dist")
    dist_err = (d_dec - d_gt).abs()

    edges = torch.tensor(DIST_ERR_BIN_EDGES, dtype=torch.float32, device=dev)
    pair_gt_ok = grm.unsqueeze(2) & grm.unsqueeze(1)
    dist_bin = torch.bucketize(dist_err, edges).long()
    dist_bin = torch.where(pair_gt_ok, dist_bin, torch.full_like(dist_bin, -1))

    cross_ok = pair_gt_ok & (ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1))
    nat_5a = torch.zeros((B, M, M), dtype=torch.float32, device=dev)
    nat_8a = torch.zeros((B, M, M), dtype=torch.float32, device=dev)
    d_ca_gt = torch.cdist(gc[:, :, 1], gc[:, :, 1], compute_mode="donot_use_mm_for_euclid_dist")
    bi, ci, cj = torch.nonzero(cross_ok & (d_ca_gt < 22.0), as_tuple=True)
    if bi.numel() > 0:
        pa = gc[bi, ci]
        pb = gc[bi, cj]
        ma = gm[bi, ci]
        mb = gm[bi, cj]
        v_ab = ma.unsqueeze(2) & mb.unsqueeze(1)
        d_heavy = torch.sqrt((pa.unsqueeze(2) - pb.unsqueeze(1)).square().sum(dim=-1) + 1e-8)
        d_min = d_heavy.masked_fill(~v_ab, 1e4).amin(dim=(-2, -1))
        nat_5a[bi, ci, cj] = (d_min < 5.0).float()
        nat_8a[bi, ci, cj] = (d_min < 8.0).float()
    gt_nat_contact = torch.stack([nat_5a, nat_8a], dim=-1)

    cross_nbr = cross_ok & ((d_gt < 15.0) | (d_dec < 15.0))
    err_in_thresh = (
        (dist_err < 0.5).float()
        + (dist_err < 1.0).float()
        + (dist_err < 2.0).float()
        + (dist_err < 4.0).float()
    ) * 0.25
    nbr_cnt = cross_nbr.float().sum(dim=2)
    ilddt_val = (err_in_thresh * cross_nbr.float()).sum(dim=2) / nbr_cnt.clamp_min(1.0)
    ilddt_bin = (ilddt_val * 16.0).floor().clamp(0, 15).long()
    has_ilddt = grm & (nbr_cnt > 0.5)
    ilddt_bin = torch.where(has_ilddt, ilddt_bin, torch.full_like(ilddt_bin, -1))

    return {
        "gt_dist_err_bin": dist_bin,
        "gt_nat_contact": gt_nat_contact,
        "gt_ilddt_bin": ilddt_bin,
    }


def extract_ca_plddt_from_cif(text: str, res_ids: Sequence[Tuple[str, int, str]]) -> torch.Tensor:
    """Extract per-residue CA B-factor / pLDDT aligned to `res_ids` from AF3 mmCIF text."""
    lines = text.splitlines()
    n = len(lines)
    i = 0
    ca_bf: Dict[Tuple[str, int, str], float] = {}
    while i < n:
        s = lines[i].strip()
        if s == "loop_":
            i += 1
            cols: List[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if cols and cols[0].startswith("_atom_site."):
                cmap = {c: j for j, c in enumerate(cols)}
                ia = cmap.get("_atom_site.label_atom_id", cmap.get("_atom_site.auth_atom_id", -1))
                ic = cmap.get("_atom_site.auth_asym_id", cmap.get("_atom_site.label_asym_id", -1))
                iq = cmap.get("_atom_site.auth_seq_id", cmap.get("_atom_site.label_seq_id", -1))
                ii = cmap.get("_atom_site.pdbx_PDB_ins_code", -1)
                ib = cmap.get("_atom_site.B_iso_or_equiv", -1)
                if min(ia, ic, iq, ib) < 0:
                    break
                while i < n:
                    rs = lines[i].strip()
                    if not rs or rs.startswith("#") or rs == "loop_" or rs.startswith("_") or rs.startswith("data_"):
                        break
                    toks = rs.split()
                    i += 1
                    if len(toks) < len(cols):
                        continue
                    if toks[ia] != "CA":
                        continue
                    try:
                        rseq = int(toks[iq])
                        bval = float(toks[ib])
                    except ValueError:
                        continue
                    icode = "" if (ii < 0 or toks[ii] in (".", "?")) else toks[ii]
                    key = (toks[ic], rseq, icode)
                    if key not in ca_bf:
                        ca_bf[key] = bval
                break
        i += 1
    return torch.tensor([ca_bf.get(rk, 0.0) for rk in res_ids], dtype=torch.float32)


def align_af3_confidence_to_res_ids(
    summary: dict,
    conf: dict,
    cif_text: str,
    res_ids: Sequence[Tuple[str, int, str]],
) -> Dict[str, object]:
    """Build compact aligned confidence dict (`plddt`, `pae_q`, `cp_q`, scalars)."""
    plddt = extract_ca_plddt_from_cif(cif_text, res_ids)
    N = len(res_ids)
    tok_c = conf.get("token_chain_ids", [])
    tok_r = conf.get("token_res_ids", [])
    pae_raw = conf.get("pae", [])
    cp_raw = conf.get("contact_probs", [])

    pae_q = np.zeros((N, N), dtype=np.uint8)
    cp_q = np.zeros((N, N), dtype=np.uint8)
    if tok_c and tok_r and pae_raw:
        rk_to_tok = {(str(tok_c[k]), int(tok_r[k]), ""): k for k in range(len(tok_c))}
        tok_idx = np.array([rk_to_tok.get(rk, -1) for rk in res_ids], dtype=np.int64)
        valid = tok_idx >= 0
        if valid.any():
            pae_np = np.asarray(pae_raw, dtype=np.float32)
            v_pos = np.where(valid)[0]
            t_pos = tok_idx[valid]
            sub_pae = pae_np[np.ix_(t_pos, t_pos)]
            pae_q[np.ix_(v_pos, v_pos)] = np.clip(np.rint(sub_pae * 8.0), 0, 255).astype(np.uint8)  # 0.125 A res up to 31.875
            if cp_raw:
                cp_np = np.asarray(cp_raw, dtype=np.float32)
                sub_cp = cp_np[np.ix_(t_pos, t_pos)]
                cp_q[np.ix_(v_pos, v_pos)] = np.clip(np.rint(sub_cp * 255.0), 0, 255).astype(np.uint8)

    # Mean cross-chain pair iptm when available
    cp_iptm = summary.get("chain_pair_iptm")
    abag_pair_iptm = float(summary.get("iptm", 0.0) or 0.0)
    return {
        "plddt_f16": plddt.to(torch.float16),
        "pae_u8": torch.from_numpy(pae_q),
        "cp_u8": torch.from_numpy(cp_q),
        "iptm": float(summary.get("iptm", 0.0) or 0.0),
        "ptm": float(summary.get("ptm", 0.0) or 0.0),
        "ranking_score": float(summary.get("ranking_score", 0.0) or 0.0),
        "has_clash": float(summary.get("has_clash", 0.0) or 0.0),
        "abag_pair_iptm_fallback": abag_pair_iptm,
        "chain_pair_iptm": cp_iptm,
    }
