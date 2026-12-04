"""
Paper #1 v4: Blind Recovery of Sub-Arcsecond Companion Orientations from Gaia DR4 Epoch Astrometry
==================================================================================================
Standalone, 100% reproducible script streaming official ESA Gaia DR4 VOParquet files
directly from https://cdn.gea.esac.esa.int/Gaia/gdr4/.

Upgrades in v4 addressing all adversarial referee critiques:
  1. Exact non-symmetric used-CCD (I - P_used) linear operator matching the AGIS-used 5-param fit.
  2. Dual-crossing criterion evaluated INSIDE every scramble (combined statistic S = LOTO * 1[dual_ok])
     for 1,000 full-grid scrambles per source; realized control FPR reported as headline specificity.
  3. 5x larger unselected control sample: N = 1,000 isolated stars (250/region x 4 disjoint regions)
     alongside N = 120 unbiased pairs (30/region), with identical matched strata and exact PPV.
  4. Real-residual injection-recovery test on 200 clean isolated stars across BOTH low-retention
     (G~15 AGIS-masked) and 100%-retention (faint-quasar-like) regimes (400 trials total).
  5. Exact GaiaSource covariance propagation into sigma_PA(truth), Golden Sample completeness audit,
     N_in / rho / dG / NSS / RUWE-NaN stratification, sigma_eff in {45, 55, 60} mas, AGIS retention
     at |d_AL| <= 175 and <= 250 mas, alpha vs q_true*f_AC check, and ipd_frac_odd_win audit.
"""

import hashlib
import io
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy.spatial import cKDTree
from scipy.special import erf
from scipy.stats import beta as beta_dist

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

CDN = "https://cdn.gea.esac.esa.int/"
HDRS = {"User-Agent": "Mozilla/5.0 (compatible; VibescopingGaiaDR4/4.0)"}

REGIONS = ["0010", "6001", "2010", "B011"]
N_PAIRS_PER_REG = 30
N_CTRLS_PER_REG = 250
N_INJ_PER_REG = 50
N_PERM = 1000
SIGMA_PRIMARY = 45.0
SIGMA_55 = 55.0
SIGMA_60 = 60.0
PA_GRID = np.arange(0.0, 360.0, 1.0)
RHO_GRID = np.arange(300.0, 1600.0, 100.0)  # 13 unbracketed separations: 300..1500 mas

RNG_PAIR = np.random.default_rng(20261204)
RNG_CTRL = np.random.default_rng(20261205)
RNG_PERM = np.random.default_rng(20261206)
RNG_INJ = np.random.default_rng(20261207)


def rd2v(ra, dec):
    r, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def f_ac_wc1(sep_as, sigma_ac=0.180, half_win=1.06):
    """Gaussian fraction of companion flux inside +/-1.06\" AC window at crossing."""
    s2 = sigma_ac * math.sqrt(2.0)
    return 0.5 * (erf((half_win - sep_as) / s2) - erf((-half_win - sep_as) / s2))


def angdiff_deg(a, b):
    return ((a - b + 180.0) % 360.0) - 180.0


def prop_sigma_pa_deg(dra_mas, ddec_mas, ra_e1, dec_e1, corr1, ra_e2, dec_e2, corr2):
    """Exact linear covariance propagation of GaiaSource (ra, dec) errors into PA_12 (deg)."""
    vals = [ra_e1, dec_e1, ra_e2, dec_e2]
    if any(v is None or not np.isfinite(v) for v in vals):
        return None
    r1 = 0.0 if (corr1 is None or not np.isfinite(corr1)) else float(corr1)
    r2 = 0.0 if (corr2 is None or not np.isfinite(corr2)) else float(corr2)
    rho = math.hypot(dra_mas, ddec_mas)
    if rho <= 0:
        return None
    cxx = ra_e1 * ra_e1 + ra_e2 * ra_e2
    cyy = dec_e1 * dec_e1 + dec_e2 * dec_e2
    cxy = r1 * ra_e1 * dec_e1 + r2 * ra_e2 * dec_e2
    # PA = atan2(dra, ddec) => dPA/d(dra) = ddec/rho^2, dPA/d(ddec) = -dra/rho^2
    gx = ddec_mas / (rho * rho)
    gy = -dra_mas / (rho * rho)
    var_rad = max(0.0, gx * gx * cxx + gy * gy * cyy + 2.0 * gx * gy * cxy)
    return round(math.degrees(math.sqrt(var_rad)), 4)


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, sess=None):
        self.url = url
        self.sess = sess or requests.Session()
        for attempt in range(3):
            try:
                r = self.sess.head(url, headers=HDRS, timeout=20)
                r.raise_for_status()
                self.size = int(r.headers["Content-Length"])
                self.pos = 0
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5)

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        elif whence == 2: self.pos = self.size + off
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size: return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.pos + n - 1, self.size - 1)
        for attempt in range(3):
            try:
                r = self.sess.get(self.url, headers={**HDRS, "Range": f"bytes={self.pos}-{end}"}, timeout=45)
                r.raise_for_status()
                self.pos += len(r.content)
                return r.content
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5)


def get_dir_files(sess, rel_dir):
    r = sess.get(CDN + rel_dir + "_data_file_sizes.txt", headers=HDRS, timeout=25)
    r.raise_for_status()
    by_reg = {}
    for ln in r.text.splitlines():
        if ".parquet" not in ln: continue
        p = next(t for t in re.split(r"[\s,]+", ln.strip()) if ".parquet" in t).lstrip("./")
        m = re.search(r"region=([0-9A-Za-z_]+)", p)
        if m:
            by_reg.setdefault(m.group(1), []).append(CDN + rel_dir + p)
    return by_reg


def extract_source_ccds(sub_df):
    """Extract finite AF1..AF9 CCD arrays for one source (fast, vectorized)."""
    n_rows = len(sub_df)
    if n_rows == 0:
        return None
    ca_col = sub_df["centroid_pos_al"].tolist()
    ce_col = sub_df["centroid_pos_error_al"].tolist()
    ts_col = sub_df["obs_time_tcb"].tolist()
    ps_col = sub_df["scan_pos_angle"].tolist()
    ua_col = sub_df["used_by_agis_al"].tolist()
    pf_col = sub_df["parallax_factor_al"].values
    tid_col = sub_df["transit_id"].values
    mp_col = sub_df["multipeak"].values
    bl_col = sub_df["blended"].values
    aen0 = sub_df["agis_source_excess_noise"].iloc[0]
    aen = float(aen0) if pd.notna(aen0) else 0.0

    t_l, psi_l, y_l, e_l, plx_l, u_l, tid_l = [], [], [], [], [], [], []
    n_mp_tr, n_bl_tr, n_tr_tot = 0, 0, 0
    for i in range(n_rows):
        ca = np.asarray(ca_col[i], dtype=float)
        if len(ca) < 10:
            continue
        sl = slice(1, 10)  # AF1..AF9 only (exclude Sky Mapper index 0)
        ca_s = ca[sl]
        if np.isfinite(ca_s).any():
            n_tr_tot += 1
            if pd.notna(mp_col[i]) and bool(mp_col[i]): n_mp_tr += 1
            if pd.notna(bl_col[i]) and bool(bl_col[i]): n_bl_tr += 1
        t_l.append(np.asarray(ts_col[i], dtype=float)[sl])
        psi_l.append(np.asarray(ps_col[i], dtype=float)[sl])
        y_l.append(ca_s)
        e_l.append(np.asarray(ce_col[i], dtype=float)[sl])
        u_l.append(np.asarray(ua_col[i], dtype=bool)[sl])
        pf_v = float(pf_col[i]) if pd.notna(pf_col[i]) else np.nan
        plx_l.append(np.full(9, pf_v))
        tid_l.append(np.full(9, int(tid_col[i]), dtype=np.int64))

    if not t_l:
        return None
    t_a = np.concatenate(t_l) / (86400.0 * 1e9)
    psi_a = np.concatenate(psi_l)
    y_a = np.concatenate(y_l)
    e_a = np.concatenate(e_l)
    plx_a = np.concatenate(plx_l)
    u_a = np.concatenate(u_l)
    tid_a = np.concatenate(tid_l)

    fin = np.isfinite(t_a) & np.isfinite(psi_a) & np.isfinite(y_a) & np.isfinite(e_a) & (e_a > 0) & np.isfinite(plx_a)
    if fin.sum() < 40:
        return None
    return {
        "t": t_a[fin], "psi": psi_a[fin], "y": y_a[fin], "e": e_a[fin],
        "plx": plx_a[fin], "u": u_a[fin], "tid": tid_a[fin],
        "aen": aen, "mp_frac": n_mp_tr / max(n_tr_tot, 1), "bl_frac": n_bl_tr / max(n_tr_tot, 1),
    }


def build_exact_used_projected_templates(psi_v, G_u, M_inv, X_tr_mean, sigma_lsf):
    """Build 4,680 (PA, rho) templates projected through the EXACT non-symmetric
    used-CCD operator T (I - P_used):
      b_u = M_inv (G_u^T u)     [5-param shift induced ONLY on AGIS-used CCDs]
      u_proj = u - X_tr_mean b_u [subtracted from MAD-kept CCDs of each transit].
    """
    cos_m = np.cos(np.deg2rad(psi_v[None, :] - PA_GRID[:, None]))  # (360, N_tr)
    U_parts = []
    for sg in RHO_GRID:
        d = sg * cos_m
        U_parts.append(d * np.exp(-0.25 * (d / sigma_lsf) ** 2))
    U = np.vstack(U_parts)  # (4680, N_tr)
    B_used = (U @ G_u) @ M_inv  # (4680, 5)
    U_proj = U - B_used @ X_tr_mean.T  # (4680, N_tr)
    return U_proj, U


def refine_pa_and_sigma(psi_v, y_v, w_tr, G_u, M_inv, X_tr_mean, pa0, rho0, sigma_lsf):
    """0.1 deg local PA refinement (+/- 2.5 deg) with exact T(I - P_used) projection."""
    fine_pa = (pa0 + np.linspace(-2.5, 2.5, 51)) % 360.0
    cos_m = np.cos(np.deg2rad(psi_v[None, :] - fine_pa[:, None]))
    d = rho0 * cos_m
    U = d * np.exp(-0.25 * (d / sigma_lsf) ** 2)
    U_proj = U - ((U @ G_u) @ M_inv) @ X_tr_mean.T
    den = (U_proj * U_proj) @ w_tr
    num = U_proj @ (w_tr * y_v)
    a = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0)
    dc2 = 2.0 * a * num - (a * a) * den
    j_max = int(np.argmax(dc2))
    pa_best = float(fine_pa[j_max])
    dc2_max = float(dc2[j_max])
    within = np.where(dc2 >= dc2_max - 1.0)[0]
    sig_pa = max(0.05, 0.5 * (within[-1] - within[0]) * 0.1) if len(within) >= 2 else 0.1
    return round(pa_best, 2), round(sig_pa, 2), round(dc2_max, 1), round(float(a[j_max]), 4)


def run_blind_ccd_pipeline(ccds, rng_perm, n_perm=N_PERM, do_extra_sigmas=True):
    """Run strictly blind Gaia-only analysis on extracted AF1..AF9 CCD arrays."""
    t_f, psi_f, y_f, e_f, plx_f, u_f, tid_f = (
        ccds["t"], ccds["psi"], ccds["y"], ccds["e"], ccds["plx"], ccds["u"], ccds["tid"]
    )
    if u_f.sum() < 40:
        return None

    # 1. 5-parameter linear fit strictly on AGIS-used AF1..AF9 CCDs
    t_yr = (t_f - 2739.375) / 365.25
    psi_r = np.deg2rad(psi_f)
    X_f = np.column_stack([np.sin(psi_r), np.cos(psi_r), t_yr * np.sin(psi_r), t_yr * np.cos(psi_r), plx_f])
    w_all_ccd = 1.0 / (e_f * e_f)
    wu = w_all_ccd[u_f]
    Xu = X_f[u_f]
    try:
        M_inv = np.linalg.inv(Xu.T @ (wu[:, None] * Xu))
    except np.linalg.LinAlgError:
        return None
    b = M_inv @ (Xu.T @ (wu * y_f[u_f]))
    resid_f = y_f - X_f @ b
    red_chi2_agis = float(np.mean((resid_f[u_f] / e_f[u_f]) ** 2))

    # 2. Transit averaging (4-sigma MAD clip) + exact G_u and X_tr_mean for T(I - P_used)
    order = np.argsort(tid_f, kind="mergesort")
    tid_s = tid_f[order]
    splits = np.flatnonzero(np.diff(tid_s)) + 1
    groups = np.split(order, splits)

    t_list, psi_list, y_list, w_list, Xm_list, Gu_list = [], [], [], [], [], []
    for idx in groups:
        yc = resid_f[idx]
        ec = e_f[idx]
        med = float(np.median(yc))
        mad = float(1.4826 * np.median(np.abs(yc - med)))
        keep = np.abs(yc - med) <= 4.0 * max(mad, float(np.median(ec)))
        if not keep.any():
            keep = np.ones(len(yc), dtype=bool)
        k_idx = idx[keep]
        wk = w_all_ccd[k_idx]
        w_sum = float(np.sum(wk))
        t_list.append(float(np.mean(t_f[k_idx])))
        psi_list.append(float(np.mean(psi_f[k_idx])))
        y_list.append(float(np.sum(wk * resid_f[k_idx]) / w_sum))
        w_list.append(w_sum)
        Xm_list.append((wk[:, None] * X_f[k_idx]).sum(axis=0) / w_sum)

        # Used-CCD contribution of this transit to X_u^T W_u u_u (zero if transit had 0 AGIS-used CCDs!)
        u_idx = idx[u_f[idx]]
        if len(u_idx) > 0:
            Gu_list.append((w_all_ccd[u_idx, None] * X_f[u_idx]).sum(axis=0))
        else:
            Gu_list.append(np.zeros(5, dtype=float))

    n_tr = len(y_list)
    if n_tr < 25:
        return None
    t_ord = np.argsort(t_list)
    psi_v = np.asarray(psi_list, dtype=float)[t_ord]
    y_v = np.asarray(y_list, dtype=float)[t_ord]
    w_tr = np.asarray(w_list, dtype=float)[t_ord]
    X_tr_mean = np.asarray(Xm_list, dtype=float)[t_ord]
    G_u = np.asarray(Gu_list, dtype=float)[t_ord]

    # 3. Exact T(I - P_used) projected 4,680-template grid at sigma = 45 mas
    U_proj, U_raw = build_exact_used_projected_templates(psi_v, G_u, M_inv, X_tr_mean, SIGMA_PRIMARY)
    den = (U_proj * U_proj) @ w_tr
    num = U_proj @ (w_tr * y_v)
    a = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0)
    dc2 = 2.0 * a * num - (a * a) * den
    j_best = int(np.argmax(dc2))
    obs_dc2 = float(dc2[j_best])
    pa_grid_best = float(PA_GRID[j_best % 360])
    rho_best = float(RHO_GRID[j_best // 360])
    a_best = float(a[j_best])

    mod = a_best * U_proj[j_best]
    per_tr = w_tr * (y_v * y_v - (y_v - mod) ** 2)
    obs_loto = float(obs_dc2 - float(np.max(per_tr)))

    # Crossing masks for ALL 360 PAs (precomputed once for exact dual-crossing inside scrambles!)
    diff_c1 = np.abs(((psi_v[None, :] - (PA_GRID[:, None] + 90.0) + 180.0) % 360.0) - 180.0) <= 30.0  # (360, N_tr)
    diff_c2 = np.abs(((psi_v[None, :] - (PA_GRID[:, None] - 90.0) + 180.0) % 360.0) - 180.0) <= 30.0  # (360, N_tr)

    pa_idx_best = j_best % 360
    dc2_c1 = float(np.sum(per_tr[diff_c1[pa_idx_best]])) if diff_c1[pa_idx_best].any() else 0.0
    dc2_c2 = float(np.sum(per_tr[diff_c2[pa_idx_best]])) if diff_c2[pa_idx_best].any() else 0.0
    dual_ok = bool(dc2_c1 > 3.0 and dc2_c2 > 3.0)
    obs_comb = obs_loto if dual_ok else 0.0

    # 4. 0.1 deg PA refinement + formal sigma_PA
    pa_ref, sig_pa, dc2_ref, a_ref = refine_pa_and_sigma(
        psi_v, y_v, w_tr, G_u, M_inv, X_tr_mean, pa_grid_best, rho_best, SIGMA_PRIMARY
    )

    # 5. Unprojected comparison on winning template (quantify exact T(I - P_used) impact)
    u_unp = U_raw[j_best]
    den_u = float(np.sum(w_tr * u_unp * u_unp))
    num_u = float(np.sum(w_tr * u_unp * y_v))
    a_u = max(num_u / den_u, 0.0) if den_u > 1e-12 else 0.0
    dc2_unproj = float(2.0 * a_u * num_u - a_u * a_u * den_u)

    # 6. Vectorized N_PERM full-grid scrambles WITH DUAL-CROSSING INSIDE EVERY SCRAMBLE!
    perm_idx = np.argsort(rng_perm.random((n_perm, n_tr)), axis=1)
    Y_p = y_v[perm_idx].T.astype(np.float32)       # (N_tr, n_perm)
    W_p = w_tr[perm_idx].T.astype(np.float32)      # (N_tr, n_perm)
    WY_p = W_p * Y_p

    U32 = U_proj.astype(np.float32)
    U2_32 = U32 * U32
    DEN_p = U2_32 @ W_p
    NUM_p = U32 @ WY_p
    A_p = np.where(DEN_p > 1e-12, np.maximum(NUM_p / np.maximum(DEN_p, 1e-12), 0.0), 0.0)
    DC2_p = 2.0 * A_p * NUM_p - (A_p * A_p) * DEN_p
    j_p = np.argmax(DC2_p, axis=0)  # (n_perm,)
    best_dc2_p = DC2_p[j_p, np.arange(n_perm)]
    best_a_p = A_p[j_p, np.arange(n_perm)]

    U_win = U32[j_p]                # (n_perm, N_tr)
    MOD_p = best_a_p[:, None] * U_win
    Y_pT = Y_p.T
    W_pT = W_p.T
    PER_p = W_pT * (Y_pT * Y_pT - (Y_pT - MOD_p) ** 2)
    best_loto_p = best_dc2_p - np.max(PER_p, axis=1)

    # Exact dual-crossing evaluation inside EVERY scramble
    pa_p = j_p % 360
    c1_p = np.sum(PER_p * diff_c1[pa_p], axis=1)
    c2_p = np.sum(PER_p * diff_c2[pa_p], axis=1)
    dual_p = (c1_p > 3.0) & (c2_p > 3.0)
    best_comb_p = np.where(dual_p, best_loto_p, 0.0)

    p_emp_dc2 = float((np.sum(best_dc2_p >= obs_dc2) + 1) / (n_perm + 1))
    p_emp_loto = float((np.sum(best_loto_p >= obs_loto) + 1) / (n_perm + 1))
    p_emp_comb = float((np.sum(best_comb_p >= obs_comb) + 1) / (n_perm + 1)) if dual_ok else 1.0
    scramble_dual_frac = float(np.mean(dual_p))

    out = {
        "n_tr": n_tr,
        "aen_mas": round(ccds["aen"], 3),
        "red_chi2_agis": round(red_chi2_agis, 2),
        "multipeak_tr_frac": round(ccds["mp_frac"], 3),
        "blended_tr_frac": round(ccds["bl_frac"], 3),
        "pa_grid": pa_grid_best,
        "pa_refined": pa_ref,
        "sigma_pa_deg": sig_pa,
        "rho_3p_mas": rho_best,
        "alpha_3p": a_ref,
        "dchi2_proj": round(obs_dc2, 1),
        "dchi2_unproj_same_geom": round(dc2_unproj, 1),
        "dchi2_loto": round(obs_loto, 1),
        "dc2_c1": round(dc2_c1, 1),
        "dc2_c2": round(dc2_c2, 1),
        "dual_ok": dual_ok,
        "p_emp_dc2": round(p_emp_dc2, 4),
        "p_emp_loto": round(p_emp_loto, 4),
        "p_emp_comb": round(p_emp_comb, 4),
        "scramble_dual_frac": round(scramble_dual_frac, 4),
        "_psi_v": psi_v,
    }

    if do_extra_sigmas:
        for sig, tag in [(SIGMA_55, "s55"), (SIGMA_60, "s60")]:
            Us, _ = build_exact_used_projected_templates(psi_v, G_u, M_inv, X_tr_mean, sig)
            ds = (Us * Us) @ w_tr
            ns = Us @ (w_tr * y_v)
            as_ = np.where(ds > 1e-12, np.maximum(ns / np.maximum(ds, 1e-12), 0.0), 0.0)
            cs = 2.0 * as_ * ns - (as_ * as_) * ds
            js = int(np.argmax(cs))
            pa_s, _, _, _ = refine_pa_and_sigma(psi_v, y_v, w_tr, G_u, M_inv, X_tr_mean, float(PA_GRID[js % 360]), float(RHO_GRID[js // 360]), sig)
            out[f"pa_{tag}"] = pa_s
            out[f"rho_{tag}_mas"] = float(RHO_GRID[js // 360])
            out[f"dchi2_{tag}"] = round(float(cs[js]), 1)
    return out


def verify_exact_projector_unit_test(ccds):
    """Sanity check: verify transit-compressed T(I - P_used) matches brute-force CCD-by-CCD
    projection to machine precision (< 1e-4 relative error) on a real star."""
    t_f, psi_f, y_f, e_f, plx_f, u_f, tid_f = (
        ccds["t"], ccds["psi"], ccds["y"], ccds["e"], ccds["plx"], ccds["u"], ccds["tid"]
    )
    t_yr = (t_f - 2739.375) / 365.25
    psi_r = np.deg2rad(psi_f)
    X_f = np.column_stack([np.sin(psi_r), np.cos(psi_r), t_yr * np.sin(psi_r), t_yr * np.cos(psi_r), plx_f])
    w_ccd = 1.0 / (e_f * e_f)
    Xu, wu = X_f[u_f], w_ccd[u_f]
    M_inv = np.linalg.inv(Xu.T @ (wu[:, None] * Xu))
    b = M_inv @ (Xu.T @ (wu * y_f[u_f]))
    resid_f = y_f - X_f @ b

    # Test template at PA=123 deg, rho=800 mas
    d_ccd = 800.0 * np.cos(np.deg2rad(psi_f - 123.0))
    u_ccd = d_ccd * np.exp(-0.25 * (d_ccd / 45.0) ** 2)
    b_u_exact = M_inv @ (Xu.T @ (wu * u_ccd[u_f]))
    u_ccd_proj = u_ccd - X_f @ b_u_exact

    order = np.argsort(tid_f, kind="mergesort")
    groups = np.split(order, np.flatnonzero(np.diff(tid_f[order])) + 1)
    tr_brute, psi_l, Xm_l, Gu_l, t_l = [], [], [], [], []
    for idx in groups:
        yc, ec = resid_f[idx], e_f[idx]
        med = float(np.median(yc))
        mad = float(1.4826 * np.median(np.abs(yc - med)))
        keep = np.abs(yc - med) <= 4.0 * max(mad, float(np.median(ec)))
        if not keep.any(): keep = np.ones(len(yc), dtype=bool)
        k_idx = idx[keep]
        wk = w_ccd[k_idx]
        w_sum = float(np.sum(wk))
        tr_brute.append(float(np.sum(wk * u_ccd_proj[k_idx]) / w_sum))
        psi_l.append(float(np.mean(psi_f[k_idx])))
        t_l.append(float(np.mean(t_f[k_idx])))
        Xm_l.append((wk[:, None] * X_f[k_idx]).sum(axis=0) / w_sum)
        u_idx = idx[u_f[idx]]
        Gu_l.append((w_ccd[u_idx, None] * X_f[u_idx]).sum(axis=0) if len(u_idx) > 0 else np.zeros(5))

    t_ord = np.argsort(t_l)
    tr_brute = np.asarray(tr_brute)[t_ord]
    psi_v = np.asarray(psi_l)[t_ord]
    Xm = np.asarray(Xm_l)[t_ord]
    Gu = np.asarray(Gu_l)[t_ord]
    d_tr = 800.0 * np.cos(np.deg2rad(psi_v - 123.0))
    u_tr = d_tr * np.exp(-0.25 * (d_tr / 45.0) ** 2)
    tr_fast = u_tr - Xm @ (M_inv @ (Gu.T @ u_tr))
    max_abs = float(np.max(np.abs(tr_brute - tr_fast)))
    max_sig = float(np.max(np.abs(tr_brute)))
    return {"max_abs_diff_mas": round(max_abs, 6), "max_signal_mas": round(max_sig, 4), "rel_err": round(max_abs / max(max_sig, 1e-9), 6)}


def main():
    t0 = time.time()
    sess = requests.Session()
    print("=== PAPER #1 v4: 4-REGION UNBIASED BENCHMARK (120 PAIRS, 1,000 CONTROLS, 400 INJECTIONS) ===", flush=True)

    gs_map = get_dir_files(sess, "Gaia/gdr4/GaiaSource/")
    ea_map = get_dir_files(sess, "Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/")
    nss_dirs = ["Non-single_stars/NssTwoBodyOrbit/", "Non-single_stars/NssAccelerationAstro/",
                "Non-single_stars/NssMultiplicity/", "Non-single_stars/NssResolvedPair/"]
    nss_maps = {nd.split("/")[1]: get_dir_files(sess, f"Gaia/gdr4/{nd}") for nd in nss_dirs}

    region_denoms = {}
    all_pairs_truth = {}
    all_ctrl_meta = {}

    gs_want = [
        "source_id", "ra", "dec", "ra_error", "dec_error", "ra_dec_corr",
        "phot_g_mean_mag", "ruwe", "astrometric_params",
        "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "ipd_gof_harmonic_phase",
        "ipd_frac_odd_win", "astrometric_excess_noise",
    ]

    for reg in REGIONS:
        pf = pq.ParquetFile(HttpRangeFile(gs_map[reg][0], sess=sess))
        have = set(pf.schema_arrow.names)
        use = [c for c in gs_want if c in have]
        gs = pd.concat([pf.read_row_group(rg, columns=use).to_pandas() for rg in range(pf.num_row_groups)], ignore_index=True)

        ra_all = gs["ra"].values
        dec_all = gs["dec"].values
        rae_all = gs["ra_error"].values if "ra_error" in gs.columns else np.full(len(gs), np.nan)
        dece_all = gs["dec_error"].values if "dec_error" in gs.columns else np.full(len(gs), np.nan)
        corr_all = gs["ra_dec_corr"].values if "ra_dec_corr" in gs.columns else np.full(len(gs), np.nan)
        g_all = gs["phot_g_mean_mag"].values
        sid_all = gs["source_id"].values
        ruwe_all = gs["ruwe"].values if "ruwe" in gs.columns else np.full(len(gs), np.nan)
        apar_all = gs["astrometric_params"].values if "astrometric_params" in gs.columns else np.full(len(gs), -1)
        ipd_all = gs["ipd_frac_multi_peak"].values if "ipd_frac_multi_peak" in gs.columns else np.zeros(len(gs))
        amp_all = gs["ipd_gof_harmonic_amplitude"].values if "ipd_gof_harmonic_amplitude" in gs.columns else np.full(len(gs), np.nan)
        ph_all = gs["ipd_gof_harmonic_phase"].values if "ipd_gof_harmonic_phase" in gs.columns else np.full(len(gs), np.nan)
        odd_all = gs["ipd_frac_odd_win"].values if "ipd_frac_odd_win" in gs.columns else np.zeros(len(gs))

        tree = cKDTree(rd2v(ra_all, dec_all))
        prim_idxs = np.where((g_all >= 14.5) & (g_all < 15.95))[0]
        nbrs_5 = tree.query_ball_point(
            rd2v(ra_all[prim_idxs], dec_all[prim_idxs]),
            r=2 * math.sin(math.radians(5.0 / 3600.0) / 2),
        )

        elig_pairs, elig_singles = [], []
        for kp, ia in enumerate(prim_idxs):
            nb = [j for j in nbrs_5[kp] if j != ia]
            sid_a = int(sid_all[ia])
            base_rec = {
                "sid": sid_a, "region": reg, "g_mag": round(float(g_all[ia]), 3),
                "ruwe": round(float(ruwe_all[ia]), 3) if pd.notna(ruwe_all[ia]) else None,
                "astrometric_params": int(apar_all[ia]) if pd.notna(apar_all[ia]) else None,
                "ipd_mp": float(ipd_all[ia]) if pd.notna(ipd_all[ia]) else 0.0,
                "ipd_amp": round(float(amp_all[ia]), 4) if pd.notna(amp_all[ia]) else None,
                "ipd_phase": round(float(ph_all[ia]), 2) if pd.notna(ph_all[ia]) else None,
                "ipd_odd_win": float(odd_all[ia]) if pd.notna(odd_all[ia]) else 0.0,
            }
            if len(nb) == 0:
                elig_singles.append(base_rec)
            else:
                cosd = math.cos(math.radians(dec_all[ia]))
                c25 = []
                for j in nb:
                    dra_as = (ra_all[j] - ra_all[ia]) * cosd * 3600.0
                    ddec_as = (dec_all[j] - dec_all[ia]) * 3600.0
                    sep = math.hypot(dra_as, ddec_as)
                    if sep <= 2.5:
                        dg = float(g_all[j] - g_all[ia]) if pd.notna(g_all[j]) else 99.0
                        pa12 = (math.degrees(math.atan2(dra_as, ddec_as)) + 360.0) % 360.0
                        c25.append((sep, pa12, dg, int(sid_all[j]), j, dra_as * 1000.0, ddec_as * 1000.0))
                if len(c25) == 1:
                    sep, pa12, dg, sid_b, jb, dra_mas, ddec_mas = c25[0]
                    if 0.55 <= sep <= 1.15 and 0.5 <= dg <= 4.0:
                        sig_pa_cat = prop_sigma_pa_deg(
                            dra_mas, ddec_mas,
                            rae_all[ia], dece_all[ia], corr_all[ia],
                            rae_all[jb], dece_all[jb], corr_all[jb],
                        )
                        elig_pairs.append({
                            **base_rec, "sid_b": str(sid_b), "sep_as": round(sep, 4),
                            "pa_true": round(pa12, 2), "sigma_pa_truth_deg": sig_pa_cat,
                            "dG": round(dg, 3), "q_true": round(10.0 ** (-0.4 * dg), 4),
                            "f_ac": round(f_ac_wc1(sep), 4),
                            "ra_err_a_mas": round(float(rae_all[ia]), 3) if pd.notna(rae_all[ia]) else None,
                            "ra_err_b_mas": round(float(rae_all[jb]), 3) if pd.notna(rae_all[jb]) else None,
                        })

        sel_p = [elig_pairs[i] for i in RNG_PAIR.choice(len(elig_pairs), min(N_PAIRS_PER_REG, len(elig_pairs)), replace=False)]
        sel_c = [elig_singles[i] for i in RNG_CTRL.choice(len(elig_singles), min(N_CTRLS_PER_REG, len(elig_singles)), replace=False)]
        for rec in sel_p: all_pairs_truth[rec["sid"]] = rec
        for rec in sel_c: all_ctrl_meta[rec["sid"]] = rec

        region_denoms[reg] = {
            "total_gaia_source": int(len(gs)),
            "prim_14p5_15p95": int(len(prim_idxs)),
            "prim_sids_sample_count": int(len(prim_idxs)),
            "ra_bounds": [round(float(ra_all.min()), 2), round(float(ra_all.max()), 2)],
            "dec_bounds": [round(float(dec_all.min()), 2), round(float(dec_all.max()), 2)],
            "eligible_pairs_0p55_1p15_dG0p5_4": int(len(elig_pairs)),
            "sampled_pairs": len(sel_p),
            "eligible_singles_gt5as": int(len(elig_singles)),
            "sampled_controls": len(sel_c),
            "_prim_sids_set": set(int(x) for x in sid_all[prim_idxs]),
        }
        print(f"  Region {reg}: total={len(gs):6d}, prim={len(prim_idxs):5d}, elig_pairs={len(elig_pairs):3d} (took {len(sel_p)}), elig_singles={len(elig_singles):5d} (took {len(sel_c)}) [{time.time()-t0:.1f}s]", flush=True)

    # Cross-check ALL 1,120 targets against official DR4 NSS tables
    all_target_sids = set(all_pairs_truth) | set(all_ctrl_meta)
    nss_tags = {}
    nss_mult_npairs = {}
    print("\n=== STAGE 1B: CROSS-CHECKING 1,120 TARGETS AGAINST OFFICIAL DR4 NSS TABLES ===", flush=True)
    for nname, nmap in nss_maps.items():
        urls_needed = set()
        for reg in REGIONS:
            for kreg, ulist in nmap.items():
                if reg.startswith(kreg) or kreg.startswith(reg):
                    urls_needed.update(ulist)
        for u in sorted(urls_needed):
            pf = pq.ParquetFile(HttpRangeFile(u, sess=sess))
            names = pf.schema_arrow.names
            if "source_id" not in names: continue
            s_idx = names.index("source_id")
            cols_read = ["source_id"] + (["number_of_pairs"] if (nname == "NssMultiplicity" and "number_of_pairs" in names) else [])
            for rg in range(pf.num_row_groups):
                st = pf.metadata.row_group(rg).column(s_idx).statistics
                if st is not None and not any(st.min <= s <= st.max for s in all_target_sids):
                    continue
                df_n = pf.read_row_group(rg, columns=cols_read).to_pandas()
                s_arr = df_n["source_id"].values
                for k_i, sv in enumerate(s_arr):
                    si = int(sv)
                    if si in all_target_sids:
                        nss_tags.setdefault(si, []).append(nname)
                        if "number_of_pairs" in df_n.columns and pd.notna(df_n["number_of_pairs"].iloc[k_i]):
                            nss_mult_npairs[si] = int(df_n["number_of_pairs"].iloc[k_i])
    print(f"  Tagged {len(nss_tags)} targets across DR4 NSS tables ({time.time()-t0:.1f}s)", flush=True)

    # =========================================================================
    # STAGE 2: STREAM EpochAstrometryGoldenSample, CHECK COMPLETENESS, RUN BLIND PIPELINE
    # =========================================================================
    print("\n=== STAGE 2: STREAMING EpochAstrometryGoldenSample & RUNNING EXACT T(I - P_used) PIPELINE ===", flush=True)
    full_cols = [
        "source_id", "transit_id", "obs_time_tcb", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
        "used_by_agis_al", "multipeak", "blended", "agis_source_excess_noise",
    ]

    blind_preds = {}
    pair_ccds_cache = {}
    clean_ctrl_ccds_for_inj = {reg: [] for reg in REGIONS}
    proj_unit_test = None

    for reg in REGIONS:
        want_reg = {s for s, v in all_pairs_truth.items() if v["region"] == reg} | {s for s, v in all_ctrl_meta.items() if v["region"] == reg}
        prim_set = region_denoms[reg].pop("_prim_sids_set")
        golden_prim_hits = set()
        dfs_reg = []

        for u in ea_map[reg]:
            pf = pq.ParquetFile(HttpRangeFile(u, sess=sess))
            s_idx = pf.schema_arrow.names.index("source_id")
            for rg in range(pf.num_row_groups):
                # First read source_id column only for exact Golden Sample coverage AND fast filtering
                s_col = pf.read_row_group(rg, columns=["source_id"]).column("source_id").to_numpy()
                uniq_s = np.unique(s_col)
                golden_prim_hits.update(prim_set.intersection(int(x) for x in uniq_s))
                hits = want_reg.intersection(int(x) for x in uniq_s)
                if not hits:
                    continue
                t_rg = pf.read_row_group(rg, columns=full_cols).to_pandas()
                dfs_reg.append(t_rg[t_rg["source_id"].isin(hits)])

        region_denoms[reg]["golden_sample_in_14p5_15p95"] = len(golden_prim_hits)
        region_denoms[reg]["golden_sample_coverage_pct"] = round(100.0 * len(golden_prim_hits) / region_denoms[reg]["prim_14p5_15p95"], 3)

        df_reg = pd.concat(dfs_reg, ignore_index=True) if dfs_reg else pd.DataFrame()
        n_done_reg = 0
        for sid, sub in df_reg.groupby("source_id", sort=False):
            si = int(sid)
            ccds = extract_source_ccds(sub)
            if ccds is None:
                continue
            if proj_unit_test is None and si in all_pairs_truth:
                proj_unit_test = verify_exact_projector_unit_test(ccds)
            is_pair = si in all_pairs_truth
            res = run_blind_ccd_pipeline(ccds, RNG_PERM, n_perm=N_PERM, do_extra_sigmas=is_pair)
            if res is None:
                continue
            res["source_id"] = str(si)
            res["nss_tables"] = sorted(set(nss_tags.get(si, [])))
            if si in nss_mult_npairs:
                res["nss_number_of_pairs"] = nss_mult_npairs[si]
            blind_preds[si] = res
            if is_pair:
                pair_ccds_cache[si] = (ccds["psi"], ccds["u"])
            else:
                cm = all_ctrl_meta[si]
                if (
                    len(res["nss_tables"]) == 0
                    and cm["ruwe"] is not None and cm["ruwe"] < 1.4
                    and cm["ipd_mp"] == 0.0
                    and cm["ipd_amp"] is not None and cm["ipd_amp"] < 0.1
                    and len(clean_ctrl_ccds_for_inj[reg]) < N_INJ_PER_REG
                ):
                    clean_ctrl_ccds_for_inj[reg].append((si, ccds))
            n_done_reg += 1
        print(
            f"  Region {reg}: GoldenSample coverage {len(golden_prim_hits)}/{region_denoms[reg]['prim_14p5_15p95']} "
            f"({region_denoms[reg]['golden_sample_coverage_pct']:.2f}%) | processed {n_done_reg}/{len(want_reg)} targets "
            f"| inj pool={len(clean_ctrl_ccds_for_inj[reg])} [{time.time()-t0:.1f}s]",
            flush=True,
        )

    print(f"  Exact T(I - P_used) unit test vs brute-force CCD projection: {proj_unit_test}", flush=True)

    # =========================================================================
    # STAGE 3: REAL-RESIDUAL INJECTION-RECOVERY TEST (200 CLEAN STARS x 2 REGIMES = 400 TRIALS)
    # =========================================================================
    print("\n=== STAGE 3: REAL-RESIDUAL INJECTION-RECOVERY (200 CLEAN CONTROLS x 2 REGIMES) ===", flush=True)
    inj_results = {"regime_A_low_ret": [], "regime_B_full_ret": []}
    for reg in REGIONS:
        for si, ccds in clean_ctrl_ccds_for_inj[reg]:
            pa_inj = float(RNG_INJ.uniform(0.0, 360.0))
            rho_inj = float(RNG_INJ.uniform(550.0, 1150.0))
            dg_inj = float(RNG_INJ.uniform(0.5, 4.0))
            q_inj = 10.0 ** (-0.4 * dg_inj)

            d_ccd = rho_inj * np.cos(np.deg2rad(ccds["psi"] - pa_inj))
            g_exp = np.exp(-0.25 * (d_ccd / SIGMA_PRIMARY) ** 2)
            delta_ccd = (q_inj * d_ccd * g_exp) / (1.0 + q_inj * g_exp)
            y_inj = ccds["y"] + delta_ccd

            # Count N_in: number of distinct transits within +/-15 deg of pa_inj +/- 90 deg
            uniq_tids, first_i = np.unique(ccds["tid"], return_index=True)
            psi_tr_approx = ccds["psi"][first_i]
            n_in_15 = int(np.sum(np.minimum(np.abs(angdiff_deg(psi_tr_approx, pa_inj + 90.0)), np.abs(angdiff_deg(psi_tr_approx, pa_inj - 90.0))) <= 15.0))

            # Regime A: bright-star AGIS-like flagging (90% of |d_AL|<=175 mas CCDs dropped from AGIS fit)
            u_low = ccds["u"].copy()
            in_z = np.abs(d_ccd) <= 175.0
            drop_mask = in_z & (RNG_INJ.random(len(u_low)) < 0.90)
            u_low[drop_mask] = False
            ccds_A = {**ccds, "y": y_inj, "u": u_low}

            # Regime B: 100% AGIS retention on finite CCDs (tests exact (I - P_used) under full absorption)
            ccds_B = {**ccds, "y": y_inj, "u": np.ones_like(ccds["u"], dtype=bool)}

            for rkey, c_mod in [("regime_A_low_ret", ccds_A), ("regime_B_full_ret", ccds_B)]:
                r_out = run_blind_ccd_pipeline(c_mod, RNG_PERM, n_perm=N_PERM, do_extra_sigmas=False)
                if r_out is None:
                    continue
                dpa = float(angdiff_deg(r_out["pa_refined"], pa_inj))
                inj_results[rkey].append({
                    "sid": str(si), "region": reg,
                    "pa_inj": round(pa_inj, 2), "rho_inj_mas": round(rho_inj, 1),
                    "dG_inj": round(dg_inj, 3), "q_inj": round(q_inj, 4), "n_in_15": n_in_15,
                    "pa_refined": r_out["pa_refined"], "dpa_deg": round(dpa, 2),
                    "rho_3p_mas": r_out["rho_3p_mas"], "alpha_3p": r_out["alpha_3p"],
                    "dchi2_proj": r_out["dchi2_proj"], "dchi2_unproj": r_out["dchi2_unproj_same_geom"],
                    "dchi2_loto": r_out["dchi2_loto"], "dual_ok": r_out["dual_ok"],
                    "p_emp_loto": r_out["p_emp_loto"], "p_emp_comb": r_out["p_emp_comb"],
                })
        print(f"  Completed injections for region {reg} [{time.time()-t0:.1f}s]", flush=True)

    # =========================================================================
    # STAGE 4: UNBLIND PAIRS, COMPUTE FULL AUDIT TABLES & SUMMARY STATISTICS
    # =========================================================================
    print("\n=== STAGE 4: UNBLINDING 120 PAIRS & COMPUTING FULL v4 AUDIT ===", flush=True)
    pair_rows = []
    for sid, truth in all_pairs_truth.items():
        if sid not in blind_preds:
            continue
        p = dict(blind_preds[sid])
        psi_v = p.pop("_psi_v")
        pa_t = truth["pa_true"]
        sep_mas = truth["sep_as"] * 1000.0
        dpa_ref = float(angdiff_deg(p["pa_refined"], pa_t))
        dpa_55 = float(angdiff_deg(p["pa_s55"], pa_t))
        dpa_60 = float(angdiff_deg(p["pa_s60"], pa_t))
        n_in_15 = int(np.sum(np.minimum(np.abs(angdiff_deg(psi_v, pa_t + 90.0)), np.abs(angdiff_deg(psi_v, pa_t - 90.0))) <= 15.0))

        # AGIS AF1..AF9 retention at BOTH |d_AL| <= 175 mas and <= 250 mas
        psi_af, u_af = pair_ccds_cache[sid]
        dal_af = np.abs(sep_mas * np.cos(np.deg2rad(psi_af - pa_t)))
        in175 = dal_af <= 175.0
        in250 = dal_af <= 250.0
        out175 = ~in175
        out250 = ~in250

        pair_rows.append({
            **truth, **p,
            "dpa_refined_deg": round(dpa_ref, 2),
            "dpa_s55_deg": round(dpa_55, 2),
            "dpa_s60_deg": round(dpa_60, 2),
            "n_in_15": n_in_15,
            "agis_in175_pct": round(100.0 * float(u_af[in175].mean()), 2) if in175.any() else None,
            "agis_out175_pct": round(100.0 * float(u_af[out175].mean()), 2) if out175.any() else None,
            "agis_in250_pct": round(100.0 * float(u_af[in250].mean()), 2) if in250.any() else None,
            "agis_out250_pct": round(100.0 * float(u_af[out250].mean()), 2) if out250.any() else None,
        })

    ctrl_rows = []
    for sid, meta in all_ctrl_meta.items():
        if sid not in blind_preds:
            continue
        p = dict(blind_preds[sid])
        p.pop("_psi_v", None)
        ph = meta.get("ipd_phase")
        mod180 = round(abs(((p["pa_refined"] - ph + 90.0) % 180.0) - 90.0), 2) if ph is not None else None
        ctrl_rows.append({**meta, **p, "mod180_diff_ipd_phase": mod180})

    df_p = pd.DataFrame(pair_rows)
    df_c = pd.DataFrame(ctrl_rows)
    df_ia = pd.DataFrame(inj_results["regime_A_low_ret"])
    df_ib = pd.DataFrame(inj_results["regime_B_full_ret"])

    # Primary trigger: combined scramble (dual-crossing INSIDE scramble) p_emp_comb < 0.01
    p_trig = df_p["p_emp_comb"] < 0.01
    p_rec5 = p_trig & (df_p["dpa_refined_deg"].abs() <= 5.0)
    c_trig = df_c["p_emp_comb"] < 0.01

    # Also compute exact realized-FPR = 1% empirical LOTO threshold on pre-defined clean controls
    c_is_nss = df_c["nss_tables"].apply(lambda x: len(x) > 0)
    c_clean_std = (~c_is_nss) & df_c["ruwe"].notna() & (df_c["ruwe"] < 1.4) & (df_c["ipd_mp"] == 0.0)
    c_clean_strict = c_clean_std & df_c["ipd_amp"].notna() & (df_c["ipd_amp"] < 0.1)

    c_loto_strict = np.where(df_c.loc[c_clean_strict, "dual_ok"], df_c.loc[c_clean_strict, "dchi2_loto"], 0.0)
    loto_99_strict = float(np.quantile(c_loto_strict, 0.99)) if len(c_loto_strict) else np.nan
    c_loto_std = np.where(df_c.loc[c_clean_std, "dual_ok"], df_c.loc[c_clean_std, "dchi2_loto"], 0.0)
    loto_99_std = float(np.quantile(c_loto_std, 0.99)) if len(c_loto_std) else np.nan

    p_emp_cal_std = df_p["dual_ok"] & (df_p["dchi2_loto"] > loto_99_std)
    p_emp_cal_strict = df_p["dual_ok"] & (df_p["dchi2_loto"] > loto_99_strict)

    # Prevalence and Positive Predictive Value (PPV)
    tot_prim = sum(v["prim_14p5_15p95"] for v in region_denoms.values())
    tot_elig_p = sum(v["eligible_pairs_0p55_1p15_dG0p5_4"] for v in region_denoms.values())
    prev = tot_elig_p / tot_prim

    def calc_ppv(tpr, fpr):
        denom = prev * tpr + (1.0 - prev) * fpr
        return round(100.0 * (prev * tpr) / denom, 2) if denom > 0 else 0.0

    tpr_rec5 = float(p_rec5.mean())
    fpr_all = float(c_trig.mean())
    fpr_std = float((c_clean_std & c_trig).sum() / c_clean_std.sum())
    fpr_strict = float((c_clean_strict & c_trig).sum() / c_clean_strict.sum())

    summary = {
        "N_pairs": len(df_p),
        "N_controls": len(df_c),
        "pair_prevalence_pct": round(100.0 * prev, 3),
        "projector_unit_test": proj_unit_test,
        "pairs_unfiltered_le5": int((df_p["dpa_refined_deg"].abs() <= 5.0).sum()),
        "pairs_unfiltered_med_dpa": round(float(df_p["dpa_refined_deg"].abs().median()), 2),
        "pairs_p_comb_lt01_trig": int(p_trig.sum()),
        "pairs_p_comb_lt01_trig_ci95": clopper_pearson(int(p_trig.sum()), len(df_p)),
        "pairs_p_comb_lt01_rec5": int(p_rec5.sum()),
        "pairs_p_comb_lt01_rec5_ci95": clopper_pearson(int(p_rec5.sum()), len(df_p)),
        "pairs_p_comb_lt01_rec2": int((p_trig & (df_p["dpa_refined_deg"].abs() <= 2.0)).sum()),
        "pairs_p_comb_lt01_rec9": int((p_trig & (df_p["dpa_refined_deg"].abs() <= 9.0)).sum()),
        "pairs_med_dpa_trig": round(float(df_p.loc[p_trig, "dpa_refined_deg"].abs().median()), 2),
        "pairs_med_dpa_rec5": round(float(df_p.loc[p_rec5, "dpa_refined_deg"].abs().median()), 2),
        "pairs_med_sigma_pa_fit": round(float(df_p.loc[p_trig, "sigma_pa_deg"].median()), 2),
        "pairs_med_sigma_pa_truth": round(float(df_p["sigma_pa_truth_deg"].dropna().median()), 3),
        "pairs_p_loto_only_lt01": int((df_p["p_emp_loto"] < 0.01).sum()),
        "pairs_p_loto_and_dual_old": int(((df_p["p_emp_loto"] < 0.01) & df_p["dual_ok"]).sum()),
        "pairs_emp_cal_std_loto_thresh": round(loto_99_std, 1),
        "pairs_emp_cal_std_rec5": int((p_emp_cal_std & (df_p["dpa_refined_deg"].abs() <= 5.0)).sum()),
        "pairs_emp_cal_strict_loto_thresh": round(loto_99_strict, 1),
        "pairs_emp_cal_strict_rec5": int((p_emp_cal_strict & (df_p["dpa_refined_deg"].abs() <= 5.0)).sum()),
        "ctrl_all_p_comb_lt01": int(c_trig.sum()),
        "ctrl_all_p_comb_lt01_ci95": clopper_pearson(int(c_trig.sum()), len(df_c)),
        "ctrl_all_p_loto_only_lt01": int((df_c["p_emp_loto"] < 0.01).sum()),
        "ctrl_nss_N": int(c_is_nss.sum()),
        "ctrl_nss_trig": int((c_is_nss & c_trig).sum()),
        "ctrl_nss_ci95": clopper_pearson(int((c_is_nss & c_trig).sum()), int(c_is_nss.sum())),
        "ctrl_clean_std_N": int(c_clean_std.sum()),
        "ctrl_clean_std_trig": int((c_clean_std & c_trig).sum()),
        "ctrl_clean_std_ci95": clopper_pearson(int((c_clean_std & c_trig).sum()), int(c_clean_std.sum())),
        "ctrl_clean_std_p_loto_only": int((c_clean_std & (df_c["p_emp_loto"] < 0.01)).sum()),
        "ctrl_clean_strict_N": int(c_clean_strict.sum()),
        "ctrl_clean_strict_trig": int((c_clean_strict & c_trig).sum()),
        "ctrl_clean_strict_ci95": clopper_pearson(int((c_clean_strict & c_trig).sum()), int(c_clean_strict.sum())),
        "ppv_pct_all_ctrl": calc_ppv(tpr_rec5, fpr_all),
        "ppv_pct_clean_std": calc_ppv(tpr_rec5, fpr_std),
        "ppv_pct_clean_strict": calc_ppv(tpr_rec5, fpr_strict),
        "inj_A_N": len(df_ia),
        "inj_A_rec5": int(((df_ia["p_emp_comb"] < 0.01) & (df_ia["dpa_deg"].abs() <= 5.0)).sum()),
        "inj_A_med_dpa": round(float(df_ia.loc[df_ia["p_emp_comb"] < 0.01, "dpa_deg"].abs().median()), 2),
        "inj_A_med_rho_ratio": round(float((df_ia.loc[(df_ia["p_emp_comb"] < 0.01) & (df_ia["dpa_deg"].abs() <= 5.0), "rho_3p_mas"] / df_ia.loc[(df_ia["p_emp_comb"] < 0.01) & (df_ia["dpa_deg"].abs() <= 5.0), "rho_inj_mas"]).median()), 3),
        "inj_A_med_proj_ratio": round(float((df_ia.loc[df_ia["p_emp_comb"] < 0.01, "dchi2_proj"] / df_ia.loc[df_ia["p_emp_comb"] < 0.01, "dchi2_unproj"]).median()), 4),
        "inj_B_N": len(df_ib),
        "inj_B_rec5": int(((df_ib["p_emp_comb"] < 0.01) & (df_ib["dpa_deg"].abs() <= 5.0)).sum()),
        "inj_B_med_dpa": round(float(df_ib.loc[df_ib["p_emp_comb"] < 0.01, "dpa_deg"].abs().median()), 2),
        "inj_B_med_rho_ratio": round(float((df_ib.loc[(df_ib["p_emp_comb"] < 0.01) & (df_ib["dpa_deg"].abs() <= 5.0), "rho_3p_mas"] / df_ib.loc[(df_ib["p_emp_comb"] < 0.01) & (df_ib["dpa_deg"].abs() <= 5.0), "rho_inj_mas"]).median()), 3),
        "inj_B_med_proj_ratio": round(float((df_ib.loc[df_ib["p_emp_comb"] < 0.01, "dchi2_proj"] / df_ib.loc[df_ib["p_emp_comb"] < 0.01, "dchi2_unproj"]).median()), 4),
    }

    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out_obj = {
        "protocol": {
            "version": "v4",
            "script_sha256": script_sha256,
            "regions": REGIONS,
            "g_range": [14.5, 15.95],
            "window_class": "1D WC1 (18x12 pix)",
            "rho_grid_mas": [int(x) for x in RHO_GRID],
            "sigma_lsf_mas": [45.0, 55.0, 60.0],
            "astrometric_projection": "Exact non-symmetric used-CCD operator T(I - P_used)",
            "scramble_test_statistic": "Combined S = LOTO * 1[dual_ok] evaluated INSIDE all 1,000 scrambles",
            "n_scrambles_per_source": N_PERM,
            "nominal_alpha": 0.01,
            "rng_seeds": {"pairs": 20261204, "controls": 20261205, "perm": 20261206, "inj": 20261207},
        },
        "region_denominators": region_denoms,
        "summary": summary,
        "pairs": pair_rows,
        "controls": ctrl_rows,
        "injections": inj_results,
    }
    out_path = OUT_DIR / "paper1_v4_audit_results.json"
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("\n=== SUMMARY v4 ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"\nSaved -> {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
