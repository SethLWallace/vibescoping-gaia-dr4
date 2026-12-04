"""
Strictly Frozen 5th-Region Prospective Holdout Validation for S_norm
====================================================================
Freezes the variance- and transit-normalized statistic:
    S_norm = [Delta_chi2_LOTO / (N_tr * max(red_chi2_agis, 1.0))] * 1[dual_ok]
and freezes the single threshold tau_4reg = 99th percentile across ALL 1,000
unselected controls from the 4 development regions (0010, 6001, 2010, B011).

Then streams a brand-new, completely untouched 5th high-latitude sky region
(4010) directly from ESA's Gaia DR4 CDN and evaluates the frozen rule ONCE
on 30 fresh unselected pairs and 250 fresh unselected isolated controls
(ZERO parameter tuning, ZERO peeking).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist

from reproduce_paper1_v4 import (
    HttpRangeFile,
    PA_GRID,
    RHO_GRID,
    SIGMA_PRIMARY,
    angdiff_deg,
    build_exact_used_projected_templates,
    extract_source_ccds,
    get_dir_files,
    rd2v,
    refine_pa_and_sigma,
)

OUT_DIR = Path(__file__).resolve().parent


def cp(k, n):
    if n == 0: return (0.0, 100.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return (round(100 * lo, 2), round(100 * hi, 2))


def run_frozen_s_norm_only(ccds):
    """Exact same T(I - P_used) pipeline as reproduce_paper1_v4.py, computing S_norm directly."""
    t_f, psi_f, y_f, e_f, plx_f, u_f, tid_f = (
        ccds["t"], ccds["psi"], ccds["y"], ccds["e"], ccds["plx"], ccds["u"], ccds["tid"]
    )
    if u_f.sum() < 40:
        return None

    t_yr = (t_f - 2739.375) / 365.25
    psi_r = np.deg2rad(psi_f)
    X_f = np.column_stack([np.sin(psi_r), np.cos(psi_r), t_yr * np.sin(psi_r), t_yr * np.cos(psi_r), plx_f])
    w_all = 1.0 / (e_f * e_f)
    wu, Xu = w_all[u_f], X_f[u_f]
    try:
        M_inv = np.linalg.inv(Xu.T @ (wu[:, None] * Xu))
    except np.linalg.LinAlgError:
        return None
    b = M_inv @ (Xu.T @ (wu * y_f[u_f]))
    resid_f = y_f - X_f @ b
    red_chi2_agis = float(np.mean((resid_f[u_f] / e_f[u_f]) ** 2))

    order = np.argsort(tid_f, kind="mergesort")
    groups = np.split(order, np.flatnonzero(np.diff(tid_f[order])) + 1)
    t_l, psi_l, y_l, w_l, Xm_l, Gu_l = [], [], [], [], [], []
    for idx in groups:
        yc, ec = resid_f[idx], e_f[idx]
        med = float(np.median(yc))
        mad = float(1.4826 * np.median(np.abs(yc - med)))
        keep = np.abs(yc - med) <= 4.0 * max(mad, float(np.median(ec)))
        if not keep.any(): keep = np.ones(len(yc), dtype=bool)
        k_idx = idx[keep]
        wk = w_all[k_idx]
        w_sum = float(np.sum(wk))
        t_l.append(float(np.mean(t_f[k_idx])))
        psi_l.append(float(np.mean(psi_f[k_idx])))
        y_l.append(float(np.sum(wk * resid_f[k_idx]) / w_sum))
        w_l.append(w_sum)
        Xm_l.append((wk[:, None] * X_f[k_idx]).sum(axis=0) / w_sum)
        u_idx = idx[u_f[idx]]
        Gu_l.append((w_all[u_idx, None] * X_f[u_idx]).sum(axis=0) if len(u_idx) > 0 else np.zeros(5))

    n_tr = len(y_l)
    if n_tr < 25:
        return None
    t_ord = np.argsort(t_l)
    psi_v = np.asarray(psi_l)[t_ord]
    y_v = np.asarray(y_l)[t_ord]
    w_tr = np.asarray(w_l)[t_ord]
    Xm = np.asarray(Xm_l)[t_ord]
    Gu = np.asarray(Gu_l)[t_ord]

    U_proj, _ = build_exact_used_projected_templates(psi_v, Gu, M_inv, Xm, SIGMA_PRIMARY)
    den = (U_proj * U_proj) @ w_tr
    num = U_proj @ (w_tr * y_v)
    a = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0)
    dc2 = 2.0 * a * num - (a * a) * den
    j_best = int(np.argmax(dc2))
    obs_dc2 = float(dc2[j_best])
    pa_g = float(PA_GRID[j_best % 360])
    rho_g = float(RHO_GRID[j_best // 360])
    a_best = float(a[j_best])

    mod = a_best * U_proj[j_best]
    per_tr = w_tr * (y_v * y_v - (y_v - mod) ** 2)
    obs_loto = float(obs_dc2 - float(np.max(per_tr)))
    c1 = np.abs(angdiff_deg(psi_v, pa_g + 90.0)) <= 30.0
    c2 = np.abs(angdiff_deg(psi_v, pa_g - 90.0)) <= 30.0
    dc2_c1 = float(np.sum(per_tr[c1])) if c1.any() else 0.0
    dc2_c2 = float(np.sum(per_tr[c2])) if c2.any() else 0.0
    dual_ok = bool(dc2_c1 > 3.0 and dc2_c2 > 3.0)
    S = max(obs_loto, 0.0) if dual_ok else 0.0
    S_norm = S / (n_tr * max(red_chi2_agis, 1.0))

    pa_ref, sig_pa, _, _ = refine_pa_and_sigma(psi_v, y_v, w_tr, Gu, M_inv, Xm, pa_g, rho_g, SIGMA_PRIMARY)
    return {
        "n_tr": n_tr, "red_chi2_agis": round(red_chi2_agis, 3),
        "pa_refined": pa_ref, "sigma_pa_deg": sig_pa, "rho_3p_mas": rho_g,
        "dchi2_proj": round(obs_dc2, 1), "dchi2_loto": round(obs_loto, 1),
        "dual_ok": dual_ok, "S_norm": round(S_norm, 4), "_psi_v": psi_v,
    }


def main():
    t0 = time.time()
    # 1. Compute FROZEN threshold tau_4reg from the 1,000 development controls (0010, 6001, 2010, B011)
    dev = json.loads((OUT_DIR / "paper1_v4_audit_results.json").read_text(encoding="utf-8"))
    dc = pd.DataFrame(dev["controls"])
    s_dev = np.where(dc["dual_ok"], np.maximum(dc["dchi2_loto"], 0.0), 0.0) / (dc["n_tr"] * np.maximum(dc["red_chi2_agis"], 1.0))
    tau_4reg = float(np.quantile(s_dev, 0.99))
    print(f"FROZEN tau_4reg (99th pct of 1,000 dev controls): {tau_4reg:.4f}", flush=True)

    # 2. Pick completely untouched high-latitude region 4010
    sess = requests.Session()
    gs_map = get_dir_files(sess, "Gaia/gdr4/GaiaSource/")
    ea_map = get_dir_files(sess, "Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/")
    HOLD_REG = "4010" if "4010" in gs_map and "4010" in ea_map else "3010"

    pf = pq.ParquetFile(HttpRangeFile(gs_map[HOLD_REG][0], sess=sess))
    gs = pd.concat([pf.read_row_group(rg, columns=["source_id", "ra", "dec", "phot_g_mean_mag", "ruwe", "astrometric_params", "ipd_frac_multi_peak"]).to_pandas() for rg in range(pf.num_row_groups)], ignore_index=True)
    ra_m, dec_m = float(gs["ra"].mean()), float(gs["dec"].mean())
    # Compute approximate Galactic b and ecliptic beta
    r_rad, d_rad = math.radians(ra_m), math.radians(dec_m)
    eps = math.radians(23.43929)
    beta_deg = math.degrees(math.asin(math.sin(d_rad) * math.cos(eps) - math.cos(d_rad) * math.sin(eps) * math.sin(r_rad)))
    ra_ngp, dec_ngp = math.radians(192.85948), math.radians(27.12825)
    b_deg = math.degrees(math.asin(math.sin(d_rad) * math.sin(dec_ngp) + math.cos(d_rad) * math.cos(dec_ngp) * math.cos(r_rad - ra_ngp)))
    print(f"Holdout Region {HOLD_REG}: RA=[{gs['ra'].min():.2f}, {gs['ra'].max():.2f}] Dec=[{gs['dec'].min():.2f}, {gs['dec'].max():.2f}] (b={b_deg:+.1f} deg, beta={beta_deg:+.1f} deg)", flush=True)

    ra_all, dec_all, g_all, sid_all = gs["ra"].values, gs["dec"].values, gs["phot_g_mean_mag"].values, gs["source_id"].values
    tree = cKDTree(rd2v(ra_all, dec_all))
    prim_idxs = np.where((g_all >= 14.5) & (g_all < 15.95))[0]
    nbrs_5 = tree.query_ball_point(rd2v(ra_all[prim_idxs], dec_all[prim_idxs]), r=2 * math.sin(math.radians(5.0 / 3600.0) / 2))

    elig_p, elig_c = [], []
    for kp, ia in enumerate(prim_idxs):
        nb = [j for j in nbrs_5[kp] if j != ia]
        sid_a = int(sid_all[ia])
        if len(nb) == 0:
            elig_c.append({"sid": sid_a, "g_mag": float(g_all[ia]), "ruwe": float(gs["ruwe"].values[ia]) if pd.notna(gs["ruwe"].values[ia]) else None, "ipd_mp": float(gs["ipd_frac_multi_peak"].values[ia]) if pd.notna(gs["ipd_frac_multi_peak"].values[ia]) else 0.0})
        else:
            cosd = math.cos(math.radians(dec_all[ia]))
            c25 = []
            for j in nb:
                dra = (ra_all[j] - ra_all[ia]) * cosd * 3600.0
                ddec = (dec_all[j] - dec_all[ia]) * 3600.0
                sep = math.hypot(dra, ddec)
                if sep <= 2.5:
                    dg = float(g_all[j] - g_all[ia]) if pd.notna(g_all[j]) else 99.0
                    pa12 = (math.degrees(math.atan2(dra, ddec)) + 360.0) % 360.0
                    c25.append((sep, pa12, dg))
            if len(c25) == 1 and 0.55 <= c25[0][0] <= 1.15 and 0.5 <= c25[0][2] <= 4.0:
                elig_p.append({"sid": sid_a, "sep_as": round(c25[0][0], 4), "pa_true": round(c25[0][1], 2), "dG": round(c25[0][2], 3)})

    rng_h = np.random.default_rng(20261209)
    sel_p = [elig_p[i] for i in rng_h.choice(len(elig_p), min(30, len(elig_p)), replace=False)]
    sel_c = [elig_c[i] for i in rng_h.choice(len(elig_c), min(250, len(elig_c)), replace=False)]
    p_map = {x["sid"]: x for x in sel_p}
    c_map = {x["sid"]: x for x in sel_c}
    want = set(p_map) | set(c_map)
    print(f"  Holdout {HOLD_REG}: total={len(gs)}, prim={len(prim_idxs)}, elig_p={len(elig_p)} (took {len(sel_p)}), elig_c={len(elig_c)} (took {len(sel_c)}) [{time.time()-t0:.1f}s]", flush=True)

    full_cols = ["source_id", "transit_id", "obs_time_tcb", "scan_pos_angle",
                 "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
                 "used_by_agis_al", "multipeak", "blended", "agis_source_excess_noise"]
    dfs = []
    for u in ea_map[HOLD_REG]:
        pf_e = pq.ParquetFile(HttpRangeFile(u, sess=sess))
        for rg in range(pf_e.num_row_groups):
            s_col = pf_e.read_row_group(rg, columns=["source_id"]).column("source_id").to_numpy()
            hits = want.intersection(int(x) for x in np.unique(s_col))
            if not hits: continue
            t_rg = pf_e.read_row_group(rg, columns=full_cols).to_pandas()
            dfs.append(t_rg[t_rg["source_id"].isin(hits)])
    df_e = pd.concat(dfs, ignore_index=True)

    p_out, c_out = [], []
    for sid, sub in df_e.groupby("source_id", sort=False):
        si = int(sid)
        ccds = extract_source_ccds(sub)
        if ccds is None: continue
        res = run_frozen_s_norm_only(ccds)
        if res is None: continue
        psi_v = res.pop("_psi_v")
        if si in p_map:
            tr = p_map[si]
            dpa = float(angdiff_deg(res["pa_refined"], tr["pa_true"]))
            n_in = int(np.sum(np.minimum(np.abs(angdiff_deg(psi_v, tr["pa_true"] + 90.0)), np.abs(angdiff_deg(psi_v, tr["pa_true"] - 90.0))) <= 15.0))
            p_out.append({**tr, **res, "dpa_deg": round(dpa, 2), "n_in_15": n_in})
        elif si in c_map:
            c_out.append({**c_map[si], **res})

    df_po = pd.DataFrame(p_out)
    df_co = pd.DataFrame(c_out)
    c_fp = df_co["S_norm"] > tau_4reg
    p_tr = df_po["S_norm"] > tau_4reg
    p_ok = p_tr & (df_po["dpa_deg"].abs() <= 5.0)
    p9 = df_po["n_in_15"] >= 9
    p9_ok = p9 & p_ok

    summary = {
        "holdout_region": HOLD_REG,
        "ra_bounds": [round(float(gs["ra"].min()), 2), round(float(gs["ra"].max()), 2)],
        "dec_bounds": [round(float(gs["dec"].min()), 2), round(float(gs["dec"].max()), 2)],
        "b_deg": round(b_deg, 1), "beta_deg": round(beta_deg, 1),
        "frozen_tau_4reg": round(tau_4reg, 4),
        "N_ctrl": len(df_co), "ctrl_fp": int(c_fp.sum()), "ctrl_fpr_pct": round(100 * c_fp.mean(), 2), "ctrl_ci95": cp(int(c_fp.sum()), len(df_co)),
        "N_pairs": len(df_po), "pairs_trig": int(p_tr.sum()), "pairs_rec5": int(p_ok.sum()),
        "pairs_rec5_pct": round(100 * p_ok.mean(), 1), "pairs_rec5_ci95": cp(int(p_ok.sum()), len(df_po)),
        "N_in9_tot": int(p9.sum()), "N_in9_rec5": int(p9_ok.sum()), "N_in9_rec5_pct": round(100 * p9_ok.sum() / max(int(p9.sum()), 1), 1),
        "N_in9_ci95": cp(int(p9_ok.sum()), int(p9.sum())),
        "med_abs_dpa_rec5": round(float(df_po.loc[p_ok, "dpa_deg"].abs().median()), 2),
        "med_N_tr_ctrl": float(df_co["n_tr"].median()),
    }
    (OUT_DIR / "paper1_v6_holdout5_results.json").write_text(json.dumps({"summary": summary, "pairs": p_out, "controls": c_out}, indent=2), encoding="utf-8")
    print("\n=== STRICTLY FROZEN 5TH-REGION HOLDOUT RESULT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
