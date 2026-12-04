import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

BASE = Path(__file__).resolve().parent
d4 = json.loads((BASE / "paper1_v4_audit_results.json").read_text(encoding="utf-8"))
d5 = json.loads((BASE / "paper1_v6_holdout5_results.json").read_text(encoding="utf-8"))

p = pd.DataFrame(d4["pairs"])
c = pd.DataFrame(d4["controls"])
ia = pd.DataFrame(d4["injections"]["regime_A_low_ret"])
ib = pd.DataFrame(d4["injections"]["regime_B_full_ret"])
rd = d4["region_denominators"]
REGIONS = ["0010", "6001", "2010", "B011"]
prev4 = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS) / sum(rd[r]["prim_14p5_15p95"] for r in REGIONS)

for df_ in (p, c):
    df_["S"] = np.where(df_["dual_ok"], np.maximum(df_["dchi2_loto"], 0.0), 0.0)
    df_["S_norm"] = df_["S"] / (df_["n_tr"] * np.maximum(df_["red_chi2_agis"], 1.0))

p["ok5"] = p["dpa_refined_deg"].abs() <= 5.0
c["loro_sn_fp"] = False
c["loro_raw_fp"] = False
p["loro_sn_tr"] = False
for hold in REGIONS:
    t_sn = float(np.quantile(c.loc[c["region"] != hold, "S_norm"].values, 0.99))
    t_raw = float(np.quantile(c.loc[c["region"] != hold, "S"].values, 0.99))
    mc = c["region"] == hold
    mp = p["region"] == hold
    c.loc[mc, "loro_sn_fp"] = c.loc[mc, "S_norm"] > t_sn
    c.loc[mc, "loro_raw_fp"] = c.loc[mc, "S"] > t_raw
    p.loc[mp, "loro_sn_tr"] = p.loc[mp, "S_norm"] > t_sn
p["loro_sn_ok5"] = p["loro_sn_tr"] & p["ok5"]

# 1. Exact mutually exclusive partition of the 1,000 controls!
c_nss = c["nss_tables"].apply(len) > 0
c_orb = c["astrometric_params"].isin([2015, 2079])
c_other_nss = c_nss & (~c_orb)
c_clean = (~c_nss) & c["ruwe"].notna() & (c["ruwe"] < 1.4) & (c["ipd_mp"] == 0)
c_hi_nonnss = (~c_nss) & (~c_clean)

print("=== 1. MUTUALLY EXCLUSIVE PARTITION OF 1,000 CONTROLS ===")
assert int(c_clean.sum() + c_orb.sum() + c_other_nss.sum() + c_hi_nonnss.sum()) == 1000
assert int((c_clean & c_orb).sum() + (c_clean & c_other_nss).sum() + (c_orb & c_hi_nonnss).sum()) == 0
for lbl, m in [
    ("1. Clean single (non-NSS, RUWE<1.4, mp=0)", c_clean),
    ("2. Orbital/accel NSS (params 2015/2079)", c_orb),
    ("3. Other NSS (non-2015/2079)", c_other_nss),
    ("4. Non-NSS high-RUWE/NaN/mp>0", c_hi_nonnss),
]:
    n = int(m.sum())
    fp_sn = int((m & c["loro_sn_fp"]).sum())
    fp_raw = int((m & c["loro_raw_fp"]).sum())
    p31 = int((m & (c["astrometric_params"] == 31)).sum())
    print(f"  {lbl:44s}: N={n:3d} | S_norm FP={fp_sn:2d} ({100*fp_sn/n:5.2f}%) | Raw S FP={fp_raw:2d} ({100*fp_raw/n:5.2f}%) | params=31 count={p31}")

print("\nExact 5 'Other NSS' controls:")
for _, r in c[c_other_nss].iterrows():
    print(f"  reg={r['region']} sid={r['source_id']} params={r['astrometric_params']} ruwe={r['ruwe']} ipd_mp={r['ipd_mp']} nss={r['nss_tables']} red_chi2={r['red_chi2_agis']:.2f} S={r['S']:.1f} S_norm={r['S_norm']:.2f} sn_fp={r['loro_sn_fp']} raw_fp={r['loro_raw_fp']}")

print("\nAlso raw S triggers on the 89 orbital/accel NSS controls at clean-control LORO tau (~100):")
c_raw_clean_fp = np.zeros(len(c), dtype=bool)
for hold in REGIONS:
    t_cl = float(np.quantile(c.loc[c_clean & (c["region"] != hold), "S"].values, 0.99))
    c_raw_clean_fp[c["region"] == hold] = c.loc[c["region"] == hold, "S"].values > t_cl
print(f"  Raw S @ clean-control 99th pct (~100) on 89 orb/accel NSS: {int((c_orb & c_raw_clean_fp).sum())}/89 ({100*(c_orb & c_raw_clean_fp).sum()/89:.1f}%)")
print(f"  Raw S @ all-control 99th pct (12-34k) on 89 orb/accel NSS: {int((c_orb & c['loro_raw_fp']).sum())}/89 ({100*(c_orb & c['loro_raw_fp']).sum()/89:.1f}%)")

# 2. Population-weighted FPR across the 4 dev regions (weighted by isolated parent stars!)
print("\n=== 2. POPULATION-WEIGHTED FPR & NON-CLEAN CLASS PPV ===")
iso_counts = {r: rd[r]["eligible_singles_gt5as"] for r in REGIONS}
w_iso_tot = sum(iso_counts.values())
reg_fprs = {r: float(c.loc[c["region"] == r, "loro_sn_fp"].mean()) for r in REGIONS}
pop_fpr = sum(iso_counts[r] * reg_fprs[r] for r in REGIONS) / w_iso_tot
pop_fpr_se = float(np.sqrt(sum(((iso_counts[r]/w_iso_tot)**2) * reg_fprs[r]*(1-reg_fprs[r])/250.0 for r in REGIONS)))
print("  Parent isolated (>5\") per region:", iso_counts, f"total={w_iso_tot}")
print("  Per-region FPR:", {r: f"{100*v:.2f}%" for r, v in reg_fprs.items()})
print(f"  Equal-allocation pooled FPR: {100*c['loro_sn_fp'].mean():.2f}% (10/1000)")
print(f"  Population-weighted FPR:     {100*pop_fpr:.2f}% +/- {100*pop_fpr_se:.2f}% (1-sigma stratified SE)")

# Recompute pop-wt PPV using pop_fpr as well!
w_p_tot = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS)
pop_rec = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] * float(p.loc[p["region"] == r, "loro_sn_ok5"].mean()) for r in REGIONS) / w_p_tot
pop_trig = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] * float(p.loc[p["region"] == r, "loro_sn_tr"].mean()) for r in REGIONS) / w_p_tot
ppv_both_pop = 100.0 * (prev4 * pop_rec) / (prev4 * pop_trig + (1 - prev4) * pop_fpr)
print(f"  Pop-weighted PPV using pop-weighted FPR: {ppv_both_pop:.1f}%")

# Non-clean class PPV (Claude Sec 4 check!)
f_nonclean = float((~c_clean).mean())  # 163/1000 = 0.163
# Exact Bayes: P(pair | non-clean) = pi / [pi + (1-pi)*0.163] (since 100% of pairs are non-clean!)
pi_nc = prev4 / (prev4 + (1.0 - prev4) * f_nonclean)
fpr_nc = float(c.loc[~c_clean, "loro_sn_fp"].mean())  # 10/163
ppv_nc = 100.0 * (pi_nc * (71.0/120.0)) / (pi_nc * (76.0/120.0) + (1.0 - pi_nc) * fpr_nc)
print(f"  Non-clean class check (Claude Sec 4): f_nonclean={f_nonclean:.3f}, pi_nonclean={100*pi_nc:.2f}%, FPR_nc={100*fpr_nc:.2f}% -> PPV_nc={ppv_nc:.2f}% (exact algebraic identity with field PPV {100*(prev4*(71/120))/(prev4*(76/120)+(1-prev4)*(10/1000)):.2f}%!)")

# 3. Empirical projector ratio distributions (median + IQR) for ChatGPT Sec 3!
print("\n=== 3. EMPIRICAL PROJECTOR RATIO DISTRIBUTIONS (MEDIAN & IQR) ===")
print("p cols:", [k for k in p.columns if "chi2" in k or "proj" in k or "agis" in k])
c_host = c[["source_id", "n_tr", "red_chi2_agis"]].rename(columns={"source_id": "sid"})
taus_sn = {hold: float(np.quantile(c.loc[c["region"] != hold, "S_norm"].values, 0.99)) for hold in REGIONS}
for dfi in (ia, ib):
    m = dfi.merge(c_host, on="sid", how="left")
    dfi["S"] = np.where(dfi["dual_ok"], np.maximum(dfi["dchi2_loto"], 0.0), 0.0)
    dfi["S_norm"] = dfi["S"] / (m["n_tr"].values * np.maximum(m["red_chi2_agis"].values, 1.0))
    dfi["ok5"] = dfi["dpa_deg"].abs() <= 5.0
    dfi["loro_sn_ok5"] = np.array([dfi.loc[i, "S_norm"] > taus_sn[dfi.loc[i, "region"]] for i in range(len(dfi))]) & dfi["ok5"]

ok_p = p[p["loro_sn_ok5"]]
for lbl, df_, col_p, col_u in [
    ("Real pairs (N=71 S_norm LORO <=5 deg)", ok_p, "dchi2_proj", "dchi2_unproj_same_geom"),
    ("Real pairs (all N=120)", p, "dchi2_proj", "dchi2_unproj_same_geom"),
    ("Inj Regime A (S_norm LORO <=5 deg)", ia[ia["loro_sn_ok5"]], "dchi2_proj", "dchi2_unproj"),
    ("Inj Regime A (unthresholded <=5 deg)", ia[ia["ok5"]], "dchi2_proj", "dchi2_unproj"),
    ("Inj Regime A (all 200)", ia, "dchi2_proj", "dchi2_unproj"),
    ("Inj Regime B (S_norm LORO <=5 deg)", ib[ib["loro_sn_ok5"]], "dchi2_proj", "dchi2_unproj"),
    ("Inj Regime B (unthresholded <=5 deg)", ib[ib["ok5"]], "dchi2_proj", "dchi2_unproj"),
    ("Inj Regime B (all 200)", ib, "dchi2_proj", "dchi2_unproj"),
]:
    if col_p in df_.columns and col_u in df_.columns:
        r = (df_[col_p] / df_[col_u]).replace([np.inf, -np.inf], np.nan).dropna()
        q25, q50, q75 = np.percentile(r, [25, 50, 75])
        print(f"  {lbl:42s} (N={len(r):3d}): med={q50:.4f}, IQR=[{q25:.4f}, {q75:.4f}]")

# 4. AGIS retention exact denominators & aggregation (ChatGPT Sec 6!)
print("\n=== 4. AGIS RETENTION EXACT DENOMINATORS & PER-PAIR AGGREGATION ===")
for col in ["agis_in175_pct", "agis_out175_pct", "agis_in250_pct", "agis_out250_pct"]:
    s = p[col].dropna()
    print(f"  {col:16s}: N_pairs={len(s):3d}/120 | med={s.median():5.1f}% | mean={s.mean():5.1f}% | >=50%: {int((s>=50).sum())}/{len(s)} ({100*(s>=50).mean():.1f}%)")

# 5. Export full ROC operating-point CSV table (ChatGPT Sec 6!)
rows = []
p9_m = p["n_in_15"] >= 9
for stat_name, col, grid in [
    ("S_norm", "S_norm", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.286, 4.5, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]),
    ("S_raw", "S", [0.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 15000.0, 20000.0, 30000.0, 50000.0]),
]:
    for thr in grid:
        fp_c = int((c[col] > thr).sum())
        tp_all = int(((p[col] > thr) & p["ok5"]).sum())
        tr_all = int((p[col] > thr).sum())
        tp_9 = int(((p.loc[p9_m, col] > thr) & p.loc[p9_m, "ok5"]).sum())
        rows.append({
            "statistic": stat_name, "evaluation": "dev_pooled_in_sample", "threshold": thr,
            "fp_ctrl": fp_c, "n_ctrl": 1000, "fpr_pct": round(100*fp_c/1000, 2),
            "trig_all": tr_all, "tp_all": tp_all, "n_pos_all": 120, "tpr_all_pct": round(100*tp_all/120, 1),
            "tp_nin9": tp_9, "n_pos_nin9": 81, "tpr_nin9_pct": round(100*tp_9/81, 1),
        })
# Append LORO OOS and Frozen 3010 Holdout operating points!
rows.append({
    "statistic": "S_norm", "evaluation": "dev_4fold_LORO_OOS", "threshold": "4.20/5.10/3.69/4.71",
    "fp_ctrl": 10, "n_ctrl": 1000, "fpr_pct": 1.00,
    "trig_all": 76, "tp_all": 71, "n_pos_all": 120, "tpr_all_pct": 59.2,
    "tp_nin9": 67, "n_pos_nin9": 81, "tpr_nin9_pct": 82.7,
})
rows.append({
    "statistic": "S_raw", "evaluation": "dev_4fold_LORO_OOS", "threshold": "11.8k-33.8k",
    "fp_ctrl": 12, "n_ctrl": 1000, "fpr_pct": 1.20,
    "trig_all": 27, "tp_all": 26, "n_pos_all": 120, "tpr_all_pct": 21.7,
    "tp_nin9": 25, "n_pos_nin9": 81, "tpr_nin9_pct": 30.9,
})
rows.append({
    "statistic": "S_norm", "evaluation": "frozen_holdout_3010", "threshold": 4.286,
    "fp_ctrl": 3, "n_ctrl": 250, "fpr_pct": 1.20,
    "trig_all": 17, "tp_all": 15, "n_pos_all": 30, "tpr_all_pct": 50.0,
    "tp_nin9": 15, "n_pos_nin9": 18, "tpr_nin9_pct": 83.3,
})
roc_df = pd.DataFrame(rows)
roc_df.to_csv(BASE / "roc_operating_points.csv", index=False, lineterminator="\n")
print(f"\nSaved {len(roc_df)} rows -> roc_operating_points.csv")
