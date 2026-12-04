import json
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

def cp(k, n):
    if n == 0: return (0.0, 100.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return (round(100 * lo, 2), round(100 * hi, 2))

d = json.loads(open("paper1_v4_audit_results.json", encoding="utf-8").read())
p = pd.DataFrame(d["pairs"])
c = pd.DataFrame(d["controls"])
ia = pd.DataFrame(d["injections"]["regime_A_low_ret"])
ib = pd.DataFrame(d["injections"]["regime_B_full_ret"])
rd = d["region_denominators"]
REGIONS = ["0010", "6001", "2010", "B011"]
prev = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS) / sum(rd[r]["prim_14p5_15p95"] for r in REGIONS)

print("INJ COLS:", list(ia.columns))

for df_ in (p, c):
    df_["S"] = np.where(df_["dual_ok"], np.maximum(df_["dchi2_loto"], 0.0), 0.0)
    df_["S_norm"] = df_["S"] / (df_["n_tr"] * np.maximum(df_["red_chi2_agis"], 1.0))

# Join n_tr and red_chi2_agis of host clean control onto injections (remember injections were into clean controls where red_chi2_agis ~ 1.0!)
c_host = c[["source_id", "n_tr", "red_chi2_agis"]].rename(columns={"source_id": "sid"})
for lbl, dfi in [("A", ia), ("B", ib)]:
    m = dfi.merge(c_host, on="sid", how="left")
    dfi["n_tr"] = m["n_tr"].values
    dfi["host_red_chi2"] = m["red_chi2_agis"].values
    dfi["S"] = np.where(dfi["dual_ok"], np.maximum(dfi["dchi2_loto"], 0.0), 0.0)
    dfi["S_norm_approx"] = dfi["S"] / (dfi["n_tr"] * np.maximum(dfi["host_red_chi2"], 1.0))

p["is_ok5"] = p["dpa_refined_deg"].abs() <= 5.0

# 4-fold LORO on ALL 1,000 unselected controls using S_norm!
p["loro_all_tr"] = False
p["loro_all_ok5"] = False
c["loro_all_fp"] = False
taus = {}
reg_rec = {}
reg_trig = {}
print("\n=== 1. 4-FOLD LORO ON ALL 1,000 UNSELECTED CONTROLS (SCORE = S_norm) ===")
for hold in REGIONS:
    tau = float(np.quantile(c.loc[c["region"] != hold, "S_norm"].values, 0.99))
    taus[hold] = round(tau, 3)
    mc = c["region"] == hold
    mp = p["region"] == hold
    c.loc[mc, "loro_all_fp"] = c.loc[mc, "S_norm"] > tau
    p.loc[mp, "loro_all_tr"] = p.loc[mp, "S_norm"] > tau
    p.loc[mp, "loro_all_ok5"] = (p.loc[mp, "S_norm"] > tau) & p.loc[mp, "is_ok5"]
    fp = int(c.loc[mc, "loro_all_fp"].sum())
    pt = int(p.loc[mp, "loro_all_tr"].sum())
    pr = int(p.loc[mp, "loro_all_ok5"].sum())
    mp9 = mp & (p["n_in_15"] >= 9)
    p9r = int(p.loc[mp9, "loro_all_ok5"].sum())
    reg_rec[hold] = pr / 30.0
    reg_trig[hold] = pt / 30.0
    print(f"  Hold {hold}: tau={tau:.2f} | ctrl={fp}/250 ({100*fp/250:.2f}%) | pairs trig={pt}/30, rec5={pr}/30 | N_in>=9: {p9r}/{int(mp9.sum())}")

fp_tot = int(c["loro_all_fp"].sum())
pt_tot = int(p["loro_all_tr"].sum())
pr_tot = int(p["loro_all_ok5"].sum())
p9_n = int((p["n_in_15"] >= 9).sum())
p9_r = int((p["loro_all_ok5"] & (p["n_in_15"] >= 9)).sum())
p9_t = int((p["loro_all_tr"] & (p["n_in_15"] >= 9)).sum())
p_nb9_n = int(((p["region"] != "B011") & (p["n_in_15"] >= 9)).sum())
p_nb9_r = int(((p["region"] != "B011") & (p["n_in_15"] >= 9) & p["loro_all_ok5"]).sum())

w_tot = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS)
pop_rec = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] * reg_rec[r] for r in REGIONS) / w_tot
pop_trig = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] * reg_trig[r] for r in REGIONS) / w_tot
pop_se = np.sqrt(sum(((rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"]/w_tot)**2) * reg_rec[r]*(1-reg_rec[r])/30.0 for r in REGIONS))

fpr_all = fp_tot / 1000.0
ppv_eq = 100.0 * (prev * (pr_tot / 120.0)) / (prev * (pt_tot / 120.0) + (1 - prev) * fpr_all)
ppv_pop = 100.0 * (prev * pop_rec) / (prev * pop_trig + (1 - prev) * fpr_all)

print(f"  POOLED ALL-1000 OOS FPR: {fp_tot}/1000 ({100*fpr_all:.2f}%, CI {cp(fp_tot,1000)})")
print(f"  POOLED PAIRS: trig={pt_tot}/120, rec5={pr_tot}/120 ({100*pr_tot/120:.1f}%, CI {cp(pr_tot,120)}), purity={pr_tot}/{pt_tot} ({100*pr_tot/pt_tot:.1f}%)")
print(f"  POP-WEIGHTED (748 pairs): {100*pop_rec:.1f}% +/- {100*pop_se:.1f}% (1-sigma SE)")
print(f"  N_in>=9: trig={p9_t}/{p9_n}, rec5={p9_r}/{p9_n} ({100*p9_r/p9_n:.1f}%, CI {cp(p9_r,p9_n)}), med|dPA|={p.loc[p['loro_all_ok5']&(p['n_in_15']>=9),'dpa_refined_deg'].abs().median():.3f} deg (all 71 rec: {p.loc[p['loro_all_ok5'],'dpa_refined_deg'].abs().median():.3f} deg)")
print(f"  EXCLUDING B011 N_in>=9: {p_nb9_r}/{p_nb9_n} ({100*p_nb9_r/p_nb9_n:.1f}%, CI {cp(p_nb9_r,p_nb9_n)})")
print(f"  CORRECTED PPV_orient (ALL 1000, ZERO FLAG CUTS): eq-wt={ppv_eq:.1f}% | pop-wt={ppv_pop:.1f}%")
print(f"  Rejected vs unfiltered (82/120): rej={int((~p['loro_all_tr']).sum())} (good={int(((~p['loro_all_tr'])&p['is_ok5']).sum())}, bad={int(((~p['loro_all_tr'])&(~p['is_ok5'])).sum())}) | trig>5: N_in=0:{int((p['loro_all_tr']&(~p['is_ok5'])&(p['n_in_15']==0)).sum())}, N_in>0:{int((p['loro_all_tr']&(~p['is_ok5'])&(p['n_in_15']>0)).sum())}")

# Stratify pairs under S_norm LORO
print("\n=== 2. S_norm LORO STRATIFICATIONS (PAIRS N=120) ===")
for name, m in [
    ("N_in <= 4", p["n_in_15"] <= 4),
    ("N_in 5-8", p["n_in_15"].between(5, 8)),
    ("N_in >= 9", p["n_in_15"] >= 9),
    ("rho 0.55-0.75", p["sep_as"] < 0.75),
    ("rho 0.75-0.95", (p["sep_as"] >= 0.75) & (p["sep_as"] < 0.95)),
    ("rho 0.95-1.15", p["sep_as"] >= 0.95),
    ("dG 0.5-1.5", p["dG"] < 1.5),
    ("dG 1.5-2.5", (p["dG"] >= 1.5) & (p["dG"] < 2.5)),
    ("dG 2.5-4.0", p["dG"] >= 2.5),
    ("Non-NSS", p["nss_tables"].apply(len) == 0),
    ("NssMultiplicity only", p["nss_tables"].apply(lambda x: x == ["NssMultiplicity"])),
    ("+NssResolvedPair", p["nss_tables"].apply(lambda x: "NssResolvedPair" in x)),
    ("params=31 (all)", p["astrometric_params"] == 31),
    ("params=95 (all)", p["astrometric_params"] == 95),
    ("params=31 (N_in>=9)", (p["astrometric_params"] == 31) & (p["n_in_15"] >= 9)),
    ("params=95 (N_in>=9)", (p["astrometric_params"] == 95) & (p["n_in_15"] >= 9)),
]:
    k = int((m & p["loro_all_ok5"]).sum()); n = int(m.sum())
    print(f"  {name:24s}: {k:2d}/{n:3d} ({100*k/max(n,1):5.1f}%, CI {cp(k,n)})")

# Stratify controls under S_norm LORO (ALL 1,000!)
print("\n=== 3. S_norm LORO CONTROL BREAKDOWN (ALL 1,000!) ===")
c_nss = c["nss_tables"].apply(len) > 0
c_hi = (~c_nss) & (c["ruwe"].isna() | (c["ruwe"] >= 1.4) | (c["ipd_mp"] > 0))
c_std = (~c_nss) & c["ruwe"].notna() & (c["ruwe"] < 1.4) & (c["ipd_mp"] == 0)
c_str = c_std & c["ipd_amp"].notna() & (c["ipd_amp"] < 0.1)
c_amp_hi = c_std & (c["ipd_amp"].isna() | (c["ipd_amp"] >= 0.1))
for name, m in [
    ("ALL 1,000", pd.Series([True]*len(c))),
    ("DR4 NSS (N=94)", c_nss),
    ("Non-NSS RUWE>=1.4/NaN/mp>0 (N=69)", c_hi),
    ("Non-NSS RUWE<1.4, mp=0 (N=837)", c_std),
    ("  -> amp >= 0.1 (N=205)", c_amp_hi),
    ("  -> amp < 0.1 (N=632)", c_str),
    ("params == 31 (N=2)", c["astrometric_params"] == 31),
    ("params == 95 (N=909)", c["astrometric_params"] == 95),
    ("params in {2015,2079} (N=89)", c["astrometric_params"].isin([2015, 2079])),
]:
    k = int((m & c["loro_all_fp"]).sum()); n = int(m.sum())
    print(f"  {name:36s}: {k:2d}/{n:4d} ({100*k/max(n,1):5.2f}%, CI {cp(k,n)})")

q1, q2 = c["n_tr"].quantile([1/3, 2/3]).values
print(f"  All 1,000 controls by N_tr tertiles (q={q1:.0f}, {q2:.0f}):")
for lbl, m in [(f"<= {q1:.0f}", c["n_tr"] <= q1), (f"{q1:.0f}-{q2:.0f}", (c["n_tr"] > q1) & (c["n_tr"] <= q2)), (f"> {q2:.0f}", c["n_tr"] > q2)]:
    k = int((m & c["loro_all_fp"]).sum()); n = int(m.sum())
    print(f"    N_tr {lbl:8s}: {k:2d}/{n:3d} ({100*k/n:.2f}%)")

# Injections under S_norm LORO (using host_red_chi2; note Regime A/B have red_chi2_agis ~ 1.0 on clean hosts!)
print("\n=== 4. INJECTIONS UNDER S_norm LORO (ALL-1000 THRESHOLDS) ===")
for lbl, dfi in [("Regime A (90% masked)", ia), ("Regime B (100% retained)", ib)]:
    ok_l = np.zeros(len(dfi), dtype=bool)
    for hold in REGIONS:
        m = dfi["region"] == hold
        ok_l[m] = (dfi.loc[m, "S_norm_approx"] > taus[hold]) & (dfi.loc[m, "dpa_deg"].abs() <= 5.0)
    print(f"  {lbl}: all={ok_l.sum()}/200 ({100*ok_l.mean():.1f}%) | N_in<=4: {(ok_l&(dfi['n_in_15']<=4)).sum()}/{(dfi['n_in_15']<=4).sum()} | 5-8: {(ok_l&dfi['n_in_15'].between(5,8)).sum()}/{dfi['n_in_15'].between(5,8).sum()} | >=9: {(ok_l&(dfi['n_in_15']>=9)).sum()}/{(dfi['n_in_15']>=9).sum()} ({100*(ok_l&(dfi['n_in_15']>=9)).sum()/(dfi['n_in_15']>=9).sum():.1f}%)")

# ROC points for S_norm!
print("\n=== 5. ROC CURVE KEY OPERATING POINTS FOR S_norm ===")
for thr in [0.5, 1.0, 2.0, 4.5, 8.0, 15.0, 30.0]:
    f_all = (c["S_norm"] > thr).mean()
    f_std = (c.loc[c_std, "S_norm"] > thr).mean()
    f_str = (c.loc[c_str, "S_norm"] > thr).mean()
    r_all = ((p["S_norm"] > thr) & p["is_ok5"]).mean()
    r_9 = ((p.loc[p["n_in_15"]>=9, "S_norm"] > thr) & p.loc[p["n_in_15"]>=9, "is_ok5"]).mean()
    print(f"  S_norm>{thr:4.1f}: FPR_all1000={100*f_all:5.2f}%, FPR_std837={100*f_std:5.2f}%, FPR_str632={100*f_str:5.2f}% | Rec5_all={100*r_all:5.1f}%, Rec5_Nin>=9={100*r_9:5.1f}%")
