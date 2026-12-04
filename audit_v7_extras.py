import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, pearsonr, spearmanr

BASE = Path(__file__).resolve().parent
d4 = json.loads((BASE / "paper1_v4_audit_results.json").read_text(encoding="utf-8"))
d5 = json.loads((BASE / "paper1_v6_holdout5_results.json").read_text(encoding="utf-8"))

p = pd.DataFrame(d4["pairs"])
c = pd.DataFrame(d4["controls"])
p5 = pd.DataFrame(d5["pairs"])
c5 = pd.DataFrame(d5["controls"])
rd = d4["region_denominators"]
REGIONS = ["0010", "6001", "2010", "B011"]
prev4 = sum(rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS) / sum(rd[r]["prim_14p5_15p95"] for r in REGIONS)
prev5 = 343.0 / 35157.0

def cp(k, n):
    if n == 0: return (0.0, 100.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return (round(100 * lo, 2), round(100 * hi, 2))

for df_ in (p, c):
    df_["S"] = np.where(df_["dual_ok"], np.maximum(df_["dchi2_loto"], 0.0), 0.0)
    df_["S_norm"] = df_["S"] / (df_["n_tr"] * np.maximum(df_["red_chi2_agis"], 1.0))

p["ok5"] = p["dpa_refined_deg"].abs() <= 5.0
p["loro_tr"] = False
c["loro_fp"] = False
taus = {}
for hold in REGIONS:
    tau = float(np.quantile(c.loc[c["region"] != hold, "S_norm"].values, 0.99))
    taus[hold] = tau
    p.loc[p["region"] == hold, "loro_tr"] = p.loc[p["region"] == hold, "S_norm"] > tau
    c.loc[c["region"] == hold, "loro_fp"] = c.loc[c["region"] == hold, "S_norm"] > tau
p["loro_ok5"] = p["loro_tr"] & p["ok5"]

# 1. Exact class-stratified FPR table (Claude Item A)
print("=== 1. CLASS-STRATIFIED FPR (4-REG LORO, ALL 1,000 CONTROLS) ===")
c_nss = c["nss_tables"].apply(len) > 0
c_orb = c["astrometric_params"].isin([2015, 2079])
c_clean = (~c_nss) & c["ruwe"].notna() & (c["ruwe"] < 1.4) & (c["ipd_mp"] == 0)
c_nonclean = ~c_clean
c_nonclean_no_orb = c_nonclean & (~c_orb)
c_hi_nonnss = (~c_nss) & (~c_clean)
for lbl, m in [
    ("All unfiltered controls", pd.Series([True]*len(c))),
    ("Clean single (non-NSS, RUWE<1.4, mp=0)", c_clean),
    ("All non-clean (NSS or high-RUWE/NaN/mp>0)", c_nonclean),
    ("Non-clean excl. 89 orb/accel NSS", c_nonclean_no_orb),
    ("Any DR4 NSS", c_nss),
    ("Orbital/accel NSS (params 2015/2079)", c_orb),
    ("Non-NSS high-RUWE/NaN/mp>0", c_hi_nonnss),
    ("params == 31", c["astrometric_params"] == 31),
    ("params == 95", c["astrometric_params"] == 95),
]:
    k = int((m & c["loro_fp"]).sum()); n = int(m.sum())
    print(f"  {lbl:44s}: {k:2d}/{n:4d} ({100*k/n:6.2f}%, CI {cp(k,n)})")

# 2. PPV_orient 95% uncertainty via parametric Monte Carlo (Jeffreys / Beta posterior on multinomial pair outcome + binomial FPR)
print("\n=== 2. PPV_orient 95% INTERVALS (POSTERIOR MONTE CARLO, 200k DRAWS) ===")
rng = np.random.default_rng(20261202)
def ppv_ci(prev, n_p, k_rec, k_miss, n_c, k_fp, n_mc=200000):
    # Dirichlet(k_rec+0.5, k_miss+0.5, (n_p-k_rec-k_miss)+0.5) for pair probabilities
    dir_p = rng.dirichlet([k_rec + 0.5, k_miss + 0.5, (n_p - k_rec - k_miss) + 0.5], size=n_mc)
    p_rec = dir_p[:, 0]
    p_trig = dir_p[:, 0] + dir_p[:, 1]
    fpr = rng.beta(k_fp + 0.5, n_c - k_fp + 0.5, size=n_mc)
    ppv = 100.0 * (prev * p_rec) / (prev * p_trig + (1.0 - prev) * fpr)
    pt = 100.0 * (prev * (k_rec / n_p)) / (prev * ((k_rec + k_miss) / n_p) + (1.0 - prev) * (k_fp / n_c))
    return pt, float(np.percentile(ppv, 2.5)), float(np.percentile(ppv, 97.5))

pt4, lo4, hi4 = ppv_ci(prev4, 120, 71, 5, 1000, 10)
pt5, lo5, hi5 = ppv_ci(prev5, 30, 15, 2, 250, 3)
print(f"  4-reg LORO eq-wt PPV_orient: {pt4:.1f}% (95% CI [{lo4:.1f}%, {hi4:.1f}%])")
print(f"  Holdout 3010 PPV_orient:     {pt5:.1f}% (95% CI [{lo5:.1f}%, {hi5:.1f}%])")
# Also stratified pop-weighted PPV_orient CI
w_r = np.array([rd[r]["eligible_pairs_0p55_1p15_dG0p5_4"] for r in REGIONS], dtype=float)
w_r /= w_r.sum()
reg_k = [(18, 0), (13, 2), (16, 3), (24, 0)]  # (rec, miss) per region out of 30
p_rec_w = np.zeros(200000); p_trig_w = np.zeros(200000)
for wi, (kr, km) in zip(w_r, reg_k):
    dr = rng.dirichlet([kr + 0.5, km + 0.5, (30 - kr - km) + 0.5], size=200000)
    p_rec_w += wi * dr[:, 0]
    p_trig_w += wi * (dr[:, 0] + dr[:, 1])
fpr4 = rng.beta(10.5, 990.5, size=200000)
ppv_w = 100.0 * (prev4 * p_rec_w) / (prev4 * p_trig_w + (1.0 - prev4) * fpr4)
print(f"  4-reg LORO pop-wt PPV_orient: 35.0% (95% CI [{np.percentile(ppv_w,2.5):.1f}%, {np.percentile(ppv_w,97.5):.1f}%])")

# 3. Diagnostics on N=71 S_norm recoveries (ChatGPT Sec 9: sample sizes, bootstrap CIs, Pearson & Spearman)
print("\n=== 3. DIAGNOSTICS ON N=71 S_norm-RECOVERED PAIRS ===")
ok = p[p["loro_ok5"]].copy()
abs_dpa = ok["dpa_refined_deg"].abs().values
dg = ok["dG"].values
for lbl, m in [("dG < 2.5", dg < 2.5), ("dG >= 2.5", dg >= 2.5)]:
    v = abs_dpa[m]
    boots = [np.median(rng.choice(v, size=len(v), replace=True)) for _ in range(20000)]
    print(f"  {lbl:10s}: N={len(v):2d}, med={np.median(v):.3f} deg (bootstrap 95% CI [{np.percentile(boots,2.5):.3f}, {np.percentile(boots,97.5):.3f}])")
r_sp, p_sp = spearmanr(ok["sigma_pa_truth_deg"].values, abs_dpa)
print(f"  Spearman(|dPA|, sigma_PA(truth), N={len(ok)}): r_s = {r_sp:+.4f}, p = {p_sp:.4f}")
for lbl, x, y in [
    ("alpha_3P vs q_true", ok["q_true"].values, ok["alpha_3p"].values),
    ("alpha_3P vs q_true*f_AC", (ok["q_true"]*ok["f_ac"]).values, ok["alpha_3p"].values),
    ("rho_3P(45) vs rho_true", ok["sep_as"].values*1000.0, ok["rho_3p_mas"].values),
    ("rho_3P(55) vs rho_true", ok["sep_as"].values*1000.0, ok["rho_s55_mas"].values),
    ("rho_3P(60) vs rho_true", ok["sep_as"].values*1000.0, ok["rho_s60_mas"].values),
]:
    rp, pp = pearsonr(x, y)
    rs, ps = spearmanr(x, y)
    print(f"  {lbl:25s} (N={len(ok)}): Pearson r = {rp:.4f} (p={pp:.2e}) | Spearman r_s = {rs:.4f} (p={ps:.2e})")

# 4. S vs S_norm across NSS subclasses (ChatGPT Sec 2B)
print("\n=== 4. S, red_chi2_agis, S_norm ACROSS PAIR & CONTROL SUBCLASSES ===")
def summarize_sub(df_, name, mask, is_pair=False):
    sub = df_[mask]
    trig = sub["loro_tr"].sum() if is_pair else sub["loro_fp"].sum()
    rec = sub["loro_ok5"].sum() if is_pair else 0
    extra = f" | rec5={rec}/{len(sub)}" if is_pair else ""
    print(f"  {name:34s} (N={len(sub):4d}): med_chi2={sub['red_chi2_agis'].median():6.2f}, med_S={sub['S'].median():8.1f}, med_Snorm={sub['S_norm'].median():7.2f} | trig={trig}/{len(sub)}{extra}")

summarize_sub(p, "Pairs: Non-NSS", p["nss_tables"].apply(len)==0, True)
summarize_sub(p, "Pairs: NssMultiplicity only", p["nss_tables"].apply(lambda x: x==["NssMultiplicity"]), True)
summarize_sub(p, "Pairs: +NssResolvedPair", p["nss_tables"].apply(lambda x: "NssResolvedPair" in x), True)
summarize_sub(p, "Pairs: params=31", p["astrometric_params"]==31, True)
summarize_sub(p, "Pairs: params=95", p["astrometric_params"]==95, True)
summarize_sub(c, "Ctrls: Clean (RUWE<1.4,mp=0)", c_clean, False)
summarize_sub(c, "Ctrls: Orb/Accel NSS (2015/2079)", c_orb, False)
summarize_sub(c, "Ctrls: Non-NSS hi-RUWE/NaN/mp>0", c_hi_nonnss, False)
summarize_sub(c, "Ctrls: params=31", c["astrometric_params"]==31, False)

# 5. Exact projector cross-term check (ChatGPT Blocker #3)
print("\n=== 5. PROJECTOR CROSS-TERM 2<Pu,(I-P)u>_W / ||u||_W^2 CHECK ===")
# Build representative 5-param Gaia design matrix on 600 CCDs (75 transits x 8 CCDs)
rng2 = np.random.default_rng(42)
n_ccd = 600
psi_c = rng2.uniform(0, 2*np.pi, n_ccd)
t_c = rng2.uniform(-2.75, 2.75, n_ccd)
plx_c = rng2.uniform(-1, 1, n_ccd)
X = np.column_stack([np.sin(psi_c), np.cos(psi_c), t_c*np.sin(psi_c), t_c*np.cos(psi_c), plx_c])
w = rng2.uniform(0.5, 2.0, n_ccd)
d_al = 750.0 * np.cos(psi_c - 1.2)
u = d_al * np.exp(-(d_al**2) / (4 * 45.0**2))

for lbl, mask_u in [("Regime B (100% used, S_u=I)", np.ones(n_ccd, dtype=bool)),
                    ("Regime A (90% masked |d_AL|<=175)", (np.abs(d_al) > 175.0) | (rng2.random(n_ccd) < 0.10))]:
    Xu = X[mask_u]; wu = w[mask_u]
    # Full operator P_used u = X (Xu^T Wu Xu)^-1 Xu^T Wu S_u u
    Pu = X @ np.linalg.solve(Xu.T @ (wu[:, None] * Xu), Xu.T @ (wu * u[mask_u]))
    res = u - Pu
    n_u2 = float(np.sum(w * u * u))
    n_pu2 = float(np.sum(w * Pu * Pu))
    n_res2 = float(np.sum(w * res * res))
    cross = 2.0 * float(np.sum(w * Pu * res))
    print(f"  {lbl:36s}: ||u||^2/||(I-P)u||^2={n_u2/n_res2:.4f} | ||Pu||^2/||u||^2={n_pu2/n_u2:.4f} | 2<Pu,(I-P)u>/||u||^2={cross/n_u2:+.2e}")

# 6. Check 4-variant ablation summary (from audit_v6_diagnostics.py)
print("\n=== 6. FOUR-VARIANT ABLATION (ALL 1,000 UNSELECTED CONTROLS, 4-FOLD LORO) ===")
for sc_name, sc_p, sc_c in [
    ("Raw S", p["S"], c["S"]),
    ("S / N_tr", p["S"]/p["n_tr"], c["S"]/c["n_tr"]),
    ("S / max(chi2_nu,1)", p["S"]/np.maximum(p["red_chi2_agis"],1), c["S"]/np.maximum(c["red_chi2_agis"],1)),
    ("S_norm = S/(N_tr*max(chi2_nu,1))", p["S_norm"], c["S_norm"]),
]:
    fp_n, pr_n, p9_n = 0, 0, 0
    for hold in REGIONS:
        t_ = float(np.quantile(sc_c[c["region"] != hold].values, 0.99))
        fp_n += int((sc_c[c["region"] == hold] > t_).sum())
        mp = p["region"] == hold
        pr_n += int(((sc_p[mp] > t_) & p.loc[mp, "ok5"]).sum())
        mp9 = mp & (p["n_in_15"] >= 9)
        p9_n += int(((sc_p[mp9] > t_) & p.loc[mp9, "ok5"]).sum())
    print(f"  {sc_name:34s}: LORO FPR={fp_n:2d}/1000 ({fp_n/10:.2f}%) | Rec all={pr_n:2d}/120 ({100*pr_n/120:4.1f}%) | N_in>=9={p9_n:2d}/81 ({100*p9_n/81:4.1f}%)")
