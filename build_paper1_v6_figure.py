import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

REPO = Path(__file__).resolve().parent
SUB = REPO / "paper"
SUB.mkdir(parents=True, exist_ok=True)

aud = json.loads((REPO / "paper1_v4_audit_results.json").read_text(encoding="utf-8"))
h5 = json.loads((REPO / "paper1_v6_holdout5_results.json").read_text(encoding="utf-8"))

df_p = pd.DataFrame(aud["pairs"])
df_c = pd.DataFrame(aud["controls"])
df_ia = pd.DataFrame(aud["injections"]["regime_A_low_ret"])
df_p5 = pd.DataFrame(h5["pairs"])
df_c5 = pd.DataFrame(h5["controls"])
tau_h5 = h5["summary"]["frozen_tau_4reg"]
REGIONS = ["0010", "6001", "2010", "B011"]

for df_ in (df_p, df_c):
    df_["S"] = np.where(df_["dual_ok"], np.maximum(df_["dchi2_loto"], 0.0), 0.0)
    df_["S_norm"] = df_["S"] / (df_["n_tr"] * np.maximum(df_["red_chi2_agis"], 1.0))

# Join clean host n_tr and red_chi2_agis for Regime A injections (90% blend-zone masked -> host chi2_nu ~ 1)
c_host = df_c[["source_id", "n_tr", "red_chi2_agis"]].rename(columns={"source_id": "sid"})
m_ia = df_ia.merge(c_host, on="sid", how="left")
df_ia["S"] = np.where(df_ia["dual_ok"], np.maximum(df_ia["dchi2_loto"], 0.0), 0.0)
df_ia["S_norm"] = df_ia["S"] / (m_ia["n_tr"].values * np.maximum(m_ia["red_chi2_agis"].values, 1.0))

# 4-fold LORO on ALL 1,000 UNSELECTED CONTROLS using S_norm (ZERO flag exclusions!)
loro_p_tr = np.zeros(len(df_p), dtype=bool)
loro_c_fp = np.zeros(len(df_c), dtype=bool)
loro_ia_tr = np.zeros(len(df_ia), dtype=bool)
for hold in REGIONS:
    tau = float(np.quantile(df_c.loc[df_c["region"] != hold, "S_norm"].values, 0.99))
    loro_p_tr[df_p["region"] == hold] = df_p.loc[df_p["region"] == hold, "S_norm"].values > tau
    loro_c_fp[df_c["region"] == hold] = df_c.loc[df_c["region"] == hold, "S_norm"].values > tau
    loro_ia_tr[df_ia["region"] == hold] = df_ia.loc[df_ia["region"] == hold, "S_norm"].values > tau

# Prospective 5th-region holdout (3010) at frozen tau_4reg = 4.286
h5_p_tr = df_p5["S_norm"].values > tau_h5
h5_p_rec = h5_p_tr & (df_p5["dpa_deg"].abs().values <= 5.0)
h5_c_fp = df_c5["S_norm"].values > tau_h5


def cp_err(k, n):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return 100 * p, 100 * (p - lo), 100 * (hi - p)


plt.rcParams.update({
    "font.family": "serif", "font.size": 9.1, "axes.labelsize": 9.4,
    "axes.titlesize": 9.8, "xtick.labelsize": 8.2, "ytick.labelsize": 8.3,
    "legend.fontsize": 6.3, "axes.linewidth": 0.9,
})

fig = plt.figure(figsize=(11.2, 7.8), dpi=300)
gs = fig.add_gridspec(2, 2, wspace=0.25, hspace=0.34, left=0.068, right=0.975, top=0.94, bottom=0.085)

# ==============================================================================
# Panel (a): Blind 360 deg PA Recovery — 4-Region LORO + Prospective 3010 Holdout
# ==============================================================================
ax0 = fig.add_subplot(gs[0, 0])
diag = np.linspace(0, 360, 200)
ax0.fill_between(diag, diag - 5, diag + 5, color="#deebf7", alpha=0.82, zorder=0)
ax0.plot(diag, diag, color="#3182bd", lw=1.1, ls="--", zorder=1)

m_rec = loro_p_tr & (df_p["dpa_refined_deg"].abs() <= 5.0)
m_miss = loro_p_tr & (df_p["dpa_refined_deg"].abs() > 5.0)
m_rej = ~loro_p_tr
h5_miss = h5_p_tr & (~h5_p_rec)
h5_rej = ~h5_p_tr

ax0.scatter(df_p.loc[m_rec, "pa_true"], df_p.loc[m_rec, "pa_refined"], s=24, marker="o", color="#1b5e91", edgecolors="white", linewidths=0.35, alpha=0.9, zorder=4, label=f"4-reg LORO $\\leq 5^\\circ$ (N={m_rec.sum()}/120)")
ax0.scatter(df_p5.loc[h5_p_rec, "pa_true"], df_p5.loc[h5_p_rec, "pa_refined"], s=34, marker="s", color="#2ca25f", edgecolors="k", linewidths=0.45, alpha=0.95, zorder=5, label=f"Holdout 3010 $\\leq 5^\\circ$ (N={h5_p_rec.sum()}/30)")
ax0.scatter(df_p.loc[m_miss, "pa_true"], df_p.loc[m_miss, "pa_refined"], s=42, marker="^", color="#984ea3", edgecolors="k", linewidths=0.45, zorder=6, label=f"Trig. $>5^\\circ$ (N={m_miss.sum()} dev, {h5_miss.sum()} hold)")
ax0.scatter(df_p5.loc[h5_miss, "pa_true"], df_p5.loc[h5_miss, "pa_refined"], s=42, marker="^", color="#fe9929", edgecolors="k", linewidths=0.45, zorder=6)
ax0.scatter(df_p.loc[m_rej, "pa_true"], df_p.loc[m_rej, "pa_refined"], s=20, marker="x", color="0.58", linewidths=0.8, alpha=0.75, zorder=2, label=f"Non-det. (N={m_rej.sum()} dev, {h5_rej.sum()} hold)")
ax0.scatter(df_p5.loc[h5_rej, "pa_true"], df_p5.loc[h5_rej, "pa_refined"], s=20, marker="x", color="0.58", linewidths=0.8, alpha=0.75, zorder=2)

box_a = (
    "Unfiltered all-control $S_{\\rm norm}$ (no flag cuts):\n"
    "4-reg LORO: 10/1000 (1.00%) field FPR\n"
    "  71/120 (59.2%), $N_{\\rm in}\\geq 9$: 67/81 (82.7%)\n"
    "Holdout 3010 ($\\tau=4.29$): 3/250 (1.20%) FPR\n"
    "  15/30 (50.0%), $N_{\\rm in}\\geq 9$: 15/18 (83.3%)"
)
ax0.text(0.975, 0.025, box_a, transform=ax0.transAxes, fontsize=6.0, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.72", alpha=0.95), zorder=7)
ax0.set_xlim(0, 360); ax0.set_ylim(0, 360)
ax0.set_xticks([0, 90, 180, 270, 360]); ax0.set_yticks([0, 90, 180, 270, 360])
ax0.set_xlabel(r"Catalog Reference $\mathrm{PA}_{12}$ (deg E of N)")
ax0.set_ylabel(r"Gaia-Only $T(I-P_{\rm used})$ PA (deg)")
ax0.set_title("(a) 360$^\\circ$ PA Recovery (Unfiltered Field $S_{\\rm norm}$ Cut)", fontweight="bold", pad=6)
ax0.legend(loc="upper left", bbox_to_anchor=(0.045, 0.99), frameon=True, framealpha=0.94, fontsize=6.15, handletextpad=0.25, borderpad=0.22)

# ==============================================================================
# Panel (b): Truth-Defined Crossing Coverage (N_in): 4-Reg, Holdout 3010, & Inj. A
# ==============================================================================
ax1 = fig.add_subplot(gs[0, 1])
bins = [
    ("$N_{\\rm in}\\leq 4$", lambda df: df["n_in_15"] <= 4),
    ("$N_{\\rm in}=5$\u2013$8$", lambda df: (df["n_in_15"] >= 5) & (df["n_in_15"] <= 8)),
    ("$N_{\\rm in}\\geq 9$", lambda df: df["n_in_15"] >= 9),
]
series = [
    ("4-reg DR4 pairs (LORO, N=120)", df_p, m_rec, "#1b5e91"),
    ("Holdout 3010 ($\\tau=4.29$, N=30)", df_p5, h5_p_rec, "#2ca25f"),
    ("Inj. A stress test (N=200)", df_ia, loro_ia_tr & (df_ia["dpa_deg"].abs() <= 5.0), "#fe9929"),
]
xb = np.arange(len(bins))
w = 0.27
for si, (slbl, dfs, ok_mask, col) in enumerate(series):
    vals, el, eh, txts = [], [], [], []
    for _, bfn in bins:
        bm = bfn(dfs)
        n = int(bm.sum()); k = int((bm & ok_mask).sum())
        v, lo, hi = cp_err(k, n)
        vals.append(v); el.append(lo); eh.append(hi)
        txts.append(f"{v:.0f}%\n{k}/{n}")
    xpos = xb + (si - 1) * w
    ax1.bar(xpos, vals, width=w, color=col, edgecolor="k", lw=0.6, alpha=0.9, label=slbl)
    ax1.errorbar(xpos, vals, yerr=[el, eh], fmt="none", ecolor="k", elinewidth=0.95, capsize=2.8, zorder=5)
    for bi, (x0, v, hi, tx) in enumerate(zip(xpos, vals, eh, txts)):
        extra_y = 2.2
        if bi == 2 and si == 1:
            extra_y = 2.0
        elif bi == 1 and si == 1:
            extra_y = 2.5
        ax1.text(x0, v + hi + extra_y, tx, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="0.15")

ax1.set_xticks(xb); ax1.set_xticklabels([b[0] for b in bins], fontsize=8.5)
ax1.set_xlabel(r"Catalog-Reference Crossings Within $\pm 15^\circ$ of $\mathrm{PA}_{12}\pm 90^\circ$")
ax1.set_ylabel(r"Catalog-Ref. Recovery $\leq 5^\circ$ (%, 95% CI)")
ax1.set_ylim(0, 128)
ax1.set_title("(b) Conditional Completeness vs. Crossing Coverage", fontweight="bold", pad=6)
ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.3)

# ==============================================================================
# Panel (c): A Posteriori Amplitude Check + |dPA| Diagnostic + LSF Sensitivity
# ==============================================================================
ax2 = fig.add_subplot(gs[1, 0])
ok = df_p[m_rec].copy()
x_qf = (ok["q_true"] * ok["f_ac"]).values
y_al = ok["alpha_3p"].values
sc = ax2.scatter(x_qf, y_al, c=ok["sep_as"].values, cmap="viridis_r", vmin=0.55, vmax=1.15,
                 s=30, edgecolors="k", linewidths=0.35, alpha=0.9, zorder=4)
xg = np.linspace(0, 0.56, 100)
ax2.plot(xg, xg, color="0.3", lw=1.1, ls="--", label="1:1 ($\\alpha = q f_{\\rm AC}$)")
ax2.plot(xg, float(np.median(y_al / x_qf)) * xg, color="#c0192b", lw=1.1, ls=":", label=f"Median $\\alpha/(q f_{{\\rm AC}})$ ({np.median(y_al/x_qf):.2f}$\\times$)")
cb = fig.colorbar(sc, ax=ax2, pad=0.02, aspect=24)
cb.set_label(r"Catalog Separation $\rho$ (arcsec)", fontsize=8.0)
cb.ax.tick_params(labelsize=7.5)

r_q = float(np.corrcoef(ok["q_true"], y_al)[0, 1])
r_qf = float(np.corrcoef(x_qf, y_al)[0, 1])
box_c = (
    f"A posteriori checks (N={len(ok)} rec.):\n"
    f"Pearson $r(\\alpha,q)={r_q:.3f} \\rightarrow r(\\alpha,q f_{{\\rm AC}})={r_qf:.3f}$\n"
    "$|\\Delta\\mathrm{PA}|$ median split:\n"
    "  $\\Delta G<2.5$ (N=33): 0.57$^\\circ$; $\\geq 2.5$ (N=38): 0.28$^\\circ$\n"
    "$\\rho_{\\rm 3P}/\\rho_{\\rm ref}$: 0.79/0.95/1.02 ($\\sigma$=45/55/60)"
)
ax2.text(0.975, 0.03, box_c, transform=ax2.transAxes, fontsize=6.05, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.72", alpha=0.95))
ax2.set_xlim(-0.02, 0.56); ax2.set_ylim(-0.02, 0.72)
ax2.set_xlabel(r"Effective Flux Ratio $q_{\rm ref}\cdot f_{\rm AC}(\rho)$ (a priori $\sigma_{\rm AC}=180$ mas)")
ax2.set_ylabel(r"Fitted Sawtooth Amplitude $\alpha_{\rm 3P}$")
ax2.set_title("(c) A Posteriori Amplitude Check & Error Diagnostics", fontweight="bold", pad=6)
ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.3)

# ==============================================================================
# Panel (d): Matched All-1,000-Control ROC Curve (S_norm vs Raw S) + AGIS Inset
# ==============================================================================
ax3 = fig.add_subplot(gs[1, 1])
p9_mask = df_p["n_in_15"] >= 9
p_ok5 = df_p["dpa_refined_deg"].abs() <= 5.0
all_c_mask = pd.Series([True] * len(df_c))


def roc_xy(col, pair_sub_mask, t_grid):
    cs = df_c[col].values
    ps = df_p.loc[pair_sub_mask, col].values
    pok = p_ok5[pair_sub_mask].values
    fprs = np.array([100.0 * np.mean(cs > t) for t in t_grid])
    tprs = np.array([100.0 * np.mean((ps > t) & pok) for t in t_grid])
    return np.clip(fprs, 0.08, 100.0), tprs


t_sn = np.concatenate([[0.0], np.geomspace(0.05, 80.0, 260)])
t_raw = np.concatenate([[0.0], np.geomspace(5.0, 80000.0, 260)])

x_sn9, y_sn9 = roc_xy("S_norm", p9_mask, t_sn)
x_snA, y_snA = roc_xy("S_norm", pd.Series([True] * len(df_p)), t_sn)
x_raw9, y_raw9 = roc_xy("S", p9_mask, t_raw)

ax3.plot(x_sn9, y_sn9, color="#1b5e91", lw=2.0, label="$S_{\\rm norm}$: $N_{\\rm in}\\geq 9$ vs. all 1,000 ctrls")
ax3.plot(x_snA, y_snA, color="#1b5e91", lw=1.4, ls="--", alpha=0.85, label="$S_{\\rm norm}$: all 120 pairs vs. all 1,000")
ax3.plot(x_raw9, y_raw9, color="#de2d26", lw=1.5, ls=":", label="Raw $S$: $N_{\\rm in}\\geq 9$ vs. all 1,000")

# Mark LORO (all 1,000) and Prospective 3010 Holdout (all 250) right on the matched ROC!
fpr_loro = 100.0 * loro_c_fp.mean()  # 1.00%
tpr_loro9 = 100.0 * (m_rec & p9_mask).sum() / p9_mask.sum()  # 82.7%
tpr_loroA = 100.0 * m_rec.mean()  # 59.2%
fpr_h5 = 100.0 * h5_c_fp.mean()  # 1.20%
tpr_h5_9 = 100.0 * (h5_p_rec & (df_p5["n_in_15"].values >= 9)).sum() / (df_p5["n_in_15"].values >= 9).sum()  # 83.3%

ax3.scatter([fpr_loro], [tpr_loro9], s=85, marker="*", color="#ffdd00", edgecolors="k", lw=0.7, zorder=8, label=f"4-reg LORO OOS: {fpr_loro:.2f}% FPR")
ax3.scatter([fpr_h5], [tpr_h5_9], s=55, marker="D", color="#2ca25f", edgecolors="k", lw=0.7, zorder=8, label=f"Holdout 3010: {fpr_h5:.2f}% FPR")
ax3.scatter([fpr_loro], [tpr_loroA], s=55, marker="*", color="#ffdd00", edgecolors="k", lw=0.7, zorder=8)
ax3.axvline(1.0, color="0.6", lw=0.8, ls="--", zorder=1)
ax3.text(1.05, 5.5, "1% FPR", fontsize=6.4, color="0.4", rotation=90, va="bottom")

ax3.set_xscale("log")
ax3.set_xlim(0.08, 35.0); ax3.set_ylim(0, 102)
ax3.set_xticks([0.1, 0.5, 1.0, 5.0, 10.0, 25.0])
ax3.set_xticklabels(["0.1%", "0.5%", "1%", "5%", "10%", "25%"])
ax3.set_xlabel("Unfiltered Field-Star Control FPR (%)")
ax3.set_ylabel(r"Catalog-Ref. Pair Recovery $\leq 5^\circ$ (%)")
ax3.set_title("(d) Field-Star Control ROC ($S_{\\rm norm}$ vs. $S$) & AGIS", fontweight="bold", pad=6)
ax3.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, framealpha=0.94, fontsize=5.85, handlelength=1.7)

# AGIS AF1-AF9 retention inset in lower-right white space
ins = ax3.inset_axes([0.59, 0.11, 0.385, 0.37])
s175 = df_p["agis_in175_pct"].dropna()
s250 = df_p["agis_in250_pct"].dropna()
sout = df_p["agis_out175_pct"].dropna()
ins_vals = [float(s175.mean()), float(s250.mean()), float(sout.median())]
ins_cols = ["#756bb1", "#9e9ac8", "#cbc9e2"]
ins.bar([0, 1, 2], ins_vals, width=0.62, color=ins_cols, edgecolor="k", lw=0.55)
ins.text(0, ins_vals[0] + 3.5, f"{ins_vals[0]:.1f}%\n(0% med)", ha="center", va="bottom", fontsize=4.9, fontweight="bold")
ins.text(1, ins_vals[1] + 3.5, f"{ins_vals[1]:.1f}%\n(32.5% med)", ha="center", va="bottom", fontsize=4.9, fontweight="bold")
ins.text(2, ins_vals[2] - 24, f"{ins_vals[2]:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#2d004b")
ins.set_xticks([0, 1, 2]); ins.set_xticklabels(["$\\leq 175$", "$\\leq 250$", "Out"], fontsize=5.7)
ins.set_ylim(0, 112); ins.set_yticks([0, 50, 100]); ins.tick_params(axis="y", labelsize=5.5)
ins.set_title("AGIS AF1\u2013AF9 Kept (%)", fontsize=6.1, fontweight="bold", pad=2)
ins.patch.set_alpha(0.95)

fig.savefig(SUB / "fig1_paper1_rnaas.pdf", dpi=300)
fig.savefig(SUB / "fig1_paper1_rnaas.png", dpi=200)
plt.close(fig)
print(f"Saved v6 Figure 1 -> {SUB / 'fig1_paper1_rnaas.pdf'} | Panel (c) N={len(ok)} r_q={r_q:.3f} r_qf={r_qf:.3f} med_ratio={np.median(y_al/x_qf):.3f}")
