# Vibescoping Gaia DR4: Recovery of Cataloged Sub-Arcsecond Companion Orientations

**Author:** Seth Wallace ([ORCID: 0009-0006-3433-5265](https://orcid.org/0009-0006-3433-5265))  
**Venue:** Research Notes of the AAS (RNAAS) — AASTeX v7.0.1 (`paper/rnaas_paper1_submission.zip`)  
**Gaia DR4 Data Retrieved:** 2026 December 2 from ESA's public VOParquet CDN (`https://cdn.gea.esac.esa.int/Gaia/gdr4/`, DOI `10.17876/gaia/dr.4/117`, license **CC BY-NC 3.0 IGO**)

---

## What Is "Vibescoping"?
An explicitly transparent **AI-assisted citizen-science** benchmark conducted on Gaia DR4 release day (2026 December 2):
- **Human role (Seth Wallace):** Research direction, data-source pivots (streaming directly from ESA's public VOParquet CDN), verification of outputs, full responsibility for scientific accuracy, and directing structured multi-model consistency checks across 8 revision rounds.
- **AI role:** Google Antigravity (Gemini) authored and executed the Python code, matplotlib figures, and LaTeX (and performed a final self-check pass); three external frontier models (**ChatGPT**, **Claude**, and **Grok**) provided text-only adversarial critiques without running code or accessing raw DR4 files. Automated LLM critiques are a debugging aid, not a substitute for human peer review.
- **Reproducibility as the standard:** Every number in the manuscript reproduces directly from ESA's public Gaia DR4 archive using the scripts, random seeds, JSON audit outputs, and ROC table in this repository.

---

## Data Provenance & License
- **Archive:** `https://cdn.gea.esac.esa.int/Gaia/gdr4/` (retrieved 2026 December 2)
- **DOI & License (verified via DataCite):** `10.17876/gaia/dr.4/117` — *Epoch Astrometry*, Attribution-NonCommercial 3.0 IGO (**CC BY-NC 3.0 IGO**).
- **Tables queried:**
  - `Gaia/gdr4/GaiaSource/`
  - `Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/` (bulk VOParquet bright `G < 16` epoch astrometry; faint `G >= 16` epoch astrometry is served separately via ESA DataLink)
  - `Gaia/gdr4/Non-single_stars/` (`NssMultiplicity`, `NssResolvedPair`, `NssTwoBodyOrbit`, `NssAccelerationAstro`)

---

## Complete Deterministic Algorithm & Statistical Specification

### 1. Matched-Filter Pipeline & Edge Cases
1. **CCD Filtering & Eligibility:** Keep finite `AF1–AF9` CCDs (`centroid_pos_al`, `centroid_pos_error_al > 0`, `scan_pos_angle`, `parallax_factor_al`, `obs_time_tcb`), excluding Sky Mapper (`SM`). Require `>= 40` finite `used_by_agis_al == True` CCDs, invertible (full-rank) 5-parameter WLS matrix `X_u^T W_u X_u`, and `>= 25` non-empty transits (`0/120` dev pairs, `0/1,000` dev controls, `0/30` holdout pairs, and `0/250` holdout controls excluded).
2. **Used-CCD 5-Parameter WLS & Non-Symmetric Projector:** Design matrix `X = [sin psi, cos psi, dt sin psi, dt cos psi, f_AL]` (`dt = (t_TCB - 2739.375) / 365.25` yr, J2017.5), inverse-variance weights `w_j = 1 / e_j^2`. With selection operator `S_u` mapping full CCD space onto accepted CCDs (`X_u = S_u X`), `P_used = X (X_u^T W_u X_u)^-1 X_u^T W_u S_u` (singular matrices return `None`). Subtract `X b_hat` from all finite CCDs and record `chi^2_{nu,AGIS} = N_u^-1 sum_{j in u} (r_j / e_j)^2` (mean squared normalized residual over the `N_u >= 40` accepted CCDs).
3. **Transit Averaging & MAD Clipping (`T`):** Group CCDs by `transit_id`; compute transit median `m` and `MAD = 1.4826 * median(|r_c - m|)`. Keep CCDs with `|r_c - m| <= 4 * max(MAD, median(e_c))` (handles zero-MAD ties via `median(e_c) > 0`; if all fail, retain all CCDs in the transit). Compute inverse-variance-weighted transit mean `y_i`, weight `w_i = sum w_c`, mean `psi_i`, weighted `X_{m,i}`, and accepted-CCD sum `G_{u,i}`.
4. **4,680-Template Grid, Projection & Directed 360° Lobe Sign:** Evaluate `PA in {0, 1, ..., 359} deg`, `rho in {300, 400, ..., 1500} mas` (`sigma = 45 mas`), `d_AL(psi) = rho cos(psi - PA)`, raw template `u(psi) = d_AL exp[-d_AL^2 / (4 sigma^2)]` (antisymmetric sign across `PA +/- 90 deg` breaks the 180° degeneracy). Project every template via `u_proj = T(I - P_used)u`. Fit nonnegative `alpha_hat = max(num / den, 0)` (`0` if `den <= 1e-12`) with `Delta_chi2 = 2 alpha_hat num - alpha_hat^2 den`, select `argmax Delta_chi2`, and refine `PA` on a `0.1 deg` local grid.
5. **LOTO, `dual_ok`, and `S_norm`:** At the best-fit template with fixed `alpha_hat`, per-transit contribution is `Delta_chi2_i = w_i [y_i^2 - (y_i - alpha_hat u_{proj,i})^2]`. `Delta_chi2_LOTO = Delta_chi2 - max_i Delta_chi2_i` (not re-optimizing `alpha` per dropped transit). `dual_ok = True` iff both `sum_{|angdiff(psi_i, PA+90)| <= 30} Delta_chi2_i > 3.0` and `sum_{|angdiff(psi_i, PA-90)| <= 30} Delta_chi2_i > 3.0`. Raw `S = max(Delta_chi2_LOTO, 0)` if `dual_ok` else `0.0`. Normalized `S_norm = S / [N_tr * max(chi^2_{nu,AGIS}, 1.0)]`.
6. **Thresholds, Seeds & Frozen Holdout `3010`:** 99th-percentile thresholds use `numpy.quantile(..., 0.99)` (linear interpolation). Frozen holdout threshold `tau = 4.2860` is the linear 99th percentile across all `1,000` development controls after selecting `S_norm` among 4 ablation variants (`S`, `S/N_tr`, `S/max(chi^2_nu, 1)`, `S_norm`). Holdout `3010` was chosen purely by untouched HEALPix prefix before downloading any data (`4010` attempted first, fell back to `3010` when `4010` was absent on CDN) with the entire pipeline (`grid, projector, clipping, S_norm, tau = 4.286, dual_ok, 5 deg cut, pre-set N_in bins <=4, 5-8, >=9`) held identical.
   - **Random seeds:** dev pairs `20261204`, dev controls `20261205`, scrambles `20261206`, injections `20261207`, holdout `3010` `20261209`.

### 2. Mutually Exclusive 4-Way Control Partition (`N = 1,000` Dev Controls)
Parent isolated stars (`>5"` clear) by region: `0010 = 13,962`, `6001 = 22,856`, `2010 = 15,061`, `B011 = 15,693` (total `67,572`). Equal-allocation pooled FPR = `10/1,000 = 1.00%`; population-weighted FPR = `0.88% +/- 0.27%` (1-sigma stratified SE).

| Disjoint Control Class | N | `S_norm` LORO FPs | Raw `S` All-Ctrl FPs | `params = 31` Count |
|---|---:|---:|---:|---:|
| 1. Clean single (non-NSS, `RUWE < 1.4`, `ipd_mp = 0`) | 837 | 0 (0.00%) | 0 (0.00%) | 0 |
| 2. Orbital/accel NSS (`astrometric_params in {2015, 2079}`) | 89 | 0 (0.00%)* | 0 (0.00%)* | 0 |
| 3. Other NSS (non-2015/2079) | 5 | 1 (20.00%) | 0 (0.00%) | 1 |
| 4. Non-NSS high-RUWE / NaN / `ipd_mp > 0` | 69 | 9 (13.04%) | 12 (17.39%) | 1 |
| **Total** | **1,000** | **10 (1.00%)** | **12 (1.20%)** | **2** |

**Note: Under clean-control-calibrated raw `S` (`tau ~ 100`), `16/89` (`18.0%`) orbital/accel NSS controls trigger.*  
**Identities of the 5 "Other NSS" controls:**
- `37153017596914176` (`0010`, `params=31`, `RUWE=NaN`, `NssMultiplicity+NssResolvedPair`, `S_norm=16.80`, **FP**)
- `41543951641238016` (`0010`, `params=95`, `RUWE=1.15`, `NssTwoBodyOrbit`, `S_norm=0.16`)
- `43770634487018880` (`0010`, `params=95`, `RUWE=1.52`, `NssAccelerationAstro`, `S_norm=1.51`)
- `3469591782776399744` (`6001`, `params=95`, `RUWE=1.14`, `NssAccelerationAstro`, `S_norm=0.90`)
- `6392252676211121664` (`B011`, `params=95`, `RUWE=1.08`, `NssTwoBodyOrbit`, `S_norm=0.29`)

### 3. PPV Monte Carlo Interval Specification, Projector IQRs & ROC Table
- **Field Denominator Accounting (`N = 76,878` WC1 stars across 4 dev regions):** `748` eligible pairs (`pi = 748/76,878 = 0.9730%`), `67,572` isolated stars (`>5"` clear, defining the field-star FPR denominator), and `8,558` remaining WC1 stars with neighbors outside the `0.55"–1.15"`, `0.5 <= dG <= 4.0` single-neighbor box (untested crowded hard negatives, making field `PPV_orient` an upper bound).
- **PPV 95% CIs (`audit_v7_extras.py`):** 200,000 independent posterior draws (`seed = 20261202`), holding parent prevalence `pi` fixed (`748/76,878 = 0.009730` dev; `343/35,157 = 0.009756` holdout `3010`). Pair outcome probabilities `(P_rec, P_miss, P_nondet)` are drawn from `Dirichlet(k_rec + 0.5, k_miss + 0.5, k_nondet + 0.5)` and control `FPR` independently from `Beta(k_fp + 0.5, N_ctrl - k_fp + 0.5)` (Jeffreys priors); each draw evaluates `PPV = pi P_rec / [pi (P_rec + P_miss) + (1 - pi) FPR]`.
  - 4-region LORO equal-weight plug-in: `35.83%` (`35.8%`, 95% CI `[23.7%, 51.2%]`).
  - 4-region LORO fully population-weighted plug-in: uses stratified `P_w(rec) = 57.06%` (`57.1%`), stratified `P_w(trig) = 61.41%` (`61.4%`) weighted by `748` parent pairs (`173, 266, 148, 161`), and stratified `FPR_w = 0.876%` (`0.88%`) weighted by `67,572` parent isolated stars (`13,962; 22,856; 15,061; 15,693`) -> **`37.90%` (`37.9%`)**. (Mixing equal-weight `71/120, 76/120` with `0.876%` would give `38.8%`; using pop-weighted pair rates with equal-allocation `1.00%` FPR gives `35.0%`, CI `[22.6%, 49.5%]`.)
  - Non-clean class restriction (`pi_nc = 5.69%`, `FPR_nc = 6.13%`): `35.83%` (`35.8%`, exact algebraic identity).
  - Frozen holdout `3010`: `28.0%` (95% CI `[11.9%, 55.2%]`).
- **Empirical `Delta_chi2_proj / Delta_chi2_unproj` distributions:**
  - `S_norm` LORO-triggered `<= 5 deg` recoveries (matching the paper's `71/120`, `141/200`, `138/200` recovery counts):
    - Real pairs (`N = 71`): median `1.002`, IQR `[1.000, 1.018]`
    - Injections Regime A (`N = 141`): median `1.005`, IQR `[1.002, 1.014]`
    - Injections Regime B (`N = 138`): median `1.149` (`1.15`), IQR `[1.067, 1.428]`
  - Unthresholded `argmax <= 5 deg` injections (no `S_norm` threshold cut):
    - Injections Regime A (`N = 156`): median `1.005`, IQR `[1.002, 1.014]`
    - Injections Regime B (`N = 156/157` finite; 1 case has `dchi2_unproj = 0`): median `1.141` (`1.14`), IQR `[1.064, 1.394]`
- **Full ROC Operating-Point Table:** Archived in [`roc_operating_points.csv`](roc_operating_points.csv) (35 operating points for `S_norm` and `S_raw`, plus LORO OOS and frozen `3010` holdout rows with exact counts and denominators).

---

## How to Reproduce From Scratch
```bash
pip install -r requirements.txt
python reproduce_paper1_v4.py          # 4 dev regions -> paper1_v4_audit_results.json (~10 min)
python validate_5th_region_holdout.py  # frozen 5th holdout 3010 -> paper1_v6_holdout5_results.json (~2.5 min)
python audit_v6_final.py               # 4-fold LORO, ROC, stratified SE, PPV_orient
python audit_v7_extras.py              # class-stratified FPRs, PPV 95% CIs, NSS splits, cross-term, 4-variant ablation
python audit_v8_final.py               # mutually exclusive partition, pop-weighted FPR, projector IQRs, roc_operating_points.csv
python build_paper1_v6_figure.py       # 4-panel publication Figure 1
python verify_paper1_zip.py            # word-count verification + AASTeX v7.0.1 Overleaf ZIP
```

---

## Full SHA-256 Checksums
Verify all archived scripts, JSON outputs, and manuscript assets with `sha256sum -c SHA256SUMS.txt`:
```text
132ac21e1026247ab2b3b8cec1fc183a533276a322790ea1a6f116a5ed700329  reproduce_paper1_v4.py
4aec73d39ad9a966b4bd0ccf29d0c8162bea0e1823354974905b98249719534e  validate_5th_region_holdout.py
df6887c5d4257951ecbed36efb9e11b05c908e48424a39e095e06b70c46a187a  audit_v6_final.py
7bb69e530661edf74cde206dbe855e69feec4ba90c62ae86dbd92fb3ac37a237  audit_v7_extras.py
af1f6b6ccb41a3e3f9b3c1a9e1e53fc129413a43e6a07c070b96cc7403e282b9  audit_v8_final.py
a907eafbdf33a678f80597103cc9aa3cc6dcf898a65bfbe0e690e04c8a32a07c  build_paper1_v6_figure.py
9114e6718132c3a7a57ba73b41c396444aa8bd7b5065cf40101b0840be803794  verify_paper1_zip.py
1c09c3ca18c3a25fc5812763588fe9781546ea27743711bf71ccd10c5a30e519  paper1_v4_audit_results.json
8fecb9ac0bd8d287a1313df51cff85684f3802f2df2a6d9bcd52c933494ab02e  paper1_v6_holdout5_results.json
8c00ae5cff4cc56b3f30781679ad9932f51f77462cda59741707c045c6b6c793  roc_operating_points.csv
20261c1b646284bc89f29d239aa9cbf34523bbdd657db1ba90df532dc026abc0  AUDIT_LOG.md
a784c8608cb2860ca58acf2b979a18af04952ea8a4fb485403ffda2bf4a16d54  paper/main.tex
7e921a0cd9f7feaf20c88f5ee4f99eed24503cefb556bed7a1b78866f91cec0c  paper/fig1_paper1_rnaas.pdf
1caa6e59b8c04dc9d6c5095ac0d87a55a573b0602992bbd1bcfbb5c526798169  paper/fig1_paper1_rnaas.png
29484506768ada910fbecd6873d08be5cfe21a983c0cb3e8a89da72433b29f62  paper/rnaas_paper1_submission.zip
30ec4bf79f7c36467d70b381c5b09665a35a8e545da43544f6962085ac9feeaf  paper/aastex701.cls
66b7982dca35f151c5836ba97dde7635d66e0c41126cffae5e808a226c8e1dbb  paper/Orcid-ID.png
```
