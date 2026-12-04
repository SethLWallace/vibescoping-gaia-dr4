# Vibescoping Gaia DR4: Recovery of Cataloged Sub-Arcsecond Companion Orientations

**Author:** Seth Wallace ([ORCID: 0009-0006-3433-5265](https://orcid.org/0009-0006-3433-5265))  
**Venue:** Research Notes of the AAS (RNAAS) — AASTeX v7.0.1 (`paper/rnaas_paper1_submission.zip`)  
**Gaia DR4 Data Retrieved:** 2026 December 2 from ESA's public VOParquet CDN (`https://cdn.gea.esac.esa.int/Gaia/gdr4/`, DOI `10.17876/gaia/dr.4/117`, license **CC BY-NC 3.0 IGO**)

---

## What Is "Vibescoping"?
An explicitly transparent **AI-assisted citizen-science** benchmark conducted on Gaia DR4 release day (2026 December 2):
- **Human role (Seth Wallace):** Research direction, data-source pivots (streaming directly from ESA's public VOParquet CDN), verification of outputs, full responsibility for scientific accuracy, and forcing four competing frontier models to audit and tear down the manuscript across 8 iterations.
- **AI role:** Google Antigravity (Gemini) authored and executed the Python code, matplotlib figures, and LaTeX; ChatGPT, Claude, and Grok provided text-only adversarial critiques without running code or accessing raw DR4 files.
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
  - Real pairs (`N = 71` `S_norm` recoveries): median `1.002`, IQR `[1.000, 1.018]`
  - Injections Regime A (`N = 156` `<= 5 deg` recoveries): median `1.005`, IQR `[1.002, 1.014]`
  - Injections Regime B (`N = 157` `<= 5 deg` recoveries): median `1.135` (`1.14`), IQR `[1.063, 1.393]`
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
```text
69da77a2195bf1a299c4e066013c5e1f9b4a6df70abdad2a7dbe4d8822395c25  reproduce_paper1_v4.py
39705522843d980347598adf27203961fbcc7b6d81c5f6aa7063bbfa73db768a  validate_5th_region_holdout.py
fb43bcd7d863b738e0ec6b24b1819d3872b0ece9b7bb9716868851f84ebe85ef  audit_v6_final.py
a5012622a78efcca8b72fe264b5eb62fc7c162e4a27a0e265679d782741e44cc  audit_v7_extras.py
131ee79d1fe0801db9b28e0f8c380404e0c41525bf0ab42abdaafeb9db408647  audit_v8_final.py
7aac2f004ba9e39eb8ccf1e9fe993a2d9ae422f849f0899383d0fadb8b5da4d9  build_paper1_v6_figure.py
323ae49b4fb91589c344320d5e23c87ca91896c8770ab3b9dae4b32ddc067796  verify_paper1_zip.py
03385d7f7ef5ac5231320999854a7061448301f16c6435e55f2b311356ce288d  paper1_v4_audit_results.json
84ac57ed81e8e12b6f9ea97a3371cebe89b11332b10af66660c870445c6bbd4c  paper1_v6_holdout5_results.json
29b5f23ca257c76a6f40d998544b3978a0cdfbb5b596d317b23d0a4cd86f3ff7  roc_operating_points.csv
f07ddbab48ee6e28306f03972b5892e6ff7583e53fc75d39dfa6f9862d3531da  AUDIT_LOG.md
4416732aa19fc1b232f991ef4fa4449ad60b67571408b961fdb48fd270b97494  paper/main.tex
fdc22dd52aec5750ff79eab6bb6ac0f302ec0a03faa8354efc113cce884367e1  paper/fig1_paper1_rnaas.pdf
8cc9f4c7b7d41a06e445927deb384b4131b18d2358e74a9f2377858d6be9773f  paper/fig1_paper1_rnaas.png
1c6a40f4e478a400e21b7d454e0276f2917f3d1fc1ad70f986b871cc234e553f  paper/rnaas_paper1_submission.zip
00d6bb959cfb3937e8df76a51b2f5b1d3586ccf14ffa6dd15a3cf25ecaf9ee60  paper/aastex701.cls
66b7982dca35f151c5836ba97dde7635d66e0c41126cffae5e808a226c8e1dbb  paper/orcid-ID.png
```
