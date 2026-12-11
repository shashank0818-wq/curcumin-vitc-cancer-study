# -*- coding: utf-8 -*-
# ==============================================================================
# 01_wetlab_results_analysis.py
# Complete Reproducible Wet-Lab Statistical Analysis & 300-DPI Plotting Script
#   1. MTT Cytotoxicity (HL-60 & MDA-MB-231 at 24 h, 48 h, 72 h individually)
#      - Brown-Forsythe variance test (median-centred Levene)
#      - Classical One-Way ANOVA + Welch's unequal-variance One-Way ANOVA
#      - Dunnett's post-hoc test strictly vs. Negative Control (alpha = 0.05)
#      - Unequal-variance Dunnett's T3 audit
#      - Non-linear 2-parameter Hill IC50 regression (MDA 48 h)
#   2. HL-60 (24 h Only) Annexin V-FITC / PI Flow Cytometry (100% normalized)
#   3. RT-qPCR (TNF-alpha & p21/CDKN1A normalized to GAPDH; log2 Fold Change)
#   * Error bars are strictly omitted on normalized Negative Control baselines.
# ==============================================================================

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------------------
# 1. AUTOMATIC FILE & SHEET RESOLUTION (data/ OR REPOSITORY ROOT)
# ------------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR).lower() == "scripts"
    else os.getcwd()
)

SEARCH_DIRS = []
for candidate in [
    os.path.join(os.getcwd(), "data"),
    os.getcwd(),
    os.path.join(REPO_ROOT, "data"),
    REPO_ROOT,
]:
    if os.path.isdir(candidate) and candidate not in SEARCH_DIRS:
        SEARCH_DIRS.append(candidate)


def resolve_excel(exact_names, keyword_groups, content_checker=None):
    """Locates an .xlsx workbook in data/ or the repository root."""
    # Pass 1: exact filename match
    for folder in SEARCH_DIRS:
        for name in exact_names:
            exact_path = os.path.join(folder, name)
            if os.path.exists(exact_path):
                return exact_path

    # Pass 2: keyword match
    for folder in SEARCH_DIRS:
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(".xlsx") or fn.startswith("~$"):
                continue
            low = fn.lower().replace("-", "").replace("_", " ")
            for kw_list in keyword_groups:
                if all(k in low for k in kw_list):
                    return os.path.join(folder, fn)

    # Pass 3: content-based sheet inspection fallback
    if content_checker is not None:
        for folder in SEARCH_DIRS:
            for fn in sorted(os.listdir(folder)):
                if not fn.lower().endswith(".xlsx") or fn.startswith("~$"):
                    continue
                fpath = os.path.join(folder, fn)
                try:
                    if content_checker(fpath):
                        return fpath
                except Exception:
                    continue

    found_summary = {
        d: [f for f in os.listdir(d) if f.lower().endswith(".xlsx")]
        for d in SEARCH_DIRS
    }
    raise FileNotFoundError(
        f"Could not find Excel file matching {exact_names}.\n"
        f"Put all 4 .xlsx files inside '{os.path.join(REPO_ROOT, 'data')}' and re-run.\n"
        f"Excel files currently visible: {found_summary}"
    )


def _is_hl60_wb(fpath):
    s = {x.strip().lower() for x in pd.ExcelFile(fpath).sheet_names}
    return "24 hours 1" in s or ("48 hours" in s and "72hours" in s)


def _is_mda_wb(fpath):
    s = {x.strip().lower() for x in pd.ExcelFile(fpath).sheet_names}
    return {"24 hours", "48 hours", "72 hours"}.issubset(s)


def _is_flow_wb(fpath):
    s = {x.strip().lower() for x in pd.ExcelFile(fpath).sheet_names}
    return "processed_quadrants" in s


def _is_qpcr_wb(fpath):
    xls = pd.ExcelFile(fpath)
    head_df = pd.read_excel(fpath, sheet_name=xls.sheet_names[0], header=None, nrows=4)
    blob = " ".join(str(x).lower() for x in head_df.values.flatten() if pd.notna(x))
    return "tnf" in blob and "gapdh" in blob and "p21" in blob


def resolve_sheet(filepath, preferred_name, token):
    """Matches worksheet names case-insensitively and tolerates spacing differences."""
    sheets = pd.ExcelFile(filepath).sheet_names
    if preferred_name in sheets:
        return preferred_name
    pref_clean = preferred_name.strip().lower()
    for s in sheets:
        if s.strip().lower() == pref_clean:
            return s
    for s in sheets:
        if token.lower() in s.lower():
            return s
    raise ValueError(
        f"Worksheet '{preferred_name}' not found in '{filepath}'. Available sheets: {sheets}"
    )


HL60_MTT_FILE = resolve_excel(
    ["HL60 MTT ASSAY TEST RESULTS FOR ALL PERIODS.xlsx"],
    [["hl60", "mtt"], ["hl60"]],
    content_checker=_is_hl60_wb,
)
MDA_MTT_FILE = resolve_excel(
    [
        "MDA MTT ASSAY TEST RESULTS FOR ALL PERIODS.xlsx",
        "MDA CELLS PIPERINE TREATED 72 HRS 05102026.xlsx",
    ],
    [["mda", "mtt"], ["mda", "piperine"], ["mda"]],
    content_checker=_is_mda_wb,
)
FLOW_FILE = resolve_excel(
    ["flow cytometry results.xlsx"],
    [["flow", "cytometry"], ["flow"]],
    content_checker=_is_flow_wb,
)
QPCR_FILE = resolve_excel(
    ["qPCR results.xlsx", "qPCR results..xlsx"],
    [["qpcr"]],
    content_checker=_is_qpcr_wb,
)

OUT_DIR = os.path.join(REPO_ROOT, "Thesis_Reproducible_Outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("Resolved input files:")
print("  HL-60 MTT :", HL60_MTT_FILE)
print("  MDA MTT   :", MDA_MTT_FILE)
print("  Flow      :", FLOW_FILE)
print("  qPCR      :", QPCR_FILE)


# ------------------------------------------------------------------------------
# 2. SHARED STATISTICAL UTILITIES
# ------------------------------------------------------------------------------
def welch_anova(groups_list):
    """Welch's unequal-variance One-Way ANOVA with Welch-Satterthwaite df."""
    valid = [np.asarray(g, dtype=float) for g in groups_list if len(g) >= 2]
    k = len(valid)
    ns = np.array([len(g) for g in valid], dtype=float)
    means = np.array([np.mean(g) for g in valid], dtype=float)
    vars_ = np.array([max(np.var(g, ddof=1), 1e-12) for g in valid], dtype=float)

    w = ns / vars_
    W = np.sum(w)
    x_bar = np.sum(w * means) / W
    lam = np.sum(((1.0 - w / W) ** 2) / (ns - 1.0))

    df1 = k - 1
    df2 = (k**2 - 1) / (3.0 * lam)
    f_stat = (np.sum(w * (means - x_bar) ** 2) / df1) / (
        1.0 + (2.0 * (k - 2) / (k**2 - 1)) * lam
    )
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return float(f_stat), int(df1), float(df2), p_val


def dunnett_t3_vs_control(ctrl_arr, treat_dict):
    """Unequal-variance Dunnett's T3 audit (each treatment vs. Negative Control)."""
    g0 = np.asarray(ctrl_arr, dtype=float)
    n0, v0 = len(g0), max(np.var(g0, ddof=1), 1e-12)
    m = max(len(treat_dict), 1)
    results = {}

    for name, vals in treat_dict.items():
        g1 = np.asarray(vals, dtype=float)
        if len(g1) < 2:
            results[name] = np.nan
            continue
        n1, v1 = len(g1), max(np.var(g1, ddof=1), 1e-12)
        se = np.sqrt(v1 / n1 + v0 / n0)
        t_stat = abs(np.mean(g1) - np.mean(g0)) / se
        df = ((v1 / n1 + v0 / n0) ** 2) / (
            ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
        )

        def integrand(q):
            chi2_val = stats.chi2.ppf(q, df)
            return (2.0 * stats.norm.cdf(t_stat * np.sqrt(chi2_val / df)) - 1.0) ** m

        cdf_val, _ = integrate.quad(integrand, 1e-10, 1.0 - 1e-10, limit=100)
        results[name] = float(np.clip(1.0 - cdf_val, 0.0, 1.0))
    return results


def p_to_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def normalized_hill(x, ic50, hill):
    """2-parameter normalized Hill inhibition model anchored at 100% control."""
    return 100.0 / (1.0 + (x / ic50) ** hill)


def find_matching_key(viab_dict, must_contain, must_exclude=None):
    """Word-boundary matcher that prevents 'tam' from matching inside 'vitamin'."""
    must_exclude = must_exclude or []
    norm = lambda s: re.sub(r"(\d)\s*mm\b", r"\1mm", str(s).lower())
    for k in viab_dict:
        low = norm(k)
        inc_ok = all(norm(t) in low for t in must_contain)
        exc_hit = any(re.search(rf"\b{re.escape(norm(b))}", low) for b in must_exclude)
        if inc_ok and not exc_hit:
            return k
    return None


# ------------------------------------------------------------------------------
# 3. MTT CYTOTOXICITY PIPELINE (HL-60 & MDA-MB-231; 24 h, 48 h, 72 h)
# ------------------------------------------------------------------------------
def load_raw_od_groups(filepath, sheet_name, r_end):
    """Extracts raw OD570 replicate columns from an MTT worksheet."""
    df = pd.read_excel(filepath, sheet_name=sheet_name, header=None)

    header_row = 0
    for r in range(min(5, len(df))):
        row_text = " ".join(str(x).lower() for x in df.iloc[r].dropna())
        if "neg" in row_text:
            header_row = r
            break

    groups = {}
    skip_headers = {
        "average", "mean", "std", "sd", "error",
        "standard deviation", "viability %", "viability",
    }

    for col in range(df.shape[1]):
        hdr = df.iloc[header_row, col]
        if pd.isna(hdr):
            continue
        name = " ".join(str(hdr).strip().split())
        if not name or name.lower() in skip_headers:
            continue
        if "48" in sheet_name and name.upper() == "TAMOXIFEN +":
            name = "TAMOXIFEN + CURCUMIN 1MM"

        slice_vals = df.iloc[header_row + 1 : header_row + r_end, col]
        vals = pd.to_numeric(slice_vals, errors="coerce").dropna().values.astype(float)
        if len(vals) >= 2:
            groups[name] = vals
    return groups


def run_mtt_pipeline():
    sheet_specs = [
        ("HL60_24h", HL60_MTT_FILE, "24 HOURS 1", "24", 7),
        ("HL60_48h", HL60_MTT_FILE, "48 hours",   "48", 4),
        ("HL60_72h", HL60_MTT_FILE, "72hours",    "72", 4),
        ("MDA_24h",  MDA_MTT_FILE,  "24 HOURS",   "24", 7),
        ("MDA_48h",  MDA_MTT_FILE,  "48 HOURS",   "48", 7),
        ("MDA_72h",  MDA_MTT_FILE,  "72 HOURS",   "72", 7),
    ]

    omnibus_rows, posthoc_rows, ic50_rows = [], [], []

    for tag, fp, pref_sheet, token, r_end in sheet_specs:
        sheet = resolve_sheet(fp, pref_sheet, token)
        raw = load_raw_od_groups(fp, sheet, r_end)
        neg_matches = [k for k in raw if "neg" in k.lower()]
        if not neg_matches:
            raise ValueError(
                f"No Negative Control column found in {tag} (sheet '{sheet}'). "
                f"Columns: {list(raw.keys())}"
            )
        neg_key = neg_matches[0]
        neg_mean_od = float(np.mean(raw[neg_key]))

        ordered = [neg_key] + [k for k in raw if k != neg_key]
        viab = {k: (raw[k] / neg_mean_od) * 100.0 for k in ordered}
        arrs = [viab[k] for k in ordered]

        bf_stat, bf_p = stats.levene(*arrs, center="median")
        f_std, p_std = stats.f_oneway(*arrs)
        f_w, df1, df2, p_w = welch_anova(arrs)

        treat_keys = ordered[1:]
        dun_res = stats.dunnett(*[viab[k] for k in treat_keys], control=viab[neg_key])
        dun_map = {k: float(p) for k, p in zip(treat_keys, dun_res.pvalue)}
        t3_map = dunnett_t3_vs_control(viab[neg_key], {k: viab[k] for k in treat_keys})

        omnibus_rows.append({
            "Cohort": tag,
            "Sheet": sheet,
            "Groups_k": len(ordered),
            "Ctrl_Mean_OD570": round(neg_mean_od, 4),
            "BrownForsythe_p": round(bf_p, 5),
            "ANOVA_F": round(f_std, 3),
            "ANOVA_p": p_std,
            "Welch_F": round(f_w, 3),
            "Welch_df1": df1,
            "Welch_df2": round(df2, 2),
            "Welch_p": p_w,
        })

        for k in ordered:
            m_val = float(np.mean(viab[k]))
            sd_val = float(np.std(viab[k], ddof=1)) if len(viab[k]) > 1 else 0.0
            posthoc_rows.append({
                "Cohort": tag,
                "Treatment": k,
                "n": len(viab[k]),
                "Mean_Viability_%": round(m_val, 2),
                "SD_%": round(sd_val, 2),
                "Dunnett_p_vs_NC": np.nan if k == neg_key else round(dun_map[k], 5),
                "Dunnett_T3_p_vs_NC": np.nan if k == neg_key else round(t3_map[k], 5),
                "Significance": "Control" if k == neg_key else p_to_stars(dun_map[k]),
            })

        # 300-DPI Bar Chart (NO error bar on Negative Control baseline)
        means = [float(np.mean(viab[k])) for k in ordered]
        sds = [0.0 if k == neg_key else float(np.std(viab[k], ddof=1)) for k in ordered]
        colors = ["#607D8B" if k == neg_key else "#1B4F72" for k in ordered]

        fig, ax = plt.subplots(figsize=(max(9.0, len(ordered) * 0.95), 5.2), dpi=300)
        x = np.arange(len(ordered))
        ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.7, width=0.64)
        ax.errorbar(
            x[1:], means[1:], yerr=sds[1:],
            fmt="none", ecolor="black", capsize=4, linewidth=1.1,
        )

        for i, k in enumerate(ordered):
            if k != neg_key:
                stars = p_to_stars(dun_map[k])
                if stars != "ns":
                    ax.text(
                        x[i], means[i] + sds[i] + 2.2, stars,
                        ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                    )

        ax.axhline(100, color="gray", linestyle=":", linewidth=0.9)
        ax.axhline(
            50, color="#B71C1C", linestyle="--", linewidth=0.9,
            alpha=0.75, label="50% Viability (IC50 threshold)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(ordered, rotation=32, ha="right", fontsize=8.5)
        ax.set_ylabel("Cell Viability (% of Negative Control)", fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, max(125, max(m + s for m, s in zip(means, sds)) + 15))
        title_str = (
            f"{tag.replace('_', ' ')} - MTT Cell Viability\n"
            f"(One-Way ANOVA p={p_std:.2e} | Welch p={p_w:.2e} | Stars = Dunnett vs. NC)"
        )
        ax.set_title(title_str, fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"MTT_{tag}_Dunnett.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  [OK] MTT {tag} (sheet '{sheet}') -> ANOVA p={p_std:.3e}, Welch p={p_w:.3e}")

        # Non-linear Hill IC50 regression for MDA 48 h
        if tag == "MDA_48h":
            series_defs = {
                "Curcumin + Vitamin C": [
                    (1.0, ["curcumin", "vitamin c", "1mm"], ["dox", "tam"]),
                    (2.0, ["curcumin", "vitamin c", "2mm"], ["2.5", "dox", "tam"]),
                    (2.5, ["curcumin", "vitamin c", "2.5mm"], ["2mm", "dox", "tam"]),
                ],
                "Vitamin C Alone": [
                    (1.0, ["vitamin c", "1mm"], ["curc", "dox", "tam"]),
                    (2.0, ["vitamin c", "2mm"], ["curc", "dox", "tam"]),
                ],
                "Curcumin Alone": [
                    (1.0, ["curcumin", "1mm"], ["vit", "dox", "tam"]),
                    (2.0, ["curcumin", "2mm"], ["vit", "dox", "tam"]),
                ],
            }
            fig_ic, ax_ic = plt.subplots(figsize=(7.6, 5.2), dpi=300)
            palette = ["#C62828", "#1565C0", "#2E7D32"]
            plotted_any = False

            for (label, specs), clr in zip(series_defs.items(), palette):
                x_pts = [0.01] * len(viab[neg_key])
                y_pts = list(viab[neg_key])
                doses_plot, means_plot, sds_plot = [], [], []

                for dose_mm, inc_terms, exc_terms in specs:
                    matched_key = find_matching_key(viab, inc_terms, exc_terms)
                    if matched_key is not None:
                        vals = viab[matched_key]
                        x_pts.extend([dose_mm] * len(vals))
                        y_pts.extend(list(vals))
                        doses_plot.append(dose_mm)
                        means_plot.append(float(np.mean(vals)))
                        sds_plot.append(float(np.std(vals, ddof=1)))

                if len(doses_plot) >= 2:
                    plotted_any = True
                    x_arr, y_arr = np.array(x_pts, float), np.array(y_pts, float)
                    popt, pcov = optimize.curve_fit(
                        normalized_hill, x_arr, y_arr,
                        p0=[1.5, 2.0], bounds=([0.05, 0.2], [20.0, 12.0]), maxfev=20000,
                    )
                    ic50, hill = float(popt[0]), float(popt[1])
                    se_ic50 = float(np.sqrt(np.diag(pcov))[0])
                    dof = max(len(x_arr) - 2, 1)
                    t_crit = float(stats.t.ppf(0.975, dof))
                    ci_lo = max(0.0, ic50 - t_crit * se_ic50)
                    ci_hi = ic50 + t_crit * se_ic50
                    y_pred = normalized_hill(x_arr, *popt)
                    r2 = float(
                        1.0 - np.sum((y_arr - y_pred) ** 2) / np.sum((y_arr - np.mean(y_arr)) ** 2)
                    )

                    ic50_rows.append({
                        "Cohort": tag,
                        "Series": label,
                        "IC50_mM": round(ic50, 3),
                        "SE_mM": round(se_ic50, 3),
                        "CI95_Lower_mM": round(ci_lo, 3),
                        "CI95_Upper_mM": round(ci_hi, 3),
                        "Hill_Slope": round(hill, 2),
                        "R_squared": round(r2, 4),
                    })

                    xs = np.logspace(np.log10(0.05), np.log10(3.5), 300)
                    ax_ic.errorbar(
                        doses_plot, means_plot, yerr=sds_plot,
                        fmt="o", color=clr, capsize=4,
                    )
                    lbl_txt = f"{label}: IC50 = {ic50:.2f} +/- {se_ic50:.2f} mM (R2 = {r2:.3f})"
                    ax_ic.plot(xs, normalized_hill(xs, *popt), color=clr, linewidth=2.2, label=lbl_txt)

            if plotted_any:
                ax_ic.axhline(50, color="black", linestyle="--", linewidth=1.0, label="50% Inhibition Threshold")
                ax_ic.set_xscale("log")
                ax_ic.set_xlabel("Concentration (mM, log scale)", fontsize=10.5, fontweight="bold")
                ax_ic.set_ylabel("Cell Viability (% of Control)", fontsize=10.5, fontweight="bold")
                ax_ic.set_title("MDA (48 h) - Non-Linear Hill Dose-Response Curves", fontsize=11, fontweight="bold")
                ax_ic.set_ylim(0, 115)
                ax_ic.legend(frameon=True, fontsize=8.5)
                ax_ic.grid(alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, "MTT_MDA_48h_IC50_Curves.png"), dpi=300, bbox_inches="tight")
            plt.close(fig_ic)

    return pd.DataFrame(omnibus_rows), pd.DataFrame(posthoc_rows), pd.DataFrame(ic50_rows)


# ------------------------------------------------------------------------------
# 4. HL-60 (24 h ONLY) ANNEXIN V-FITC / PI FLOW CYTOMETRY PIPELINE
# ------------------------------------------------------------------------------
def run_flow_cytometry_pipeline():
    sheets = pd.ExcelFile(FLOW_FILE).sheet_names
    flow_sheet = "Processed_Quadrants" if "Processed_Quadrants" in sheets else sheets[0]
    df_all = pd.read_excel(FLOW_FILE, sheet_name=flow_sheet)

    keep_rows = []
    for _, row in df_all.iterrows():
        if pd.isna(row.get("Treatment")) or pd.isna(row.get("Viable_LL_%")):
            if keep_rows:
                break
            continue
        keep_rows.append(row)
    raw_df = pd.DataFrame(keep_rows).copy()

    q_cols = ["Viable_LL_%", "Early_Apop_LR_%", "Late_Apop_UR_%", "Necrotic_UL_%"]
    for c in q_cols:
        raw_df[c] = pd.to_numeric(raw_df[c], errors="coerce")
    raw_df = raw_df.dropna(subset=q_cols).copy()

    def map_group(label):
        s = str(label).strip().upper()
        if "NEGATIVE" in s:
            return "Negative Control"
        if "POSITIVE" in s:
            return "Positive Control"
        if "3MM" in s:
            return "Curcumin 3 mM + Vit C 0.1 mM"
        if "2MM" in s:
            return "Curcumin + Vit C (2 mM)"
        if "DOX" in s and "CURCUMIN" in s:
            return "Curcumin + Vit C + Doxorubicin"
        if "DOXORUBICIN" in s:
            return "Doxorubicin"
        return "Curcumin + Vit C (1 mM)"

    raw_df["Condition"] = raw_df["Treatment"].apply(map_group)

    row_sum = raw_df[q_cols].sum(axis=1)
    for c in q_cols:
        raw_df[c] = (raw_df[c] / row_sum) * 100.0
    raw_df["Total_Apoptosis_%"] = raw_df["Early_Apop_LR_%"] + raw_df["Late_Apop_UR_%"]

    cond_order = [
        "Negative Control",
        "Positive Control",
        "Doxorubicin",
        "Curcumin + Vit C (1 mM)",
        "Curcumin + Vit C (2 mM)",
        "Curcumin 3 mM + Vit C 0.1 mM",
        "Curcumin + Vit C + Doxorubicin",
    ]
    cond_order = [c for c in cond_order if (raw_df["Condition"] == c).any()]

    stat_groups = {
        c: raw_df.loc[raw_df["Condition"] == c, "Total_Apoptosis_%"].values
        for c in cond_order
        if len(raw_df.loc[raw_df["Condition"] == c]) >= 2
    }
    arrs = list(stat_groups.values())
    bf_stat, bf_p = stats.levene(*arrs, center="median")
    f_std, p_std = stats.f_oneway(*arrs)
    f_w, df1, df2, p_w = welch_anova(arrs)

    ctrl_vals = stat_groups["Negative Control"]
    treat_names = [k for k in stat_groups if k != "Negative Control"]
    dun_res = stats.dunnett(*[stat_groups[k] for k in treat_names], control=ctrl_vals)
    dun_map = {k: float(p) for k, p in zip(treat_names, dun_res.pvalue)}

    summary = []
    for c in cond_order:
        sub = raw_df[raw_df["Condition"] == c]
        sig_label = (
            "Control"
            if c == "Negative Control"
            else ("n=1" if c not in dun_map else p_to_stars(dun_map[c]))
        )
        summary.append({
            "Condition": c,
            "n": len(sub),
            "Viable_Mean_%": round(sub["Viable_LL_%"].mean(), 2),
            "Early_Apop_Mean_%": round(sub["Early_Apop_LR_%"].mean(), 2),
            "Late_Apop_Mean_%": round(sub["Late_Apop_UR_%"].mean(), 2),
            "Necrotic_Mean_%": round(sub["Necrotic_UL_%"].mean(), 2),
            "Total_Apop_Mean_%": round(sub["Total_Apoptosis_%"].mean(), 2),
            "Total_Apop_SD_%": round(sub["Total_Apoptosis_%"].std(ddof=1), 2) if len(sub) > 1 else np.nan,
            "Dunnett_p_vs_NC": np.nan if c not in dun_map else round(dun_map[c], 5),
            "Significance": sig_label,
        })
    sum_df = pd.DataFrame(summary)

    # 300-DPI 2-Panel HL-60 (24 h Only) Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)
    x = np.arange(len(cond_order))

    q_mean_cols = ["Viable_Mean_%", "Early_Apop_Mean_%", "Late_Apop_Mean_%", "Necrotic_Mean_%"]
    q_labels = [
        "Viable (Annexin V-/PI-)",
        "Early Apoptotic (Annexin V+/PI-)",
        "Late Apoptotic (Annexin V+/PI+)",
        "Necrotic (Annexin V-/PI+)",
    ]
    q_colors = ["#2E7D32", "#FFB300", "#D32F2F", "#4A148C"]
    bottom = np.zeros(len(cond_order))
    for col, lbl, clr in zip(q_mean_cols, q_labels, q_colors):
        vals = sum_df[col].values
        ax1.bar(x, vals, bottom=bottom, color=clr, edgecolor="black", linewidth=0.6, label=lbl, width=0.62)
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Cell Population (% of Gated Events)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_title("A. HL-60 (24 h) - Quadrant Distribution (100% Normalized)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=8.2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    apop_m = sum_df["Total_Apop_Mean_%"].values
    apop_sd = sum_df["Total_Apop_SD_%"].fillna(0.0).values
    bar_clrs = ["#607D8B" if c == "Negative Control" else "#C62828" for c in cond_order]
    ax2.bar(x, apop_m, color=bar_clrs, edgecolor="black", linewidth=0.65, width=0.62)

    # Omit error bar on Negative Control (index 0) and unreplicated n=1 bars
    for i in range(1, len(cond_order)):
        if sum_df.loc[i, "n"] >= 2:
            ax2.errorbar(
                x[i], apop_m[i], yerr=apop_sd[i],
                fmt="none", ecolor="black", capsize=4, linewidth=1.1,
            )
        sig = sum_df.loc[i, "Significance"]
        if sig not in {"ns", "n=1", "Control"}:
            ax2.text(x[i], apop_m[i] + apop_sd[i] + 2.2, sig, ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_order, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Total Apoptosis (Early + Late, %)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_title(
        f"B. HL-60 (24 h) - Total Apoptosis vs. Negative Control\n"
        f"(ANOVA p={p_std:.3e} | Welch p={p_w:.3e} | Stars = Dunnett vs. NC)",
        fontsize=10.5, fontweight="bold",
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "FlowCytometry_HL60_24h_100pct.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Flow Cytometry (HL-60 24 h) -> ANOVA p={p_std:.4f}, Welch p={p_w:.4f}")

    flow_omnibus = pd.DataFrame([{
        "Assay": "HL-60_24h_FlowCytometry",
        "BrownForsythe_p": round(bf_p, 5),
        "ANOVA_F": round(f_std, 3),
        "ANOVA_p": p_std,
        "Welch_F": round(f_w, 3),
        "Welch_df1": df1,
        "Welch_df2": round(df2, 2),
        "Welch_p": p_w,
    }])
    return sum_df, flow_omnibus


# ------------------------------------------------------------------------------
# 5. RT-qPCR PIPELINE (TNF-alpha & p21/CDKN1A; Livak-Schmittgen 2^-ddCt)
# ------------------------------------------------------------------------------
def run_qpcr_pipeline():
    sheets = pd.ExcelFile(QPCR_FILE).sheet_names
    raw = pd.read_excel(QPCR_FILE, sheet_name=sheets[0], header=None)

    targets_order = [
        ("NEGATIVE CONTROL",                   "Negative Control"),
        ("POSITIVE CONTROL",                   "Positive Control"),
        ("DOXORUBICIN",                        "Doxorubicin"),
        ("CURCUMIN + VITAMIN C",               "Curcumin + Vit C"),
        ("CURCUMIN + VITAMIN C + DOXORUBICIN", "Curcumin + Vit C + Dox"),
    ]
    col0_norm = (
        raw.iloc[:, 0]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )

    row_indices, short_labels = [], []
    for exact_key, pretty_lbl in targets_order:
        hits = col0_norm[col0_norm == exact_key].index.tolist()
        if not hits:
            raise ValueError(f"Could not find qPCR row '{exact_key}' in column A of '{QPCR_FILE}'.")
        row_indices.append(hits[0])
        short_labels.append(pretty_lbl)

    sample_rows = raw.loc[row_indices].reset_index(drop=True)
    tnfa_ct = sample_rows.iloc[:, 2:5].astype(float).values
    gapdh_ct = sample_rows.iloc[:, 6:9].astype(float).values
    p21_ct = sample_rows.iloc[:, 10:13].astype(float).values

    gapdh_audit = pd.DataFrame({
        "Sample": short_labels,
        "GAPDH_Mean_Ct": np.round(gapdh_ct.mean(axis=1), 2),
        "GAPDH_SD_Ct": np.round(gapdh_ct.std(axis=1, ddof=1), 2),
        "Shift_vs_NC_Cycles": np.round(gapdh_ct.mean(axis=1) - gapdh_ct[0].mean(), 2),
    })

    genes = [("TNF-alpha", tnfa_ct), ("p21 (CDKN1A)", p21_ct)]
    qpcr_summary, qpcr_omnibus = [], []

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, sharey=True)

    for ax, (gene_name, target_ct) in zip(axes, genes):
        dct = target_ct - gapdh_ct
        ddct = dct - dct[0]
        log2_fc = -ddct

        dct_list = [dct[i] for i in range(len(short_labels))]
        bf_stat, bf_p = stats.levene(*dct_list, center="median")
        f_std, p_std = stats.f_oneway(*dct_list)
        f_w, df1, df2, p_w = welch_anova(dct_list)
        dun_res = stats.dunnett(*dct_list[1:], control=dct_list[0])
        dun_pvals = [np.nan] + [float(p) for p in dun_res.pvalue]

        qpcr_omnibus.append({
            "Gene": gene_name,
            "BrownForsythe_p": round(bf_p, 4),
            "ANOVA_F": round(f_std, 3),
            "ANOVA_p": round(p_std, 4),
            "Welch_F": round(f_w, 3),
            "Welch_df1": df1,
            "Welch_df2": round(df2, 2),
            "Welch_p": round(p_w, 4),
        })

        means_l2, sds_l2 = [], []
        for i, lbl in enumerate(short_labels):
            m_l2 = float(np.mean(log2_fc[i]))
            sd_l2 = 0.0 if i == 0 else float(np.std(log2_fc[i], ddof=1))
            means_l2.append(m_l2)
            sds_l2.append(sd_l2)
            qpcr_summary.append({
                "Gene": gene_name,
                "Sample": lbl,
                "Mean_Target_Ct": round(float(target_ct[i].mean()), 2),
                "Mean_GAPDH_Ct": round(float(gapdh_ct[i].mean()), 2),
                "Mean_DeltaCt": round(float(dct[i].mean()), 2),
                "Mean_log2FC": round(m_l2, 2),
                "SD_log2FC": round(sd_l2, 2),
                "Fold_Change_2^-ddCt": round(float(2.0 ** m_l2), 4),
                "Dunnett_p_vs_NC": np.nan if i == 0 else round(dun_pvals[i], 4),
                "Significance": "Control" if i == 0 else p_to_stars(dun_pvals[i]),
            })

        x = np.arange(len(short_labels))
        clrs = ["#607D8B" if i == 0 else "#1B4F72" for i in range(len(short_labels))]
        ax.bar(x, means_l2, color=clrs, edgecolor="black", linewidth=0.65, width=0.58)
        ax.errorbar(
            x[1:], means_l2[1:], yerr=sds_l2[1:],
            fmt="none", ecolor="black", capsize=4, linewidth=1.1,
        )

        ax.axhline(0, color="black", linewidth=0.9)
        ax.axhline(1, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axhline(-1, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="+/-1 log2FC (2-fold threshold)")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=24, ha="right", fontsize=8.8)
        ax.set_ylabel("Relative Expression (log2 Fold Change, -ddCt)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{gene_name} (Normalized to GAPDH)\n(ANOVA p={p_std:.3f} | Welch p={p_w:.3f})",
            fontsize=10.5, fontweight="bold",
        )
        ax.legend(loc="lower left", fontsize=8.2, frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        print(f"  [OK] qPCR {gene_name} -> ANOVA p={p_std:.4f}, Welch p={p_w:.4f}")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "qPCR_TNFa_p21_log2FC.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pd.DataFrame(qpcr_summary), pd.DataFrame(qpcr_omnibus), gapdh_audit


# ------------------------------------------------------------------------------
# 6. MAIN EXECUTION & MASTER EXCEL EXPORT
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    mtt_omni, mtt_ph, mtt_ic50 = run_mtt_pipeline()
    flow_sum, flow_omni = run_flow_cytometry_pipeline()
    qpcr_sum, qpcr_omni, gapdh = run_qpcr_pipeline()

    master_xlsx = os.path.join(OUT_DIR, "Master_Statistical_Results.xlsx")
    with pd.ExcelWriter(master_xlsx, engine="openpyxl") as writer:
        mtt_omni.to_excel(writer, sheet_name="MTT_ANOVA_Welch", index=False)
        mtt_ph.to_excel(writer, sheet_name="MTT_Dunnett_PostHoc", index=False)
        mtt_ic50.to_excel(writer, sheet_name="MTT_MDA48h_IC50", index=False)
        flow_sum.to_excel(writer, sheet_name="Flow_HL60_24h", index=False)
        flow_omni.to_excel(writer, sheet_name="Flow_ANOVA_Welch", index=False)
        qpcr_sum.to_excel(writer, sheet_name="qPCR_log2FC_Dunnett", index=False)
        qpcr_omni.to_excel(writer, sheet_name="qPCR_ANOVA_Welch", index=False)
        gapdh.to_excel(writer, sheet_name="MIQE_GAPDH_Audit", index=False)

    print(f"\n[COMPLETE] All 300-DPI figures and Master_Statistical_Results.xlsx saved to:\n  {OUT_DIR}")
