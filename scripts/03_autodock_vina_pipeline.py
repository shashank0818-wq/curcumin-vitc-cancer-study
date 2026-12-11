# -*- coding: utf-8 -*-
# ==============================================================================
# 03_autodock_vina_pipeline.py
# AutoDock Vina v1.2.7 Orthosteric & Allosteric Molecular Docking Pipeline
#   Receptors : TNF_alpha_trimer.pdbqt, p21_CDK4_CyclinD1_complex.pdbqt
#   Ligands   : Curcumin (CID 969516), L-Ascorbic Acid (CID 54670067),
#               Doxorubicin (CID 31703)
#   Protocol  : Exhaustiveness = 32 | num_modes = 9 | seed = 42
#               Single-ligand, simultaneous dual-ligand (Curc + Vit C), and
#               sequential triple-ligand (Dox onto locked Curc + Vit C Model 1)
# ==============================================================================

import os
import re
import stat
import time
import shutil
import platform
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXHAUSTIVENESS = 32
NUM_MODES = 9
RANDOM_SEED = 42
NUM_CPUS = os.cpu_count() or 8

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR).lower() == "scripts"
    else os.getcwd()
)

LIG_DIR = os.path.join(REPO_ROOT, "ligands_pdbqt")
OUT_DIR = os.path.join(REPO_ROOT, "docking_results_exh32")
COMPLEX_DIR = os.path.join(OUT_DIR, "curc_vitc_complexes")

for d in (LIG_DIR, OUT_DIR, COMPLEX_DIR):
    os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------------------
# 1. Locate or Auto-Download Official AutoDock Vina v1.2.7 Binary
# ------------------------------------------------------------------------------
def get_vina_binary():
    """Finds AutoDock Vina on PATH/repo root, or downloads official v1.2.7 binary."""
    system = platform.system().lower()
    machine = platform.machine().lower()

    if system == "windows":
        vina_filename = "vina_1.2.7_win.exe"
    elif system == "darwin":
        vina_filename = (
            "vina_1.2.7_mac_aarch64" if "arm" in machine else "vina_1.2.7_mac_x86_64"
        )
    else:
        vina_filename = (
            "vina_1.2.7_linux_aarch64"
            if ("aarch" in machine or "arm" in machine)
            else "vina_1.2.7_linux_x86_64"
        )

    # Check local repo root first, then system PATH
    local_bin = os.path.join(REPO_ROOT, vina_filename)
    if os.path.isfile(local_bin) and os.path.getsize(local_bin) > 0:
        return local_bin

    path_bin = shutil.which("vina")
    if path_bin:
        return path_bin

    url = f"https://github.com/forlilab/AutoDock-Vina/releases/download/v1.2.7/{vina_filename}"
    print(f"AutoDock Vina not found locally. Downloading {vina_filename}...")
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    with open(local_bin, "wb") as f:
        f.write(resp.content)
    if system != "windows":
        os.chmod(local_bin, os.stat(local_bin).st_mode | stat.S_IEXEC)
    print(f"[OK] Downloaded Vina binary: {local_bin}")
    return local_bin


VINA_BIN = get_vina_binary()
v_check = subprocess.run([VINA_BIN, "--version"], capture_output=True, text=True, check=True)
print(f"[OK] Vina ready: {v_check.stdout.strip()} | CPU threads: {NUM_CPUS}")


# ------------------------------------------------------------------------------
# 2. Locate Receptor .pdbqt Files
# ------------------------------------------------------------------------------
def find_receptor_pdbqt(target_name):
    """Locates <target_name>.pdbqt inside receptors_pdbqt/ or data/receptors_pdbqt/."""
    fname = f"{target_name}.pdbqt"
    candidates = [
        os.path.join(REPO_ROOT, "receptors_pdbqt", fname),
        os.path.join(os.getcwd(), "receptors_pdbqt", fname),
        os.path.join(REPO_ROOT, "data", "receptors_pdbqt", fname),
        os.path.join(REPO_ROOT, "data", fname),
        os.path.join(REPO_ROOT, fname),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError(
        f"Missing receptor file '{fname}'.\n"
        f"Copy your 'receptors_pdbqt' folder (containing TNF_alpha_trimer.pdbqt and "
        f"p21_CDK4_CyclinD1_complex.pdbqt) into '{REPO_ROOT}' and re-run."
    )


# ------------------------------------------------------------------------------
# 3. Download PubChem 3D Ligands, Minimize (MMFF94, pH 7.4) -> .pdbqt
# ------------------------------------------------------------------------------
LIGANDS_CID = {
    "Curcumin":    "969516",
    "Vitamin_C":   "54670067",
    "Doxorubicin": "31703",
}

ligand_paths = {}
for name, cid in LIGANDS_CID.items():
    sdf_path = os.path.join(LIG_DIR, f"{name}.sdf")
    pdbqt_path = os.path.join(LIG_DIR, f"{name}.pdbqt")
    if not os.path.exists(pdbqt_path):
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/SDF?record_type=3d"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(sdf_path, "wb") as f:
            f.write(r.content)
        subprocess.run(
            [
                "obabel", "-isdf", sdf_path, "-opdbqt", "-O", pdbqt_path,
                "--gen3d", "--minimize", "--ff", "MMFF94", "-p", "7.4",
            ],
            check=True,
            capture_output=True,
        )
    ligand_paths[name] = os.path.abspath(pdbqt_path)
    print(f"[OK] Ligand ready: {ligand_paths[name]}")


# ------------------------------------------------------------------------------
# 4. Verified Grid Box Parameters (Matches Manuscript Table 1)
# ------------------------------------------------------------------------------
GRID_SPECS = [
    ("TNF_alpha_trimer",          "Orthosteric_Trimer_Cavity",     "Orthosteric",  1.672,  4.793,  0.664, 27.41, 28.15, 26.72),
    ("TNF_alpha_trimer",          "Allosteric_TNFR_Interface_AB",  "Allosteric",  -6.416,  2.156,  5.070, 30.00, 30.00, 30.00),
    ("p21_CDK4_CyclinD1_complex", "Orthosteric_CDK4_ATP",          "Orthosteric", 20.402, 12.383,  4.209, 30.00, 26.61, 26.43),
    ("p21_CDK4_CyclinD1_complex", "Allosteric_p21_CDK4_Interface", "Allosteric",  14.017, -7.140, -2.102, 30.00, 30.00, 30.00),
]

grid_df = pd.DataFrame(
    GRID_SPECS,
    columns=[
        "Target_Protein", "Binding_Site", "Site_Type",
        "Center_X", "Center_Y", "Center_Z", "Size_X", "Size_Y", "Size_Z",
    ],
)
grid_df["Box_Volume_A3"] = (grid_df["Size_X"] * grid_df["Size_Y"] * grid_df["Size_Z"]).round(1)
grid_df["Exhaustiveness"] = EXHAUSTIVENESS
grid_df.to_csv(os.path.join(OUT_DIR, "Table1_Grid_Box_Parameters.csv"), index=False)

# Pre-verify both receptor files exist before launching docking
receptor_map = {t: find_receptor_pdbqt(t) for t in grid_df["Target_Protein"].unique()}
for t, rp in receptor_map.items():
    print(f"[OK] Receptor ready: {rp}")


# ------------------------------------------------------------------------------
# 5. Docking Helpers (Checkpointed Vina Execution + Model 1 Complex Locking)
# ------------------------------------------------------------------------------
def run_vina_cached(rec_path, lig_list, center, size, pose_out, log_out, label):
    if os.path.exists(pose_out) and os.path.exists(log_out) and os.path.getsize(pose_out) > 0:
        with open(log_out, "r", encoding="utf-8", errors="ignore") as lf:
            stdout_text = lf.read()
        status, elapsed = "[CACHED]", 0.0
    else:
        t0 = time.time()
        cmd = [
            VINA_BIN,
            "--receptor", rec_path,
            "--ligand", *lig_list,
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(size[0]),
            "--size_y", str(size[1]),
            "--size_z", str(size[2]),
            "--exhaustiveness", str(EXHAUSTIVENESS),
            "--num_modes", str(NUM_MODES),
            "--seed", str(RANDOM_SEED),
            "--cpu", str(NUM_CPUS),
            "--out", pose_out,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        stdout_text = proc.stdout + "\n" + proc.stderr
        with open(log_out, "w", encoding="utf-8") as lf:
            lf.write(stdout_text)
        if proc.returncode != 0 or not os.path.exists(pose_out):
            raise RuntimeError(
                f"AutoDock Vina failed for '{label}' (exit code {proc.returncode}).\n"
                f"Vina output:\n{stdout_text}"
            )
        status = "[DONE]  "

    match = re.search(r"^\s*1\s+([+-]?\d+\.\d+)", stdout_text, re.MULTILINE)
    dg = float(match.group(1)) if match else np.nan
    print(f"  {status} {label:22s} | dG = {dg:6.2f} kcal/mol | {elapsed:5.1f}s", flush=True)
    return dg


def lock_model1_into_receptor(receptor_pdbqt, pose_pdbqt, merged_out):
    """Appends Mode 1 docked ligand coordinates onto rigid receptor for sequential docking."""
    with open(receptor_pdbqt, "r", encoding="utf-8", errors="ignore") as rf:
        rec_lines = [l for l in rf if l.startswith(("ATOM", "HETATM"))]
    lig_lines, in_m1 = [], False
    with open(pose_pdbqt, "r", encoding="utf-8", errors="ignore") as lf:
        for line in lf:
            if line.startswith("MODEL 1"):
                in_m1 = True
                continue
            if line.startswith("ENDMDL") and in_m1:
                break
            if in_m1 and line.startswith(("ATOM", "HETATM")):
                lig_lines.append(line)
    with open(merged_out, "w", encoding="utf-8") as mf:
        mf.writelines(rec_lines + lig_lines)
    return os.path.abspath(merged_out)


# ------------------------------------------------------------------------------
# 6. Execute Docking Across All Orthosteric & Allosteric Pockets
# ------------------------------------------------------------------------------
records = []
for idx, row in grid_df.iterrows():
    tname, slabel, stype = row["Target_Protein"], row["Binding_Site"], row["Site_Type"]
    rec_path = receptor_map[tname]
    center = [row["Center_X"], row["Center_Y"], row["Center_Z"]]
    size = [row["Size_X"], row["Size_Y"], row["Size_Z"]]
    print(f"\n[{idx + 1}/{len(grid_df)}] {tname} | {slabel} ({stype})", flush=True)

    runs = [
        ("Curcumin",        "Curcumin",      [ligand_paths["Curcumin"]]),
        ("Vitamin_C",       "Vitamin_C",     [ligand_paths["Vitamin_C"]]),
        ("Doxorubicin",     "Doxorubicin",   [ligand_paths["Doxorubicin"]]),
        ("Curcumin + VitC", "Curcumin_VitC", [ligand_paths["Curcumin"], ligand_paths["Vitamin_C"]]),
    ]
    curc_vitc_pose = None
    for run_label, tag, lig_list in runs:
        pose_out = os.path.abspath(os.path.join(OUT_DIR, f"{tname}__{slabel}__{tag}_out.pdbqt"))
        log_out = os.path.abspath(os.path.join(OUT_DIR, f"{tname}__{slabel}__{tag}_log.txt"))
        dg = run_vina_cached(rec_path, lig_list, center, size, pose_out, log_out, run_label)
        if run_label == "Curcumin + VitC":
            curc_vitc_pose = pose_out
        records.append({
            "Target_Protein": tname,
            "Site_Type": stype,
            "Binding_Site": slabel,
            "Treatment": run_label,
            "DeltaG_kcal_mol": dg,
            "Pose_File": os.path.basename(pose_out),
        })

    # Sequential triple docking: Doxorubicin onto locked Curcumin + Vitamin C Model 1
    merged_rec = os.path.join(COMPLEX_DIR, f"{tname}__{slabel}__with_CurcVitC.pdbqt")
    lock_model1_into_receptor(rec_path, curc_vitc_pose, merged_rec)
    pose_dox = os.path.abspath(os.path.join(OUT_DIR, f"{tname}__{slabel}__Dox_on_CurcVitC_out.pdbqt"))
    log_dox = os.path.abspath(os.path.join(OUT_DIR, f"{tname}__{slabel}__Dox_on_CurcVitC_log.txt"))
    dg_dox = run_vina_cached(
        merged_rec, [ligand_paths["Doxorubicin"]], center, size,
        pose_dox, log_dox, "Dox (on Curc+VitC)",
    )
    records.append({
        "Target_Protein": tname,
        "Site_Type": stype,
        "Binding_Site": slabel,
        "Treatment": "Dox (on Curc+VitC)",
        "DeltaG_kcal_mol": dg_dox,
        "Pose_File": os.path.basename(pose_dox),
    })


# ------------------------------------------------------------------------------
# 7. Export Table 5 (DeltaG & Cooperativity Shifts DeltaDeltaG) & Figure 10
# ------------------------------------------------------------------------------
df = pd.DataFrame(records)
cols = ["Curcumin", "Vitamin_C", "Doxorubicin", "Curcumin + VitC", "Dox (on Curc+VitC)"]
piv = df.pivot(
    index=["Target_Protein", "Site_Type", "Binding_Site"],
    columns="Treatment",
    values="DeltaG_kcal_mol",
)[cols].copy()

piv["CoDocking_Gain_ddG"] = (piv["Curcumin + VitC"] - piv[["Curcumin", "Vitamin_C"]].min(axis=1)).round(2)
piv["Dox_Shift_ddG"] = (piv["Dox (on Curc+VitC)"] - piv["Doxorubicin"]).round(2)
piv.to_csv(os.path.join(OUT_DIR, "Table5_Docking_Affinities_TNFa_p21.csv"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

# Panel A: Allosteric pockets
allo = piv.xs("Allosteric", level="Site_Type")[cols]
allo.index = ["TNF-a Trimer\n(TNFR Interface A-B)", "p21-CDK4-Cyclin D1\n(p21-CDK4 Interface)"]
allo.plot(kind="bar", ax=ax1, width=0.75, edgecolor="black", linewidth=0.65)
ax1.set_title("A. Allosteric Sites - Binding Affinity (dG, kcal/mol)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Predicted Binding Affinity dG (kcal/mol)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(-12.5, 1.0)
ax1.axhline(0, color="black", linewidth=0.8)
ax1.tick_params(axis="x", rotation=0)
ax1.legend(title="Ligand / Regimen", fontsize=8.2, frameon=True, loc="lower left")
ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Panel B: Sequential Doxorubicin Cooperativity Shift (ddG)
ddg_plot = piv["Dox_Shift_ddG"].reset_index()
labels_b = [
    f"{'TNF-a' if 'TNF' in r.Target_Protein else 'p21-CDK4'}\n({r.Site_Type})"
    for r in ddg_plot.itertuples()
]
vals_b = ddg_plot["Dox_Shift_ddG"].values
clrs_b = ["#2E7D32" if v < 0 else "#C62828" for v in vals_b]

ax2.bar(np.arange(len(vals_b)), vals_b, color=clrs_b, edgecolor="black", linewidth=0.65, width=0.55)
for i, v in enumerate(vals_b):
    va = "top" if v < 0 else "bottom"
    offset = -0.8 if v < 0 else 0.8
    ax2.text(i, v + offset, f"{v:+.2f}", ha="center", va=va, fontsize=9, fontweight="bold")
ax2.axhline(0, color="black", linewidth=0.9)
ax2.set_xticks(np.arange(len(vals_b)))
ax2.set_xticklabels(labels_b, fontsize=9)
ax2.set_ylabel("Sequential Doxorubicin Shift ddG (kcal/mol)", fontsize=10.5, fontweight="bold")
ax2.set_title(
    "B. Doxorubicin Affinity Shift on Curc+VitC Complex\n"
    "(Negative = Cooperative Enhancement | Positive = Steric Crowding)",
    fontsize=10.2, fontweight="bold",
)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Figure10_TNFa_p21_Docking_Exh32.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n[COMPLETE] Table 5 and Figure 10 saved in:\n  {OUT_DIR}")
