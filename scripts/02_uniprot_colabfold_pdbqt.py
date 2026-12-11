# ==============================================================================
# APPENDIX C: SEQUENCE-TO-STRUCTURE MODELING & RIGID RECEPTOR PREPARATION
#   Targets (matching RT-qPCR endpoints):
#     1. Human mature TNF-alpha homotrimer (UniProt P01375, residues 77-233 x 3)
#     2. Human p21 (P38936) co-folded with CDK4 (P11802) and Cyclin D1 (P24385)
#   Steps:
#     Step 1: Retrieve canonical FASTA sequences via UniProt REST API
#     Step 2: Fold 3D complexes via ColabFold / AlphaFold2-Multimer
#     Step 3: Protonate (pH 7.4) & assign AMBER/Kollman-family charges (PDB2PQR)
#             -> convert to rigid receptor .pdbqt (Open Babel -xr)
#             -> plot 300-DPI residue-level pLDDT & inter-chain PAE heatmaps
# ==============================================================================

import os
import glob
import json
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FASTA_DIR  = "fasta_files"
FOLDED_DIR = "folded_models"
PDBQT_DIR  = "receptors_pdbqt"
PLOTS_DIR  = "validation_plots"

for d in (FASTA_DIR, FOLDED_DIR, PDBQT_DIR, PLOTS_DIR):
    os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------------------
# STEP 1: Fetch Canonical Human FASTA Sequences from UniProt REST API
# ------------------------------------------------------------------------------
def fetch_uniprot_sequence(uniprot_id):
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    lines = resp.text.strip().splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


tnfa_full    = fetch_uniprot_sequence("P01375")  # Human TNF-alpha precursor
tnfa_mature  = tnfa_full[76:233]                 # Mature soluble domain (res. 77-233)
p21_seq      = fetch_uniprot_sequence("P38936")  # Human p21 / CDKN1A
cdk4_seq     = fetch_uniprot_sequence("P11802")  # Human CDK4
cyclind1_seq = fetch_uniprot_sequence("P24385")  # Human Cyclin D1

# ':' chain separator triggers AlphaFold2-Multimer in ColabFold
targets = {
    "TNF_alpha_trimer": f"{tnfa_mature}:{tnfa_mature}:{tnfa_mature}",
    "p21_CDK4_CyclinD1_complex": f"{p21_seq}:{cdk4_seq}:{cyclind1_seq}",
}

batch_fasta = os.path.join(FASTA_DIR, "targets.fasta")
with open(batch_fasta, "w") as bf:
    for name, seq in targets.items():
        bf.write(f">{name}\n{seq}\n")
        with open(os.path.join(FASTA_DIR, f"{name}.fasta"), "w") as sf:
            sf.write(f">{name}\n{seq}\n")
print(f"[OK] Saved UniProt multimer FASTA input to: {batch_fasta}")


# ------------------------------------------------------------------------------
# STEP 2: Run ColabFold / AlphaFold2-Multimer (GPU Required)
#   Colab installation command: pip install -q "colabfold[alphafold]"
# ------------------------------------------------------------------------------
colabfold_cmd = [
    "colabfold_batch",
    "--num-models", "1",
    "--num-recycle", "3",
    batch_fasta,
    FOLDED_DIR,
]
if not glob.glob(os.path.join(FOLDED_DIR, "*rank_001*.pdb")):
    subprocess.run(colabfold_cmd, check=True)


# ------------------------------------------------------------------------------
# STEP 3: Receptor Preparation (PDB -> PQR -> Rigid PDBQT) & pLDDT/PAE Plots
# ------------------------------------------------------------------------------
def get_chain_boundaries(pdb_path):
    chains, seen = [], set()
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch, res = (line[21].strip() or "A"), line[22:26].strip()
                if (ch, res) not in seen:
                    seen.add((ch, res))
                    chains.append(ch)
    boundaries, labels, start = [], [], 0
    for i in range(1, len(chains)):
        if chains[i] != chains[i - 1]:
            boundaries.append(i)
            labels.append((chains[i - 1], (start + i) / 2.0))
            start = i
    if chains:
        labels.append((chains[-1], (start + len(chains)) / 2.0))
    return boundaries, labels


def prepare_rigid_pdbqt(pdb_path, target_name):
    pqr_path   = os.path.join(PDBQT_DIR, f"{target_name}.pqr")
    pdbqt_path = os.path.join(PDBQT_DIR, f"{target_name}.pdbqt")

    # Add polar hydrogens at pH 7.4 & assign AMBER (Kollman-family) partial charges
    pqr_res = subprocess.run(
        ["pdb2pqr", "--ff=AMBER", "--with-ph=7.4", "--drop-water", "--nodebump", pdb_path, pqr_path],
        capture_output=True, text=True
    )
    if pqr_res.returncode == 0 and os.path.exists(pqr_path):
        subprocess.run(["obabel", "-ipqr", pqr_path, "-opdbqt", "-O", pdbqt_path, "-xr"], check=True)
        charge_method = "AMBER/Kollman (PDB2PQR + OpenBabel)"
    else:
        subprocess.run(
            ["obabel", "-ipdb", pdb_path, "-opdbqt", "-O", pdbqt_path,
             "-xr", "-p", "7.4", "--partialcharge", "gasteiger"],
            check=True
        )
        charge_method = "Gasteiger fallback (OpenBabel)"

    with open(pdbqt_path, "r") as f:
        lines = f.readlines()
    if any(l.startswith("ROOT") for l in lines):
        raise ValueError(f"{pdbqt_path} contains torsion ROOT tags (invalid rigid receptor).")
    atoms = [l for l in lines if l.startswith("ATOM")]
    polar_h = sum(1 for l in atoms if l.strip().endswith("HD"))
    return pdbqt_path, len(atoms), polar_h, charge_method


def plot_plddt_pae(json_path, pdb_path, target_name):
    with open(json_path, "r") as f:
        data = json.load(f)
    plddt = np.array(data["plddt"], dtype=float)
    pae   = np.array(data["pae"], dtype=float)
    ptm, iptm = data.get("ptm"), data.get("iptm")
    boundaries, chain_labels = get_chain_boundaries(pdb_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    res_idx = np.arange(1, len(plddt) + 1)

    ax1.axhspan(90, 100, color="#0053D6", alpha=0.10, label="Very High (>90)")
    ax1.axhspan(70, 90,  color="#65CBF3", alpha=0.12, label="Confident (70–90)")
    ax1.axhspan(50, 70,  color="#FFDB13", alpha=0.12, label="Low (50–70)")
    ax1.axhspan(0,  50,  color="#FF7D45", alpha=0.12, label="Disordered (<50)")
    ax1.plot(res_idx, plddt, color="#1B365D", linewidth=1.3)
    for b in boundaries:
        ax1.axvline(b, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    for ch, mid in chain_labels:
        ax1.text(mid, 4, f"Chain {ch}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xlim(1, len(plddt))
    ax1.set_ylim(0, 100)
    ax1.set_xlabel("Residue Index", fontweight="bold")
    ax1.set_ylabel("pLDDT Score (0–100)", fontweight="bold")
    ax1.set_title(
        f"{target_name} — Residue Confidence\n(Mean pLDDT = {np.mean(plddt):.1f} | ≥70: {np.mean(plddt >= 70)*100:.1f}%)",
        fontweight="bold"
    )
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.25)

    im = ax2.imshow(pae, cmap="Greens_r", vmin=0, vmax=30, origin="upper")
    for b in boundaries:
        ax2.axhline(b - 0.5, color="black", linestyle="--", linewidth=1.0)
        ax2.axvline(b - 0.5, color="black", linestyle="--", linewidth=1.0)
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Expected Position Error (Å)", fontweight="bold")
    score_txt = f"pTM = {ptm:.2f}" if ptm is not None else ""
    if iptm is not None:
        score_txt += f" | ipTM = {iptm:.2f}"
    ax2.set_xlabel("Scored Residue", fontweight="bold")
    ax2.set_ylabel("Aligned Residue", fontweight="bold")
    ax2.set_title(f"{target_name} — Inter-Chain PAE ({score_txt})", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{target_name}_validation_pLDDT_PAE.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "Target": target_name, "Chains": len(chain_labels), "Residues": len(plddt),
        "Mean_pLDDT": round(float(np.mean(plddt)), 2),
        "Pct_pLDDT_ge_70": round(float(np.mean(plddt >= 70.0) * 100.0), 1),
        "pTM": round(ptm, 3) if ptm is not None else "N/A",
        "ipTM": round(iptm, 3) if iptm is not None else "N/A",
    }


validation_rows = []
for pdb_file in sorted(glob.glob(os.path.join(FOLDED_DIR, "*rank_001*.pdb"))):
    tname = os.path.basename(pdb_file).split("_unrelaxed")[0].split("_relaxed")[0]
    _, n_atoms, n_hd, method = prepare_rigid_pdbqt(pdb_file, tname)
    json_hits = glob.glob(os.path.join(FOLDED_DIR, f"{tname}_scores_rank_001*.json"))
    if json_hits:
        row = plot_plddt_pae(json_hits[0], pdb_file, tname)
        row.update({"PDBQT_Atoms": n_atoms, "Polar_H_HD": n_hd, "Charge_Method": method})
        validation_rows.append(row)

pd.DataFrame(validation_rows).to_csv(os.path.join(PLOTS_DIR, "model_validation_summary.csv"), index=False)
print("[COMPLETE] Rigid receptors saved in receptors_pdbqt/ and validation plots in validation_plots/.")