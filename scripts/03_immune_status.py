"""
Step 3: from cell labels to an immune profile per tumour.

  a) Marker-gene check. scANVI can only choose between cell types it has seen.
     Cells that are not in the reference get forced into the closest class,
     often with high certainty. So I score every cell for marker genes of
     immune cells that are missing from the reference (here: mast cells) and
     relabel cells that clearly express them.
  b) Per tumour: fraction of T/NK cells, CD8 T cells, helper T cells, Tregs,
     monocytes, macrophages and B/plasma cells, plus an interferon/checkpoint
     score in the tumour cells (CD274/PD-L1, IDO1, CXCL9, CXCL10, STAT1).
  c) Immune-hot vs immune-cold: a two-component mixture model on the
     T/NK fraction, so the cut-off comes from the data and not from me
     (Martin et al. 2025 also used a mixture model to define TIL-rich and TIL-poor).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "simulated"
RES = ROOT / "results"
FIG = RES / "figures"

adata = sc.read_h5ad(DATA / "tumour_cohort.h5ad")
labels = pd.read_csv(RES / "cell_labels.csv", index_col=0)
adata.obs = adata.obs.join(labels[["predicted_cell_type", "prediction_certainty"]])
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# --- a) marker-gene check for cell types missing from the reference ----------
MAST = ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"]
# a cell is called a mast cell when at least 3 of the 6 mast markers are detected
# (a simple, explainable rule; one marker alone can come from ambient RNA)
raw = sc.read_h5ad(DATA / "tumour_cohort.h5ad")[:, MAST].X
n_detected = np.asarray((raw > 0).sum(axis=1)).ravel()
adata.obs["mast_markers_detected"] = n_detected
flag = pd.Series(n_detected >= 3, index=adata.obs_names)
adata.obs["final_cell_type"] = adata.obs["predicted_cell_type"].astype(str)
adata.obs.loc[flag, "final_cell_type"] = "Mast cell (marker check)"

truth_mast = adata.obs["true_cell_type"].astype(str) == "Mast cell"
recall = (flag & truth_mast).sum() / truth_mast.sum()
precision = (flag & truth_mast).sum() / max(flag.sum(), 1)
print(f"Marker check flagged {flag.sum()} cells as mast cells "
      f"(recall {recall:.3f}, precision {precision:.3f})")
print("scANVI had given these cells:", adata.obs.loc[flag, "predicted_cell_type"].value_counts().to_dict())
print(f"Median scANVI certainty of the flagged cells: {adata.obs.loc[flag, 'prediction_certainty'].median():.2f}")

known = ~truth_mast
final_acc = (adata.obs["final_cell_type"].str.replace(" (marker check)", "", regex=False)
             == adata.obs["true_cell_type"].astype(str)).mean()
print(f"Overall label accuracy after the marker check (all cells): {final_acc:.3f}")

# --- b) immune profile per tumour ---------------------------------------------
groups = {
    "T_NK": ["CD8 T cell", "CD4 helper T cell", "Regulatory T cell", "NK cell"],
    "CD8_T": ["CD8 T cell"], "CD4_helper_T": ["CD4 helper T cell"], "Treg": ["Regulatory T cell"],
    "monocyte": ["Classical monocyte"], "macrophage": ["Macrophage"],
    "B_plasma": ["B cell", "Plasma cell"], "mast": ["Mast cell (marker check)"],
}
obs = adata.obs
rows = []
IFN = ["CD274", "IDO1", "CXCL9", "CXCL10", "STAT1"]
sc.tl.score_genes(adata, IFN, score_name="ifn_score", random_state=0)
for tid, d in obs.groupby("tumour_id", observed=True):
    r = {"tumour_id": tid, "site": d["site"].iloc[0], "n_cells": len(d)}
    for name, cts in groups.items():
        r[f"{name}_fraction"] = d["final_cell_type"].isin(cts).mean()
    tum = d["final_cell_type"] == "Tumour epithelial"
    r["tumour_ifn_score"] = adata.obs.loc[d.index[tum], "ifn_score"].mean()
    r["CD8_to_Treg"] = (d["final_cell_type"] == "CD8 T cell").sum() / max((d["final_cell_type"] == "Regulatory T cell").sum(), 1)
    rows.append(r)
prof = pd.DataFrame(rows).set_index("tumour_id")

# --- c) hot vs cold with a mixture model -----------------------------------
# fit on the fraction itself: on a log scale the few very cold tumours stretch the cold group
x = prof[["T_NK_fraction"]].values
# shared ("tied") variance, so the two groups are split by one threshold:
# with separate variances a very hot tumour can fall back into a wide "cold" component
gmm = GaussianMixture(n_components=2, covariance_type="tied", n_init=10, random_state=0).fit(x)
hot_comp = int(np.argmax(gmm.means_.ravel()))
prof["p_hot"] = gmm.predict_proba(x)[:, hot_comp]
prof["immune_status"] = np.where(prof["p_hot"] > 0.5, "hot", "cold")

truth = pd.read_csv(DATA / "truth_tumours.csv", index_col="tumour_id")
prof = prof.join(truth[["true_immune_status", "true_T_NK_fraction", "true_myeloid_fraction"]])
status_acc = (prof["immune_status"] == prof["true_immune_status"]).mean()
rho_t = spearmanr(prof["T_NK_fraction"], prof["true_T_NK_fraction"])[0]
print(f"Hot/cold agreement with planted status: {status_acc:.3f} ({len(prof)} tumours)")
print(f"Spearman rho, estimated vs planted T/NK fraction: {rho_t:.3f}")
print(pd.crosstab(prof["site"], prof["immune_status"]))

rho_tm, p_tm = spearmanr(prof["T_NK_fraction"], prof["monocyte_fraction"] + prof["macrophage_fraction"])
print(f"T/NK vs myeloid fraction across tumours: rho={rho_tm:.2f}, p={p_tm:.2f}")
u = mannwhitneyu(prof.loc[prof.immune_status == "hot", "tumour_ifn_score"],
                 prof.loc[prof.immune_status == "cold", "tumour_ifn_score"])
print(f"Tumour-cell IFN/PD-L1 score, hot vs cold: Mann-Whitney p={u.pvalue:.2g}")
prof.to_csv(RES / "tumour_immune_profile.csv")

# --- figures ---------------------------------------------------------------
order = prof.sort_values("T_NK_fraction").index
comp = obs.groupby("tumour_id", observed=True)["final_cell_type"].value_counts(normalize=True).unstack(fill_value=0)
comp = comp.loc[order]
fig, ax = plt.subplots(figsize=(13, 5))
comp.plot(kind="bar", stacked=True, ax=ax, width=0.85, colormap="tab20")
for i, t in enumerate(order):
    ax.text(i, 1.01, "H" if prof.loc[t, "immune_status"] == "hot" else "C", ha="center", fontsize=8)
ax.set_ylabel("Fraction of cells")
ax.set_xlabel("Tumour (sorted by T/NK fraction; H = hot, C = cold)")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
ax.set_ylim(0, 1.06)
plt.savefig(FIG / "composition_per_tumour.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
colors = {"EC": "tab:blue", "HGSOC": "tab:orange", "VSCC": "tab:green"}
for site, d in prof.groupby("site"):
    axes[0].scatter(d["T_NK_fraction"], d["monocyte_fraction"] + d["macrophage_fraction"],
                    label=site, c=colors[site], s=40)
axes[0].set_xlabel("T/NK fraction")
axes[0].set_ylabel("Monocyte + macrophage fraction")
axes[0].set_title("Lymphoid and myeloid infiltration")
axes[0].legend()
prof.boxplot(column="tumour_ifn_score", by="immune_status", ax=axes[1])
axes[1].set_title("IFN / PD-L1 programme in tumour cells")
axes[1].set_xlabel("")
plt.suptitle("")
plt.savefig(FIG / "immune_axes.png", dpi=150, bbox_inches="tight")
plt.close()

pd.Series({"mast_recall": recall, "mast_precision": precision, "final_label_accuracy": final_acc,
           "hot_cold_agreement": status_acc, "rho_T_fraction": rho_t,
           "rho_T_vs_myeloid": rho_tm, "p_ifn_hot_vs_cold": u.pvalue}).to_csv(
    RES / "immune_status_summary.csv", header=["value"])
