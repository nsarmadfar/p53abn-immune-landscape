"""
Step 2: label the tumour cells by mapping them to the reference atlas with scANVI.

  - train scVI on the reference, then scANVI with the reference labels
  - map the tumour cells onto the trained model (scArches-style query mapping),
    so the reference model is not retrained on the patients
  - transfer labels and keep the prediction uncertainty
  - check the labels in two ways:
      a) against the planted cell types (possible only because the data are simulated)
      b) against known marker genes, the check I would also use on real data
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "simulated"
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
scvi.settings.seed = 2026
sc.settings.n_jobs = 1  # small machine

ref = sc.read_h5ad(DATA / "reference_atlas.h5ad")
query = sc.read_h5ad(DATA / "tumour_cohort.h5ad")
for a in (ref, query):
    a.layers["counts"] = a.X.copy()

# highly variable genes from the reference only
sc.pp.highly_variable_genes(ref, n_top_genes=1000, flavor="seurat_v3", layer="counts")
hvg = ref.var_names[ref.var["highly_variable"]]
ref = ref[:, hvg].copy()
query = query[:, hvg].copy()

# --- reference model -------------------------------------------------------
scvi.model.SCVI.setup_anndata(ref, layer="counts", batch_key="batch", labels_key="cell_type")
vae = scvi.model.SCVI(ref, n_latent=20, n_layers=2)
vae.train(max_epochs=40, early_stopping=True, enable_progress_bar=False)
lvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
lvae.train(max_epochs=20, n_samples_per_label=200, enable_progress_bar=False)
ref_acc = (lvae.predict() == ref.obs["cell_type"].values).mean()
print(f"Reference self-prediction accuracy: {ref_acc:.3f}")

# --- query mapping ---------------------------------------------------------
query.obs["cell_type"] = "Unknown"
scvi.model.SCANVI.prepare_query_anndata(query, lvae)
qvae = scvi.model.SCANVI.load_query_data(query, lvae)
qvae.train(max_epochs=40, plan_kwargs={"weight_decay": 0.0}, enable_progress_bar=False)

soft = qvae.predict(soft=True)
query.obs["predicted_cell_type"] = soft.idxmax(axis=1).values
query.obs["prediction_certainty"] = soft.max(axis=1).values
query.obsm["X_scANVI"] = qvae.get_latent_representation()

# --- check 1: against planted labels ---------------------------------------
# mast cells are not in the reference, so they cannot be labelled correctly;
# accuracy is computed on the cell types the reference knows
known = query.obs["true_cell_type"].astype(str) != "Mast cell"
acc = (query.obs.loc[known, "predicted_cell_type"] == query.obs.loc[known, "true_cell_type"].astype(str)).mean()
confusion = pd.crosstab(query.obs["true_cell_type"], query.obs["predicted_cell_type"], normalize="index")
confusion.round(3).to_csv(RES / "label_transfer_confusion.csv")
per_type = pd.Series(np.diag(confusion.reindex(columns=confusion.index, fill_value=0)), index=confusion.index)
print(f"Query label-transfer accuracy: {acc:.3f}")
print("Per cell type recall:\n", per_type.round(3).to_string())
low = (query.obs["prediction_certainty"] < 0.7).mean()
print(f"Cells with certainty < 0.7: {low:.1%}")

# where did the unseen mast cells go, and did the model notice?
mast = query.obs[~known]
print(f"Unseen mast cells: {len(mast)}; assigned to:")
print(mast["predicted_cell_type"].value_counts(normalize=True).round(3).head(4).to_string())
print(f"Median certainty: mast cells {mast['prediction_certainty'].median():.2f} "
      f"vs known cell types {query.obs.loc[known, 'prediction_certainty'].median():.2f}")

# --- check 2: marker genes per predicted label ------------------------------
full = sc.read_h5ad(DATA / "tumour_cohort.h5ad")
full.obs["predicted_cell_type"] = pd.Categorical(query.obs["predicted_cell_type"].values)
sc.pp.normalize_total(full, target_sum=1e4)
sc.pp.log1p(full)
marker_panel = {
    "T": ["CD3E", "CD8A", "CD4", "FOXP3"], "NK": ["GNLY", "KLRD1"], "B/plasma": ["MS4A1", "JCHAIN"],
    "Myeloid": ["CD14", "S100A8", "CD68", "CD163", "CLEC9A"], "Tumour": ["EPCAM", "PAX8", "MUC16"],
    "Stroma": ["COL1A1", "PECAM1"], "Mast (not in reference)": ["TPSAB1", "CPA3", "KIT"],
}
sc.pl.dotplot(full, marker_panel, groupby="predicted_cell_type", standard_scale="var", show=False)
plt.savefig(FIG / "marker_genes_by_predicted_label.png", dpi=150, bbox_inches="tight")
plt.close("all")

# UMAP of the mapped cohort (uses the scANVI latent space)
sc.pp.neighbors(query, use_rep="X_scANVI", transformer="sklearn")
sc.tl.umap(query)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
sc.pl.umap(query, color="predicted_cell_type", ax=axes[0], show=False, title="Predicted cell type (scANVI)")
sc.pl.umap(query, color="site", ax=axes[1], show=False, title="Tumour site")
plt.savefig(FIG / "umap_tumour_cohort.png", dpi=150, bbox_inches="tight")
plt.close("all")

query.obs[["tumour_id", "site", "true_cell_type", "predicted_cell_type", "prediction_certainty"]].to_csv(
    RES / "cell_labels.csv")
pd.Series({"reference_accuracy": ref_acc, "query_accuracy_known_types": acc, "fraction_low_certainty": low,
           "mast_median_certainty": mast["prediction_certainty"].median(),
           "known_median_certainty": query.obs.loc[known, "prediction_certainty"].median()}).to_csv(
    RES / "label_transfer_summary.csv", header=["value"])
print("Saved labels to", RES / "cell_labels.csv")
