"""
Step 1: simulate the data.

I simulate two things:
  1. A single-cell reference atlas with 12 labelled cell types (immune, tumour and stroma).
  2. A cohort of 30 p53-abnormal gynaecological tumours (endometrial, high-grade
     serous ovarian and HPV-negative vulvar). For each tumour I simulate
     - single-cell RNA-seq of the tumour and its immune infiltrate, and
     - a 96-channel SBS mutation catalogue built from COSMIC signatures.

Everything that the later steps should find is "planted" here and saved in
data/simulated/truth_*.csv, so every step can be checked against a known answer.

The planted biology follows published observations:
  - HPV-negative p53abn vulvar tumours are mostly immune-cold (Kortekaas et al. 2019, JITC).
  - Roughly half of p53abn endometrial tumours are TIL-rich (Martin et al. 2025, J Pathol).
  - Monocyte infiltration varies between tumours independently of T cells
    (Abdulrahman, Kortekaas et al. 2024, Cancer Immunol Immunother).
  - Scenario A: HRD (SBS3) exposure is independent of immune status, as Martin et al.
    found for copy-number HRD in p53abn endometrial cancer.
  - Scenario B (positive control): APOBEC exposure (SBS2/SBS13) is higher in hot
    tumours. This checks that the method can find a link when one is really there.
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "simulated"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

# ---------------------------------------------------------------------------
# Genes: real marker genes for each cell type, plus background genes
# ---------------------------------------------------------------------------
MARKERS = {
    "CD8 T cell": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMB", "GZMK", "PRF1", "NKG7"],
    "CD4 helper T cell": ["CD3D", "CD3E", "CD4", "IL7R", "CD40LG", "TCF7", "CCR7"],
    "Regulatory T cell": ["CD3D", "CD4", "FOXP3", "IL2RA", "CTLA4", "IKZF2"],
    "NK cell": ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "FCGR3A"],
    "B cell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1"],
    "Plasma cell": ["JCHAIN", "MZB1", "IGHG1", "SDC1", "XBP1"],
    "Classical monocyte": ["CD14", "LYZ", "S100A8", "S100A9", "VCAN", "FCN1"],
    "Macrophage": ["CD68", "CD163", "C1QA", "C1QB", "APOE", "MRC1"],
    "Dendritic cell": ["CLEC9A", "XCR1", "CD1C", "FCER1A", "HLA-DQA1"],
    "Tumour epithelial": ["EPCAM", "KRT8", "KRT18", "KRT7", "MUC16", "PAX8", "CDKN2A", "MKI67"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "FAP"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "PLVAP", "KDR"],
    # mast cells are in the tumours but NOT in the reference atlas (an "unseen" cell type)
    "Mast cell": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC"],
}
# Interferon / checkpoint genes that go up in T cells and tumour cells of hot tumours
IFN_GENES = ["CD274", "IDO1", "CXCL9", "CXCL10", "STAT1", "HLA-A", "HLA-B", "B2M", "PDCD1", "LAG3", "HAVCR2", "TIGIT"]
CELL_TYPES = list(MARKERS)
marker_genes = sorted({g for gs in MARKERS.values() for g in gs} | set(IFN_GENES))
N_BACKGROUND = 1500
genes = marker_genes + [f"GENE{i:04d}" for i in range(N_BACKGROUND)]
G = len(genes)
gidx = {g: i for i, g in enumerate(genes)}

# Expression is built in layers, so related cell types look alike
# (CD4 T vs Treg, CD8 T vs NK, monocyte vs macrophage), as in real data:
#   baseline (all cells) -> lineage programme -> small cell-type differences + markers
LINEAGE = {
    "CD8 T cell": "lymphoid", "CD4 helper T cell": "lymphoid", "Regulatory T cell": "lymphoid",
    "NK cell": "lymphoid", "B cell": "B", "Plasma cell": "B",
    "Classical monocyte": "myeloid", "Macrophage": "myeloid", "Dendritic cell": "myeloid",
    "Tumour epithelial": "epithelial", "Fibroblast": "stroma", "Endothelial": "stroma",
    "Mast cell": "myeloid",
}
baseline = rng.lognormal(mean=-1.6, sigma=1.2, size=G)
lineage_prog = {lin: baseline * rng.lognormal(0, 0.4, size=G) for lin in set(LINEAGE.values())}
programmes = {}
all_markers = {g for gs in MARKERS.values() for g in gs}
for ct in CELL_TYPES:
    prog = lineage_prog[LINEAGE[ct]] * rng.lognormal(0, 0.07, size=G)
    # marker genes of other cell types stay low (some background from ambient RNA)
    for g in all_markers - set(MARKERS[ct]):
        prog[gidx[g]] = rng.uniform(0.01, 0.08)
    for g in MARKERS[ct]:
        # markers are only a few-fold up, and shared markers (CD3D, NKG7) stay shared
        prog[gidx[g]] = rng.uniform(0.05, 0.3) * rng.uniform(2.5, 6) + rng.uniform(0.3, 1.0)
    programmes[ct] = prog
ifn_idx = [gidx[g] for g in IFN_GENES]


def sample_cells(cell_types, batch_scale, ifn_level=0.0):
    """Negative binomial counts for a list of cell type labels."""
    n = len(cell_types)
    mu = np.vstack([programmes[ct] for ct in cell_types]) * batch_scale
    if ifn_level > 0:
        boost = np.ones(G)
        boost[ifn_idx] = 1 + 4 * ifn_level
        hit = np.isin(cell_types, ["CD8 T cell", "Tumour epithelial", "Macrophage"])
        mu[hit] *= boost
    libsize = rng.lognormal(np.log(1.0), 0.4, size=(n, 1))
    mu = mu * libsize
    theta = 5.0  # NB dispersion
    p = theta / (theta + mu)
    counts = rng.negative_binomial(theta, p)
    return sp.csr_matrix(counts.astype(np.float32))


# ---------------------------------------------------------------------------
# 1. Reference atlas (one technology/batch)
# ---------------------------------------------------------------------------
REF_TYPES = [ct for ct in CELL_TYPES if ct != "Mast cell"]
ref_sizes = {ct: 1200 for ct in REF_TYPES}
ref_labels = np.concatenate([[ct] * n for ct, n in ref_sizes.items()])
ref_batch = np.ones(G)
ref = ad.AnnData(sample_cells(ref_labels, ref_batch))
ref.var_names = genes
ref.obs_names = [f"ref_{i}" for i in range(ref.n_obs)]
ref.obs["cell_type"] = pd.Categorical(ref_labels)
ref.obs["batch"] = "reference"
ref.write_h5ad(OUT / "reference_atlas.h5ad")
print(f"Reference atlas: {ref.n_obs} cells x {ref.n_vars} genes")

# ---------------------------------------------------------------------------
# 2. Tumour cohort
# ---------------------------------------------------------------------------
# Query data come from another lab/protocol: gene-wise batch effect
query_batch = rng.lognormal(0, 0.5, size=G)

cohort = (
    [("EC", i) for i in range(12)]      # p53abn endometrial carcinoma
    + [("HGSOC", i) for i in range(10)]  # high-grade serous ovarian carcinoma
    + [("VSCC", i) for i in range(8)]    # HPV-negative p53abn vulvar SCC
)
# planted immune status: about half of EC and HGSOC hot, vulvar p53abn mostly cold
n_hot = {"EC": 6, "HGSOC": 5, "VSCC": 2}
n_site = {"EC": 12, "HGSOC": 10, "VSCC": 8}
hot_flags = {s: rng.permutation([True] * n_hot[s] + [False] * (n_site[s] - n_hot[s])) for s in n_site}

tumour_rows, cell_blocks = [], []
for k, (site, i) in enumerate(cohort):
    tid = f"{site}_{i + 1:02d}"
    hot = bool(hot_flags[site][i])
    # fraction of all cells that are T/NK cells
    # the ranges overlap a little, as real tumours form a continuum
    t_frac = rng.uniform(0.12, 0.35) if hot else rng.uniform(0.02, 0.14)
    # monocyte/macrophage infiltration varies independently of T cells
    myeloid_frac = rng.uniform(0.05, 0.20)
    b_frac = rng.uniform(0.04, 0.10) if hot else rng.uniform(0.0, 0.02)
    stroma_frac = rng.uniform(0.10, 0.20)
    tumour_frac = 1 - t_frac - myeloid_frac - b_frac - stroma_frac

    # split the T/NK compartment; hot tumours have more CD8 and activated cells
    t_split = rng.dirichlet([6, 4, 1.5, 1.5] if hot else [3, 5, 2, 1])
    my_split = rng.dirichlet([3, 4, 1])
    b_split = rng.dirichlet([3, 2])
    st_split = rng.dirichlet([3, 1])
    comp = {
        "CD8 T cell": t_frac * t_split[0],
        "CD4 helper T cell": t_frac * t_split[1],
        "Regulatory T cell": t_frac * t_split[2],
        "NK cell": t_frac * t_split[3],
        "Classical monocyte": myeloid_frac * my_split[0],
        "Macrophage": myeloid_frac * my_split[1],
        "Dendritic cell": myeloid_frac * my_split[2],
        "B cell": b_frac * b_split[0],
        "Plasma cell": b_frac * b_split[1],
        "Fibroblast": stroma_frac * st_split[0],
        "Endothelial": stroma_frac * st_split[1],
        "Tumour epithelial": tumour_frac,
        "Mast cell": rng.uniform(0.005, 0.03),
    }
    n_cells = int(rng.integers(900, 1500))
    probs = np.array([comp[ct] for ct in CELL_TYPES])
    counts_per_type = rng.multinomial(n_cells, probs / probs.sum())
    labels = np.concatenate([[ct] * c for ct, c in zip(CELL_TYPES, counts_per_type)])
    X = sample_cells(labels, query_batch, ifn_level=1.0 if hot else 0.1)
    block = ad.AnnData(X)
    block.var_names = genes
    block.obs_names = [f"{tid}_{j}" for j in range(block.n_obs)]
    block.obs["tumour_id"] = tid
    block.obs["site"] = site
    block.obs["true_cell_type"] = labels
    cell_blocks.append(block)
    tumour_rows.append(dict(tumour_id=tid, site=site, true_immune_status="hot" if hot else "cold",
                            true_T_NK_fraction=t_frac, true_myeloid_fraction=myeloid_frac,
                            n_cells=block.n_obs))

query = ad.concat(cell_blocks)
query.obs["batch"] = "tumour_cohort"
query.obs["true_cell_type"] = pd.Categorical(query.obs["true_cell_type"])
query.write_h5ad(OUT / "tumour_cohort.h5ad")
truth = pd.DataFrame(tumour_rows)
print(f"Tumour cohort: {len(truth)} tumours, {query.n_obs} cells")
print(truth.groupby(["site", "true_immune_status"]).size().unstack(fill_value=0))

# ---------------------------------------------------------------------------
# 3. Mutation catalogues from COSMIC signatures
# ---------------------------------------------------------------------------
cosmic = pd.read_csv(ROOT / "data" / "reference" / "COSMIC_v3.4_SBS_GRCh37.txt", sep="\t", index_col=0)
PLANTED = ["SBS1", "SBS5", "SBS3", "SBS2", "SBS13"]


def exposures(hot, scenario):
    """Relative contribution of each signature for one tumour."""
    w = {"SBS1": rng.uniform(0.10, 0.25), "SBS5": rng.uniform(0.20, 0.35)}
    # HRD: present in some p53abn tumours, independent of immune status (both scenarios)
    w["SBS3"] = rng.uniform(0.25, 0.45) if rng.random() < 0.4 else rng.uniform(0.0, 0.05)
    if scenario == "B" and hot:
        apobec = rng.uniform(0.25, 0.40)   # positive control: APOBEC higher in hot tumours
    else:
        apobec = rng.uniform(0.02, 0.12)
    w["SBS2"], w["SBS13"] = apobec * 0.55, apobec * 0.45
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


for scenario in ["A", "B"]:
    cats, expo_rows = {}, []
    for row in tumour_rows:
        e = exposures(row["true_immune_status"] == "hot", scenario)
        n_mut = int(rng.integers(3000, 12000))  # whole-genome scale burden
        profile = sum(e[s] * cosmic[s].values for s in PLANTED)
        cats[row["tumour_id"]] = rng.multinomial(n_mut, profile / profile.sum())
        expo_rows.append({"tumour_id": row["tumour_id"], **e})
    pd.DataFrame(cats, index=cosmic.index).to_csv(OUT / f"mutation_catalogues_scenario{scenario}.csv")
    pd.DataFrame(expo_rows).to_csv(OUT / f"truth_exposures_scenario{scenario}.csv", index=False)

truth.to_csv(OUT / "truth_tumours.csv", index=False)
print("Saved simulated data to", OUT)
