# p53abn-immune-landscape

Mapping the immune cells of p53-abnormal gynaecological tumours with scANVI, splitting tumours into immune-hot and immune-cold, and testing whether immune status is linked to the mutational processes in the tumour.

## How this project was made

I made this project with the help of Claude, an AI assistant from Anthropic. I chose the question. Claude designed the analysis, wrote the code and the tests, and wrote the first version of this README. I read the results and figures, checked whether they made biological sense, and asked for changes when something looked wrong. When this README says "I", it means this shared work, but the code and most of the analysis choices are Claude's.

## Why I chose this project

p53-abnormal (p53abn) tumours are the most aggressive group in endometrial cancer, and they also occur in high-grade serous ovarian cancer and in HPV-negative vulvar cancer. They are usually seen as immune-cold, but that is not true for all of them. In p53abn endometrial cancer, about half of the tumours turned out to be rich in tumour-infiltrating lymphocytes, and those patients lived longer [1]. In vulvar cancer, tumours with abnormal p53 were mostly cold, but high numbers of helper T cells were linked to better outcome whatever the p53 or HPV status [2], and monocytes in the tumour epithelium predicted survival on their own, separately from T cells [3].

So the immune microenvironment, and not only the p53 status, seems to tell patients apart. Two questions interest me:

1. How well can we describe the immune cells of a tumour from single-cell RNA-seq, and where does automatic annotation go wrong?
2. Is immune status connected to what has happened to the tumour's DNA? In p53abn endometrial cancer, TIL status was **not** linked to the HRD copy-number signature [1], which means immunotherapy and PARP inhibitors would target different patients. I wanted a pipeline that can test this kind of question honestly with a small cohort.

In my MSc thesis I mapped about 300,000 plant cells to reference atlases with scVI/scANVI, and at the Hubrecht Institute I work with mutational signatures in cancer genomes. This project brings the two together for a cancer-immunology question.

## What the pipeline does

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `01_simulate_data.py` | Simulates a labelled reference atlas (12 cell types) and 30 p53abn tumours: 12 endometrial, 10 ovarian, 8 vulvar. Each tumour gets single-cell RNA-seq and a 96-channel SBS mutation catalogue built from COSMIC v3.4 signatures. |
| 2 | `02_map_cells_scanvi.py` | Trains scVI and scANVI on the reference, maps the tumour cells onto it (query mapping, the reference model is not retrained), transfers labels and keeps the prediction certainty. |
| 3 | `03_immune_status.py` | Checks the labels with marker genes, then builds an immune profile per tumour (T/NK, CD8, helper T, Treg, monocyte, macrophage and B/plasma fractions, plus an IFN/PD-L1 programme in tumour cells) and calls hot or cold with a mixture model, as in [1]. |
| 4 | `04_signatures_vs_immune.py` | Refits COSMIC signatures (SBS1, SBS5, SBS3 = HRD, SBS2 + SBS13 = APOBEC, SBS18 as a decoy) with non-negative least squares and tests hot vs cold for each signature. |

Everything the analysis should find is planted in step 1 and saved in `data/simulated/truth_*.csv`, so each step can be checked against a known answer. I always test a method on simulated data first, before I trust it on real patients.

The planted biology follows the papers: vulvar p53abn tumours are mostly cold (6 of 8), about half of the endometrial and ovarian tumours are hot, and monocyte and macrophage infiltration varies independently of T cells. The mutation data come in two versions:

- **Scenario A:** HRD (SBS3) is present in some tumours but is not linked to immune status, which is what [1] found.
- **Scenario B (positive control):** APOBEC signatures are higher in hot tumours. With 30 tumours, a test that finds nothing only means something if it would have found a real effect. Scenario B checks that.

## Results

**Cell labels.** scANVI labelled 99.4% of cells correctly for the 12 cell types in the reference. Most errors were between close relatives: 2% of regulatory T cells were called helper T cells, and 2% of fibroblasts were called endothelial cells.

**The tumours contain a cell type the reference does not have.** I added mast cells to the tumours on purpose and left them out of the reference. scANVI cannot say "I don't know": it put every mast cell into another class, mostly monocytes, dendritic cells and macrophages, with a median certainty of 0.93. So the certainty score did not warn me. A simple marker-gene rule (at least 3 of TPSAB1, TPSB2, CPA3, KIT, MS4A2, HDC detected) found 82% of them with 84% precision. I learned the same lesson in my thesis: a model can be confident and still wrong, and marker genes are the check that catches it.

**Hot and cold tumours.** The estimated T/NK fraction per tumour matched the planted one closely (Spearman rho 0.98). The mixture model called 28 of 30 tumours correctly. The two it missed had T/NK fractions close to the boundary (0.17 and 0.19). Both were outliers among the "cold" tumours: their tumour cells had a high interferon/PD-L1 programme (CD274, IDO1, CXCL9, CXCL10, STAT1). Combining the cell counts with the tumour cells' own response would have caught them. Lymphoid and myeloid infiltration were not correlated (rho -0.28, p = 0.13), so the monocyte axis described in [3] stays visible as a separate dimension.

![Composition per tumour](results/figures/composition_per_tumour.png)

**Signatures.** The refit recovered the planted exposures well (Spearman rho 0.92 to 1.00), and the decoy SBS18 stayed near zero (mean 0.002).

| Scenario | Signature | Median hot | Median cold | q (BH) |
| --- | --- | --- | --- | --- |
| A (no link planted) | HRD (SBS3) | 0.35 | 0.05 | 0.14 |
| A | APOBEC | 0.10 | 0.08 | 0.14 |
| B (APOBEC linked) | HRD (SBS3) | 0.04 | 0.08 | 0.07 |
| B | APOBEC | 0.42 | 0.11 | 0.0001 |

In scenario A nothing passed the significance threshold, but the HRD medians still look very different (0.35 vs 0.05). That came from chance: HRD was given at random to 40% of tumours, and with only 30 tumours a random imbalance can look large. In scenario B the planted APOBEC effect was found clearly, even though two tumours had the wrong immune status.

One thing surprised me. In scenario B, SBS5 also came out significant (q = 0.015), although I never linked it to immunity. Signature exposures are relative: they add up to 1. When APOBEC goes up in hot tumours, the share of every other signature has to go down. On real data I would test absolute mutation counts per signature, or log-ratios, next to the relative exposures.

![Signatures by immune status](results/figures/signatures_by_immune_status.png)

## Limitations

- The data are simulated. Real tumours have more cell states, doublets and ambient RNA, and immune status is a continuum rather than two groups.
- Single-cell RNA-seq loses where the cells are. The papers above separate intraepithelial from stromal immune cells, and that difference matters for prognosis. Spatial transcriptomics or multiplex imaging would add it.
- A reference atlas only knows the cell states it contains. Exhausted or tissue-resident T cell states need a tumour-specific reference.
- Refitting 30 tumours to known signatures cannot discover new ones.

## Next step

Run the same pipeline on public single-cell data from p53abn endometrial or high-grade serous ovarian tumours, with a pan-cancer immune reference atlas, and add spatial data to separate epithelial from stromal infiltration.

## How to run

```bash
pip install -r requirements.txt
./run_all.sh      # about 10 minutes on a laptop CPU, no GPU needed
```

The simulated `.h5ad` files are not stored in the repository; step 1 regenerates them (seed 2026).

## References

1. Martin SD, Thornton S, Chow C, et al. Activated immune infiltrates expand opportunities for targeted therapy in p53-abnormal endometrial carcinoma. *J Pathol* 2025;266(3):292-305.
2. Kortekaas KE, Santegoets SJ, Abdulrahman Z, et al. High numbers of activated helper T cells are associated with better clinical outcome in early stage vulvar cancer, irrespective of HPV or p53 status. *J Immunother Cancer* 2019;7:236.
3. Abdulrahman Z, Kortekaas KE, Welters MJP, van Poelgeest MIE, van der Burg SH. Monocyte infiltration is an independent positive prognostic biomarker in vulvar squamous cell carcinoma. *Cancer Immunol Immunother* 2024;73(9):166.
4. Alexandrov LB, et al. The repertoire of mutational signatures in human cancer. *Nature* 2020;578:94-101. COSMIC SBS signatures v3.4.
5. Xu C, Lopez R, Mehlman E, Regier J, Jordan MI, Yosef N. Probabilistic harmonization and annotation of single-cell transcriptomics data with deep generative models. *Mol Syst Biol* 2021;17:e9620.

## Author

Nargess Sarmadfar, [github.com/nsarmadfar](https://github.com/nsarmadfar)
