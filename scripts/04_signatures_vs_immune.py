"""
Step 4: mutational signatures and their link with immune status.

  - Fit COSMIC SBS signatures to each tumour's 96-channel catalogue with
    non-negative least squares (refitting, not de novo extraction: 30 tumours
    are too few to discover new signatures).
  - I fit one signature that was never planted (SBS18, oxidative damage) as a
    decoy. It should come out close to zero.
  - Check the fitted exposures against the planted ones.
  - Test whether HRD (SBS3) or APOBEC (SBS2 + SBS13) differ between hot and cold
    tumours, in two scenarios:
      A: no link planted (what Martin et al. 2025 report for HRD in p53abn EC)
      B: APOBEC higher in hot tumours (positive control)
    With 30 tumours, a test that finds nothing is only useful if it would have
    found a real effect, which is what scenario B checks.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "simulated"
RES = ROOT / "results"
FIG = RES / "figures"

cosmic = pd.read_csv(ROOT / "data" / "reference" / "COSMIC_v3.4_SBS_GRCh37.txt", sep="\t", index_col=0)
FIT = ["SBS1", "SBS5", "SBS3", "SBS2", "SBS13", "SBS18"]   # SBS18 = decoy
S = cosmic[FIT].values
prof = pd.read_csv(RES / "tumour_immune_profile.csv", index_col="tumour_id")


def refit(catalogue):
    w, _ = nnls(S, catalogue.astype(float))
    recon = S @ w
    cos = recon @ catalogue / (np.linalg.norm(recon) * np.linalg.norm(catalogue))
    return w / w.sum(), cos


lines, all_tests = [], []
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for row, scenario in enumerate(["A", "B"]):
    cat = pd.read_csv(DATA / f"mutation_catalogues_scenario{scenario}.csv", index_col=0)
    truth = pd.read_csv(DATA / f"truth_exposures_scenario{scenario}.csv", index_col="tumour_id")
    fits, cosines = {}, {}
    for t in cat.columns:
        fits[t], cosines[t] = refit(cat[t].values)
    expo = pd.DataFrame(fits, index=FIT).T
    expo["APOBEC"] = expo["SBS2"] + expo["SBS13"]
    truth["APOBEC"] = truth["SBS2"] + truth["SBS13"]
    expo.to_csv(RES / f"signature_exposures_scenario{scenario}.csv")

    # accuracy of the refit
    acc = {}
    for sig in ["SBS1", "SBS5", "SBS3", "APOBEC"]:
        acc[sig] = (np.abs(expo.loc[truth.index, sig] - truth[sig]).mean(),
                    spearmanr(expo.loc[truth.index, sig], truth[sig])[0])
    lines.append(f"Scenario {scenario}: median reconstruction cosine {np.median(list(cosines.values())):.3f}; "
                 f"decoy SBS18 mean exposure {expo['SBS18'].mean():.3f}")
    for sig, (mae, rho) in acc.items():
        lines.append(f"  {sig}: mean absolute error {mae:.3f}, Spearman rho vs planted {rho:.2f}")

    # association with immune status (estimated in step 3, not the planted one)
    d = expo.join(prof[["immune_status", "T_NK_fraction"]])
    tests = []
    for sig in ["SBS1", "SBS5", "SBS3", "APOBEC"]:
        hot, cold = d.loc[d.immune_status == "hot", sig], d.loc[d.immune_status == "cold", sig]
        p = mannwhitneyu(hot, cold).pvalue
        rho, prho = spearmanr(d[sig], d["T_NK_fraction"])
        tests.append(dict(scenario=scenario, signature=sig, median_hot=hot.median(), median_cold=cold.median(),
                          p_mannwhitney=p, spearman_rho_T=rho, p_spearman=prho))
    tests = pd.DataFrame(tests)
    tests["q_BH"] = multipletests(tests["p_mannwhitney"], method="fdr_bh")[1]
    all_tests.append(tests)

    for col, sig in enumerate(["SBS3", "APOBEC"]):
        ax = axes[row, col]
        data = [d.loc[d.immune_status == s, sig] for s in ["cold", "hot"]]
        ax.boxplot(data, tick_labels=["cold", "hot"])
        for i, vals in enumerate(data):
            ax.scatter(np.random.default_rng(0).normal(i + 1, 0.05, len(vals)), vals, s=14, alpha=0.7)
        q = tests.set_index("signature").loc[sig, "q_BH"]
        name = "HRD (SBS3)" if sig == "SBS3" else "APOBEC (SBS2+13)"
        ax.set_title(f"Scenario {scenario}: {name}\nq = {q:.2g}")
        ax.set_ylabel("Relative exposure")
plt.tight_layout()
plt.savefig(FIG / "signatures_by_immune_status.png", dpi=150, bbox_inches="tight")
plt.close()

tests = pd.concat(all_tests)
tests.to_csv(RES / "signature_immune_tests.csv", index=False)
print("\n".join(lines))
print(tests.round(4).to_string(index=False))
