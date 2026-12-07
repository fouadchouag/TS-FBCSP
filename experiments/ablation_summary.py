"""Print a component ablation summary from saved LOSO CSV results.

This script does NOT rerun experiments; it summarises the contribution of
TS-FBCSP components using already-saved per-subject results.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load_mean(path):
    df = pd.read_csv(path)
    subs = df[~df["Subject"].isin(["Mean", "Std"])].drop_duplicates("Subject", keep="first")
    return subs["Accuracy"].mean() * 100, subs["Accuracy"].std() * 100, len(subs)

def row(label, path):
    m, s, n = load_mean(ROOT / path)
    return {"config": label, "mean_pct": m, "std_pct": s, "n": n}

def main():
    configs = [
        ("Full TS-FBCSP (EA + FB + OAS + Tangent Space + SVM)", "results/bciciv2a/loso/tsfbcsp_loso_bciciv2a.csv"),
        ("- Tangent space (FBCSP: EA + FB + log-variance + SVM)", "results/bciciv2a/loso/fbcsp_loso_bciciv2a.csv"),
        ("- Filter bank (CSP: EA + single band + CSP + SVM)", "results/bciciv2a/loso/csp_loso_bciciv2a.csv"),
        ("FB-RCSP-RA (EA + FB + RCSP + Riemannian alignment)", "results/bciciv2a/loso/fbrcspra_loso_bciciv2a.csv"),
        ("MDM (EA + Riemannian MDM, no tangent space SVM)", "results/bciciv2a/loso/mdm_loso_bciciv2a.csv"),
    ]
    rows = [row(label, p) for label, p in configs]
    full = rows[0]["mean_pct"]
    print("Component ablation (BCI IV-2a, LOSO, reference run)")
    print("-" * 90)
    for r in rows:
        delta = r["mean_pct"] - full
        print(f"{r['config']:<60} {r['mean_pct']:6.2f}% +/- {r['std_pct']:5.2f}%  delta={delta:+5.2f} pp  (n={r['n']})")
    print("\nNote: EA ablation is reported in the manuscript (Figure/Table: EA effect).")
    print("For a full EA on/off ablation, rerun with alignment disabled in the pipeline.")

if __name__ == "__main__":
    main()
