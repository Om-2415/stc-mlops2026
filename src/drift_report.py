"""Evidently data-drift report: training data (reference) vs a 1,000-row production window.

usage: python src/drift_report.py                 # drifted window (torque +15%, temperatures +3 K)
       python src/drift_report.py --window normal # the unchanged window, for comparison
writes reports/drift/evidently_<window>.html   (open it in a browser)
       reports/drift/drift_<window>.json        (per-feature score, Evidently verdict, PSI)
       reports/drift/drift_<window>.png         (drift score per feature + torque / air temperature histograms)
"""
import argparse
import json
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.drift import REPORTS, TORQUE, evidently_drift, load_window, reference  # noqa: E402

warnings.filterwarnings("ignore")


def plot(ref, cur, table, window, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = table.iloc[::-1]
    colors = ["#d62728" if d else "#2ca02c" for d in t["drifted"]]
    ax[0].barh(t["feature"], t["score"], color=colors)
    ax[0].axvline(0.1, ls="--", c="k", lw=1)
    ax[0].set_title(f"Evidently drift score per feature ({window})\nred = drift detected, dashed = threshold 0.1")
    ax[0].set_xlabel("Wasserstein (normed) / Jensen-Shannon distance")
    for a, col in zip(ax[1:], [TORQUE, "Air temperature [K]"]):
        a.hist(ref[col], bins=40, density=True, alpha=0.5, label="training (reference)")
        a.hist(cur[col], bins=40, density=True, alpha=0.5, label=f"{window} window")
        a.set_title(col)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(window: str = "drifted") -> dict:
    ref, cur = reference(), load_window(window)
    snap, table, n_drifted, ev_psi = evidently_drift(ref, cur)
    REPORTS.mkdir(parents=True, exist_ok=True)
    html = REPORTS / f"evidently_{window}.html"
    snap.save_html(str(html))
    plot(ref, cur, table, window, REPORTS / f"drift_{window}.png")
    result = {"window": window, "reference_rows": len(ref), "current_rows": len(cur),
              "drifted_features": n_drifted, "evidently_psi_torque": round(ev_psi, 4),
              "features": table.to_dict(orient="records")}
    (REPORTS / f"drift_{window}.json").write_text(json.dumps(result, indent=2))
    print(f"Evidently data drift: training ({len(ref)} rows) vs {window} window ({len(cur)} rows)")
    print(table.to_string(index=False))
    print(f"drifted features: {n_drifted} of {len(table)}   PSI(torque): {ev_psi:.3f} (Evidently)")
    print(f"report: {html.relative_to(ROOT)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="drifted", choices=["normal", "drifted"])
    main(ap.parse_args().window)
