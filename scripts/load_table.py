"""Summarise the Locust CSVs (loadtest/results/u<users>_stats.csv) into one table.

usage: python scripts/load_table.py      # prints a Markdown table and writes loadtest/results/summary.md
"""
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "loadtest" / "results"


def row(users: int) -> list[str] | None:
    path = RES / f"u{users}_stats.csv"
    if not path.exists():
        return None
    agg = next(r for r in csv.DictReader(path.open()) if r["Name"] == "Aggregated")
    n, fails = int(agg["Request Count"]), int(agg["Failure Count"])
    return [str(users), f"{n:,}", f"{float(agg['Requests/s']):.1f}", agg["50%"], agg["95%"], agg["99%"],
            f"{float(agg['Average Response Time']):.0f}", f"{fails / n:.2%}" if n else "n/a"]


def main():
    head = ["Users", "Requests", "Req/s", "Median ms", "p95 ms", "p99 ms", "Mean ms", "Error rate"]
    rows = [r for u in (10, 50, 100) if (r := row(u))]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    text = "\n".join(lines)
    (RES / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
