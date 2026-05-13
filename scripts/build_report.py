from __future__ import annotations

import csv
import json
import subprocess
import sys
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_policy.estimators import adjusted_treatment_effect, difference_in_means, mean, standardized_mean_difference


DATA_URL = "https://raw.githubusercontent.com/robjellis/lalonde/master/lalonde_data.csv"
DATA_PATH = ROOT / "data" / "raw" / "lalonde_data.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "report_metrics.json"
DOCS_PATH = ROOT / "docs" / "index.html"
COVARIATES = ["age", "educ", "black", "hispan", "married", "nodegree", "re74", "re75"]


def download_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        try:
            urlretrieve(DATA_URL, DATA_PATH)
        except URLError:
            subprocess.run(["curl", "-L", "--fail", DATA_URL, "-o", str(DATA_PATH)], check=True)


def load_records() -> list[dict[str, float]]:
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append({key: float(value) for key, value in row.items() if key != "ID"})
        return rows


def html_table(records: list[dict[str, object]]) -> str:
    keys = list(records[0])
    header = "".join(f"<th>{escape(key)}</th>" for key in keys)
    body = []
    for record in records:
        body.append("<tr>" + "".join(f"<td>{escape(str(record[key]))}</td>" for key in keys) + "</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(records: list[dict[str, float]]) -> None:
    treatment = [int(record["treat"]) for record in records]
    outcomes = [record["re78"] for record in records]
    naive = difference_in_means(outcomes, treatment)
    adjusted = adjusted_treatment_effect(records, COVARIATES)
    balance = [
        {"covariate": name, "smd": round(standardized_mean_difference([record[name] for record in records], treatment), 3)}
        for name in COVARIATES
    ]
    metrics = {
        "dataset_url": DATA_URL,
        "rows": len(records),
        "treated_rows": sum(treatment),
        "control_rows": len(treatment) - sum(treatment),
        "mean_outcome_treated": round(mean([record["re78"] for record in records if record["treat"] == 1]), 2),
        "mean_outcome_control": round(mean([record["re78"] for record in records if record["treat"] == 0]), 2),
        "naive_ate": round(naive, 2),
        "adjusted_ols_treatment_effect": round(adjusted, 2),
        "balance": balance,
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Causal ML Policy Simulator</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; margin: 0; background: #f8fafc; color: #172033; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 48px 20px; }}
    h1 {{ font-size: 42px; margin-bottom: 8px; }}
    .lede {{ color: #405066; font-size: 18px; line-height: 1.55; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 28px 0; }}
    .metric {{ background: white; border: 1px solid #dfe6ef; border-radius: 8px; padding: 18px; }}
    .metric strong {{ display: block; font-size: 26px; color: #b45309; }}
    table {{ width: 100%; border-collapse: collapse; background: white; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e6ebf2; text-align: left; }}
    th {{ background: #fff7ed; }}
  </style>
</head>
<body>
<main>
  <h1>Causal ML Policy Simulator</h1>
  <p class="lede">A treatment-effect audit on the Lalonde job-training dataset. The report separates naive association from covariate-adjusted estimation and exposes balance issues before policy simulation.</p>
  <section class="grid">
    <div class="metric"><span>Rows</span><strong>{metrics["rows"]}</strong></div>
    <div class="metric"><span>Treated</span><strong>{metrics["treated_rows"]}</strong></div>
    <div class="metric"><span>Naive ATE</span><strong>{metrics["naive_ate"]}</strong></div>
    <div class="metric"><span>Adjusted effect</span><strong>{metrics["adjusted_ols_treatment_effect"]}</strong></div>
  </section>
  <h2>Covariate Balance</h2>
  {html_table(balance)}
  <h2>Interpretation</h2>
  <p>The adjusted treatment coefficient is the estimated earnings change after controlling for observed pre-treatment covariates. The next version should add propensity scores, doubly robust estimation, and sensitivity analysis.</p>
</main>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    download_dataset()
    write_report(load_records())
    print(f"Wrote {DOCS_PATH}")


if __name__ == "__main__":
    main()
