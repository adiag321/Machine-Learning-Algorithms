# -*- coding: utf-8 -*-
"""
report.py — Reporting and visualisation for the Drift Detector Pipeline.

Generates:
    1. Terminal summary (formatted table with colour-coded severity icons)
    2. Distribution comparison plots (matplotlib/seaborn, saved as PNG)
    3. HTML report (self-contained with embedded plots and summary table)
    4. CSV export (flat table of all feature drift scores)
    5. JSON export (nested dict with full metadata)
"""

import base64
import io
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

import drift_detector.config as config
from drift_detector.config import get_logger

log = get_logger(__name__)

# Severity colour mapping
SEVERITY_COLOURS = {
    "stable":   ("#2ecc71", "✅", "\033[92m"),   # green
    "warning":  ("#f39c12", "⚠️ ", "\033[93m"),  # yellow
    "critical": ("#e74c3c", "🔴", "\033[91m"),   # red
    "unknown":  ("#95a5a6", "❓", "\033[90m"),   # grey
}
RESET = "\033[0m"


# ─────────────────────────────────────────────
#  1. Terminal Summary
# ─────────────────────────────────────────────

def print_terminal_report(drift_summary: Dict[str, Any]) -> None:
    """
    Print a formatted, colour-coded drift report to the terminal.

    Args:
        drift_summary: Full drift summary dict from DriftPipeline.run().
    """
    meta = drift_summary["metadata"]
    features = drift_summary["features"]
    concept = drift_summary.get("concept_drift")
    multivariate = drift_summary["multivariate"]
    overall_sev = drift_summary["overall_severity"]

    _, icon, col = SEVERITY_COLOURS.get(overall_sev, SEVERITY_COLOURS["unknown"])

    # Header box
    width = 60
    border = "═" * width
    print(f"\n{col}╔{border}╗")
    print(f"║{'  DRIFT DETECTION REPORT':^{width}}║")
    print(f"╠{border}╣")
    print(f"║  Run time   : {meta['run_timestamp']:<{width - 15}}║")
    print(f"║  Reference  : {meta['reference_rows']:,} rows{'':<{width - 26}}║")
    print(f"║  Current    : {meta['current_rows']:,} rows{'':<{width - 26}}║")
    print(f"║  Features   : {meta['total_features']} analysed  |  "
          f"{multivariate['drifted_feature_count']} drifted{'':<{width - 43}}║")
    print(f"║  Overall    : {icon} {overall_sev.upper():<{width - 15}}║")
    print(f"╚{border}╝{RESET}\n")

    # Per-feature table
    col_w = [28, 10, 9, 9, 10]
    header = (
        f"{'Feature':<{col_w[0]}} {'KS p-val':>{col_w[1]}} "
        f"{'PSI':>{col_w[2]}} {'JS':>{col_w[3]}} {'Status':>{col_w[4]}}"
    )
    print(header)
    print("─" * sum(col_w + [4]))

    for feat_name, feat_data in features.items():
        sev = feat_data["overall_severity"]
        _, icon_f, col_f = SEVERITY_COLOURS.get(sev, SEVERITY_COLOURS["unknown"])

        ks_p   = feat_data.get("ks_test", {}).get("p_value", "—")
        psi    = feat_data.get("psi_test", {}).get("psi_score", "—")
        js     = feat_data.get("js_divergence", {}).get("js_score", "—")
        chi2_p = feat_data.get("chi2_test", {}).get("p_value", None)

        ks_str  = f"{ks_p:.4f}" if isinstance(ks_p, float) else (f"{chi2_p:.4f}" if chi2_p else "—")
        psi_str = f"{psi:.4f}"  if isinstance(psi, float)  else "—"
        js_str  = f"{js:.4f}"   if isinstance(js, float)   else "—"

        name_trunc = feat_name[:col_w[0] - 1] if len(feat_name) >= col_w[0] else feat_name

        print(
            f"{col_f}{name_trunc:<{col_w[0]}} {ks_str:>{col_w[1]}} "
            f"{psi_str:>{col_w[2]}} {js_str:>{col_w[3]}} "
            f"{icon_f} {sev.upper()}{RESET}"
        )

    # Multivariate score
    mv_pct = multivariate["drifted_feature_pct"] * 100
    mv_sev = multivariate["severity"]
    _, mv_icon, mv_col = SEVERITY_COLOURS.get(mv_sev, SEVERITY_COLOURS["unknown"])
    print(f"\n{mv_col}Multivariate Drift Score: {mv_pct:.1f}% features drifted "
          f"→ {mv_icon} {mv_sev.upper()}{RESET}")

    # Concept drift section
    if concept:
        cd_sev = concept.get("severity", "unknown")
        _, cd_icon, cd_col = SEVERITY_COLOURS.get(cd_sev, SEVERITY_COLOURS["unknown"])
        print(
            f"\n{cd_col}Concept Drift (DDM): "
            f"error_ref={concept.get('error_rate_ref', '?'):.3f}  "
            f"error_cur={concept.get('error_rate_cur', '?'):.3f}  "
            f"z={concept.get('z_score', '?'):.2f}σ  "
            f"→ {cd_icon} {cd_sev.upper()}{RESET}"
        )

    print()


# ─────────────────────────────────────────────
#  2. Distribution Plots
# ─────────────────────────────────────────────

def plot_distributions(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    drift_summary: Dict[str, Any],
    numeric_cols: List[str],
    categorical_cols: List[str],
    output_dir: str,
) -> List[str]:
    """
    Generate side-by-side distribution comparison plots for drifted features.

    Numeric features → overlapping histograms with KDE.
    Categorical features → grouped bar charts showing proportion shifts.

    Saves each plot as a PNG and returns file paths.

    Args:
        ref_df: Reference DataFrame.
        cur_df: Current DataFrame.
        drift_summary: Drift summary dict (used to prioritise drifted features).
        numeric_cols: List of numeric column names.
        categorical_cols: List of categorical column names.
        output_dir: Directory to save PNGs.

    Returns:
        List of absolute paths to saved plot files.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []

    # Sort features by JS score descending — plot most drifted first
    features = drift_summary["features"]
    sorted_feats = sorted(
        features.items(),
        key=lambda x: x[1].get("js_divergence", {}).get("js_score", 0.0),
        reverse=True,
    )

    n_plotted = 0
    for feat_name, feat_data in sorted_feats:
        if n_plotted >= config.MAX_PLOT_FEATURES:
            break
        if feat_name not in ref_df.columns or feat_name not in cur_df.columns:
            continue

        sev = feat_data.get("overall_severity", "stable")
        hex_col = SEVERITY_COLOURS.get(sev, ("#95a5a6",))[0]

        is_numeric = feat_name in numeric_cols
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        fig.patch.set_facecolor("#1a1a2e")

        for ax in axes:
            ax.set_facecolor("#16213e")
            ax.tick_params(colors="white")
            ax.title.set_color("white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

        ref_vals = ref_df[feat_name].dropna()
        cur_vals = cur_df[feat_name].dropna()

        if is_numeric:
            # Left: overlapping histograms
            axes[0].set_title(f"{feat_name} — Distribution Comparison", fontsize=11, pad=10)
            axes[0].hist(ref_vals.astype(float), bins=30, alpha=0.65,
                         color="#3498db", label="Reference", density=True)
            axes[0].hist(cur_vals.astype(float), bins=30, alpha=0.65,
                         color="#e74c3c", label="Current", density=True)
            try:
                sns.kdeplot(ref_vals.astype(float), ax=axes[0], color="#3498db",
                            linewidth=2, cut=0)
                sns.kdeplot(cur_vals.astype(float), ax=axes[0], color="#e74c3c",
                            linewidth=2, cut=0)
            except Exception:
                pass
            axes[0].legend(facecolor="#1a1a2e", labelcolor="white")
            axes[0].set_xlabel(feat_name)
            axes[0].set_ylabel("Density")

            # Right: Box plots for spread comparison
            axes[1].set_title(f"{feat_name} — Box Plot Comparison", fontsize=11, pad=10)
            bp = axes[1].boxplot(
                [ref_vals.astype(float).values, cur_vals.astype(float).values],
                labels=["Reference", "Current"],
                patch_artist=True,
                medianprops={"color": "white", "linewidth": 2},
            )
            bp["boxes"][0].set_facecolor("#3498db")
            bp["boxes"][1].set_facecolor("#e74c3c")
            for whisker in bp["whiskers"]:
                whisker.set_color("#aaa")
            for cap in bp["caps"]:
                cap.set_color("#aaa")
            axes[1].set_ylabel("Value")

        else:
            # Categorical: grouped bar chart — proportions
            all_cats = sorted(set(ref_vals.astype(str).unique()) |
                              set(cur_vals.astype(str).unique()))
            ref_pct = ref_vals.astype(str).value_counts(normalize=True).reindex(
                all_cats, fill_value=0)
            cur_pct = cur_vals.astype(str).value_counts(normalize=True).reindex(
                all_cats, fill_value=0)

            x = np.arange(len(all_cats))
            width = 0.38

            axes[0].set_title(f"{feat_name} — Proportion Comparison", fontsize=11, pad=10)
            axes[0].bar(x - width / 2, ref_pct.values, width, color="#3498db",
                        alpha=0.85, label="Reference")
            axes[0].bar(x + width / 2, cur_pct.values, width, color="#e74c3c",
                        alpha=0.85, label="Current")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(all_cats, rotation=30, ha="right", fontsize=8)
            axes[0].set_ylabel("Proportion")
            axes[0].legend(facecolor="#1a1a2e", labelcolor="white")

            # Right: proportion difference bar
            diff = cur_pct.values - ref_pct.values
            colours = ["#e74c3c" if d > 0 else "#2ecc71" for d in diff]
            axes[1].set_title(f"{feat_name} — Proportion Δ (Current − Reference)", fontsize=11)
            axes[1].bar(x, diff, color=colours, alpha=0.85)
            axes[1].axhline(0, color="white", linewidth=0.8, linestyle="--")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(all_cats, rotation=30, ha="right", fontsize=8)
            axes[1].set_ylabel("Proportion Δ")

        # Severity badge in title area
        badge_text = f"Severity: {sev.upper()}"
        fig.suptitle(badge_text, fontsize=13, color=hex_col, fontweight="bold", y=1.01)

        plt.tight_layout()
        fname = f"drift_{feat_name.replace(' ', '_').replace('/', '_')}.png"
        fpath = os.path.join(output_dir, fname)
        plt.savefig(fpath, bbox_inches="tight", dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved_paths.append(fpath)
        n_plotted += 1
        log.debug(f"Saved distribution plot: {fpath}")

    # Optionally: time-series drift trend plot
    if drift_summary.get("batch_trend"):
        trend_path = _plot_drift_trend(drift_summary["batch_trend"], output_dir)
        if trend_path:
            saved_paths.append(trend_path)

    log.info(f"Saved {len(saved_paths)} distribution plots to {output_dir}")
    return saved_paths


def _plot_drift_trend(batch_trend: List[Dict], output_dir: str) -> Optional[str]:
    """Plot drift score over time batches as a trend line."""
    if not batch_trend:
        return None

    batches = [b["batch"] for b in batch_trend]
    pcts    = [b["drifted_pct"] * 100 for b in batch_trend]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    ax.plot(batches, pcts, marker="o", color="#f39c12", linewidth=2.5, markersize=8)
    ax.fill_between(batches, pcts, alpha=0.2, color="#f39c12")
    ax.axhline(config.MULTIVARIATE_WARNING_PCT * 100, color="#f39c12",
               linestyle="--", linewidth=1, label="Warning threshold")
    ax.axhline(config.MULTIVARIATE_CRITICAL_PCT * 100, color="#e74c3c",
               linestyle="--", linewidth=1, label="Critical threshold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("% Features Drifted")
    ax.set_title("Drift Trend Over Time Batches", fontsize=13)
    ax.legend(facecolor="#1a1a2e", labelcolor="white")

    plt.tight_layout()
    fpath = os.path.join(output_dir, "drift_trend.png")
    plt.savefig(fpath, bbox_inches="tight", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    log.debug(f"Saved drift trend plot: {fpath}")
    return fpath


# ─────────────────────────────────────────────
#  3. HTML Report
# ─────────────────────────────────────────────

def _img_to_base64(img_path: str) -> str:
    """Encode an image file to base64 for embedding in HTML."""
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def save_html_report(
    drift_summary: Dict[str, Any],
    plot_paths: List[str],
    output_dir: str,
) -> str:
    """
    Generate a self-contained HTML report with embedded plots.

    Args:
        drift_summary: Full drift summary dict from DriftPipeline.run().
        plot_paths: List of PNG file paths to embed.
        output_dir: Directory to write the HTML file.

    Returns:
        Absolute path to the saved HTML file.
    """
    os.makedirs(output_dir, exist_ok=True)
    meta       = drift_summary["metadata"]
    features   = drift_summary["features"]
    concept    = drift_summary.get("concept_drift")
    multivar   = drift_summary["multivariate"]
    overall    = drift_summary["overall_severity"]

    hex_col, icon, _ = SEVERITY_COLOURS.get(overall, SEVERITY_COLOURS["unknown"])

    # Build feature rows HTML
    rows_html = ""
    for feat, data in features.items():
        sev   = data.get("overall_severity", "unknown")
        fhex, ficon, _ = SEVERITY_COLOURS.get(sev, SEVERITY_COLOURS["unknown"])
        ks_p  = data.get("ks_test",    {}).get("p_value",  "—")
        chi2p = data.get("chi2_test",  {}).get("p_value",  "—")
        psi   = data.get("psi_test",   {}).get("psi_score","—")
        js    = data.get("js_divergence",{}).get("js_score","—")

        ks_str  = f"{ks_p:.4f}" if isinstance(ks_p, float) else (
                   f"{chi2p:.4f}" if isinstance(chi2p, float) else "—")
        psi_str = f"{psi:.4f}" if isinstance(psi, float) else "—"
        js_str  = f"{js:.4f}"  if isinstance(js, float)  else "—"

        rows_html += f"""
        <tr>
          <td>{feat}</td>
          <td>{ks_str}</td>
          <td>{psi_str}</td>
          <td>{js_str}</td>
          <td style="color:{fhex};font-weight:bold">{ficon} {sev.upper()}</td>
        </tr>"""

    # Embed plots as base64
    plots_html = ""
    for p in plot_paths:
        if os.path.exists(p):
            b64 = _img_to_base64(p)
            fname = os.path.basename(p)
            plots_html += f"""
            <div class="plot-card">
              <p class="plot-title">{fname.replace('.png','').replace('_',' ').title()}</p>
              <img src="data:image/png;base64,{b64}" alt="{fname}"/>
            </div>"""

    # Concept drift section
    concept_html = ""
    if concept:
        cd_sev = concept.get("severity", "unknown")
        cd_hex, cd_icon, _ = SEVERITY_COLOURS.get(cd_sev, SEVERITY_COLOURS["unknown"])
        concept_html = f"""
        <div class="section">
          <h2>Concept Drift (DDM)</h2>
          <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Error Rate (Reference)</td><td>{concept.get('error_rate_ref','?'):.4f}</td></tr>
            <tr><td>Error Rate (Current)</td><td>{concept.get('error_rate_cur','?'):.4f}</td></tr>
            <tr><td>Error Delta</td><td>{concept.get('error_delta','?'):.4f}</td></tr>
            <tr><td>Z-Score</td><td>{concept.get('z_score','?'):.2f}σ</td></tr>
            <tr><td>Severity</td>
                <td style="color:{cd_hex};font-weight:bold">{cd_icon} {cd_sev.upper()}</td></tr>
          </table>
          <p class="interp">{concept.get('interpretation','')}</p>
        </div>"""

    mv_pct = multivar["drifted_feature_pct"] * 100
    mv_hex, mv_icon, _ = SEVERITY_COLOURS.get(multivar["severity"], SEVERITY_COLOURS["unknown"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Drift Detection Report — {meta['run_timestamp']}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Segoe UI', Arial, sans-serif;
      background: #0f0f1a;
      color: #e0e0e0;
      padding: 2rem;
      line-height: 1.6;
    }}
    h1 {{ font-size: 1.8rem; color: #fff; margin-bottom: .25rem; }}
    h2 {{ font-size: 1.2rem; color: #aaa; margin: 1.5rem 0 .75rem; border-bottom: 1px solid #333; padding-bottom: .4rem; }}
    .badge {{
      display: inline-block;
      padding: .3rem 1rem;
      border-radius: 99px;
      font-weight: bold;
      font-size: 1rem;
      color: #fff;
      background: {hex_col};
      margin: .5rem 0 1rem;
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin: 1rem 0 2rem;
    }}
    .meta-card {{
      background: #1a1a2e;
      border: 1px solid #2a2a4a;
      border-radius: 8px;
      padding: 1rem;
    }}
    .meta-card .label {{ font-size: .75rem; color: #888; text-transform: uppercase; letter-spacing: .05em; }}
    .meta-card .value {{ font-size: 1.4rem; font-weight: bold; color: #fff; }}
    .section {{ margin: 2rem 0; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #1a1a2e;
      border-radius: 8px;
      overflow: hidden;
    }}
    th {{
      background: #2a2a4a;
      padding: .75rem 1rem;
      text-align: left;
      font-size: .85rem;
      color: #aaa;
      text-transform: uppercase;
      letter-spacing: .05em;
    }}
    td {{
      padding: .65rem 1rem;
      border-bottom: 1px solid #222;
      font-size: .9rem;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #16213e; }}
    .plots-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
      gap: 1.5rem;
      margin-top: 1rem;
    }}
    .plot-card {{
      background: #1a1a2e;
      border: 1px solid #2a2a4a;
      border-radius: 8px;
      padding: 1rem;
    }}
    .plot-card img {{ width: 100%; border-radius: 4px; }}
    .plot-title {{ font-size: .8rem; color: #888; margin-bottom: .5rem; }}
    .interp {{ font-size: .85rem; color: #aaa; margin-top: .75rem; font-style: italic; }}
    .mv-score {{
      background: #1a1a2e;
      border-left: 4px solid {mv_hex};
      padding: 1rem 1.5rem;
      border-radius: 4px;
      margin: 1rem 0;
    }}
    footer {{ margin-top: 3rem; font-size: .75rem; color: #555; text-align: center; }}
  </style>
</head>
<body>
  <h1>🔍 Drift Detection Report</h1>
  <div class="badge">{icon} Overall Status: {overall.upper()}</div>

  <div class="meta-grid">
    <div class="meta-card">
      <div class="label">Run Timestamp</div>
      <div class="value" style="font-size:1rem">{meta['run_timestamp']}</div>
    </div>
    <div class="meta-card">
      <div class="label">Reference Rows</div>
      <div class="value">{meta['reference_rows']:,}</div>
    </div>
    <div class="meta-card">
      <div class="label">Current Rows</div>
      <div class="value">{meta['current_rows']:,}</div>
    </div>
    <div class="meta-card">
      <div class="label">Features Analysed</div>
      <div class="value">{meta['total_features']}</div>
    </div>
    <div class="meta-card">
      <div class="label">Features Drifted</div>
      <div class="value" style="color:{mv_hex}">{multivar['drifted_feature_count']}</div>
    </div>
  </div>

  <div class="mv-score">
    <strong style="color:{mv_hex}">{mv_icon} Multivariate Score: {mv_pct:.1f}% features drifted
    → {multivar['severity'].upper()}</strong>
  </div>

  <div class="section">
    <h2>Per-Feature Drift Results</h2>
    <table>
      <tr>
        <th>Feature</th>
        <th>KS p-val / χ² p-val</th>
        <th>PSI Score</th>
        <th>JS Divergence</th>
        <th>Severity</th>
      </tr>
      {rows_html}
    </table>
  </div>

  {concept_html}

  <div class="section">
    <h2>Distribution Comparison Plots</h2>
    <div class="plots-grid">
      {plots_html}
    </div>
  </div>

  <footer>Generated by Drift Detector Pipeline &nbsp;|&nbsp; {meta['run_timestamp']}</footer>
</body>
</html>"""

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fpath = os.path.join(output_dir, f"drift_report_{ts}.html")
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(html)

    log.info(f"HTML report saved: {fpath}")
    return fpath


# ─────────────────────────────────────────────
#  4 & 5. CSV / JSON Export
# ─────────────────────────────────────────────

def save_csv_report(drift_summary: Dict[str, Any], output_dir: str) -> str:
    """
    Export a flat CSV table of per-feature drift scores.

    Args:
        drift_summary: Full drift summary dict.
        output_dir: Directory to write the CSV.

    Returns:
        Absolute path to the saved CSV file.
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for feat, data in drift_summary["features"].items():
        row = {
            "feature":           feat,
            "overall_severity":  data.get("overall_severity", "unknown"),
            "ks_p_value":        data.get("ks_test",     {}).get("p_value"),
            "ks_statistic":      data.get("ks_test",     {}).get("statistic"),
            "chi2_p_value":      data.get("chi2_test",   {}).get("p_value"),
            "chi2_statistic":    data.get("chi2_test",   {}).get("statistic"),
            "psi_score":         data.get("psi_test",    {}).get("psi_score"),
            "js_score":          data.get("js_divergence",{}).get("js_score"),
            "ks_drift":          data.get("ks_test",     {}).get("drift_detected"),
            "chi2_drift":        data.get("chi2_test",   {}).get("drift_detected"),
            "psi_drift":         data.get("psi_test",    {}).get("drift_detected"),
            "js_drift":          data.get("js_divergence",{}).get("drift_detected"),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fpath = os.path.join(output_dir, f"drift_report_{ts}.csv")
    df.to_csv(fpath, index=False)
    log.info(f"CSV report saved: {fpath}")
    return fpath


def save_json_report(drift_summary: Dict[str, Any], output_dir: str) -> str:
    """
    Export the full drift summary as a nested JSON file.

    Args:
        drift_summary: Full drift summary dict.
        output_dir: Directory to write the JSON.

    Returns:
        Absolute path to the saved JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fpath = os.path.join(output_dir, f"drift_report_{ts}.json")
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(drift_summary, f, indent=2, default=str)
    log.info(f"JSON report saved: {fpath}")
    return fpath
