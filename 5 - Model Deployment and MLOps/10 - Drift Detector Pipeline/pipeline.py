# -*- coding: utf-8 -*-
"""
pipeline.py — DriftPipeline: end-to-end orchestrator for drift detection.

Usage:
    pipeline = DriftPipeline(
        reference_path="path/to/reference.csv",
        current_path="path/to/current.csv",   # or "" for demo mode
        target_col="Churn",
    )
    summary = pipeline.run()

The pipeline follows these steps:
    1. Load reference and current CSVs from config paths (or CLI overrides)
    2. Encode binary target to 0/1
    3. Auto-detect numeric vs categorical columns
    4. Align both DataFrames to shared columns
    5. Run all applicable tests per feature (KS/PSI/JS for numeric; Chi²/JS for categorical)
    6. Compute multivariate overall drift score (% of features drifted)
    7. Run DDM concept drift using a proxy RandomForest trained on reference data
    8. Run optional batch trend analysis if a timestamp column is configured
    9. Generate terminal report, HTML, CSV, JSON, and distribution plots
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from drift_detector import config
from drift_detector.config import get_logger
from drift_detector.detector import (
    aggregate_feature_severity,
    ddm_concept_drift,
    run_all_tests_for_feature,
)
from drift_detector.utils import (
    align_columns,
    auto_detect_column_types,
    encode_binary_target,
    load_csv,
    split_into_batches,
)
import drift_detector.report as report_module

log = get_logger(__name__)


class DriftPipeline:
    """
    End-to-end drift detection pipeline for binary classification datasets.

    Args:
        reference_path: Path to the baseline CSV (defaults to config.REFERENCE_DATA_PATH).
        current_path:   Path to the production CSV (defaults to config.CURRENT_DATA_PATH).
        target_col:     Binary label column name. Pass None if labels are absent.
        timestamp_col:  Date column for batch trend analysis. Pass None to skip.
        output_dir:     Report output directory (defaults to config.OUTPUT_DIR).
    """

    def __init__(
        self,
        reference_path: str = "",
        current_path: str = "",
        target_col: Optional[str] = None,
        timestamp_col: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> None:
        self.reference_path = reference_path or config.REFERENCE_DATA_PATH
        self.current_path   = current_path   or config.CURRENT_DATA_PATH
        self.target_col     = target_col     if target_col is not None else config.TARGET_COLUMN
        self.timestamp_col  = timestamp_col  if timestamp_col is not None else config.TIMESTAMP_COL
        self.output_dir     = output_dir     or config.OUTPUT_DIR

    def run(self) -> Dict[str, Any]:
        """
        Execute the full drift detection pipeline and return the drift summary dict.

        Returns:
            Dict with keys: metadata, features, multivariate, concept_drift,
                            batch_trend, overall_severity
        """
        log.info("=" * 60)
        log.info("Drift Detection Pipeline — START")
        log.info("=" * 60)

        # Load both datasets — paths are pre-configured in config.py
        ref_df = load_csv(self.reference_path)
        cur_df = load_csv(self.current_path)

        # Encode target to int so it's model-ready and label drift is measurable
        ref_labels: Optional[pd.Series] = None
        cur_labels: Optional[pd.Series] = None

        if self.target_col and self.target_col in ref_df.columns:
            try:
                ref_df[self.target_col] = encode_binary_target(ref_df[self.target_col])
                ref_labels = ref_df[self.target_col].copy()
            except ValueError as e:
                log.warning(f"Could not encode reference target: {e}")

        if self.target_col and self.target_col in cur_df.columns:
            try:
                cur_df[self.target_col] = encode_binary_target(cur_df[self.target_col])
                cur_labels = cur_df[self.target_col].copy()
            except ValueError as e:
                log.warning(f"Could not encode current target: {e}")

        # Auto-detect column types so no manual schema config is needed
        col_types        = auto_detect_column_types(ref_df, target_col=self.target_col)
        numeric_cols     = col_types["numeric"]
        categorical_cols = col_types["categorical"]

        # Drop target from feature frames; align to shared schema
        ref_feat, cur_feat = align_columns(
            ref_df.drop(columns=[self.target_col], errors="ignore"),
            cur_df.drop(columns=[self.target_col], errors="ignore"),
        )

        common_cols      = set(ref_feat.columns)
        numeric_cols     = [c for c in numeric_cols     if c in common_cols]
        categorical_cols = [c for c in categorical_cols if c in common_cols]
        all_feature_cols = numeric_cols + categorical_cols

        log.info(f"Features: {len(all_feature_cols)} total (numeric: {len(numeric_cols)}, categorical: {len(categorical_cols)})")

        # Run all applicable drift tests per feature
        feature_results: Dict[str, Any] = {}
        for col in all_feature_cols:
            is_num = col in numeric_cols
            test_res = run_all_tests_for_feature(col, ref_feat[col], cur_feat[col], is_num)
            feature_results[col] = {
                **test_res,
                "overall_severity": aggregate_feature_severity(test_res),
                "is_numeric": is_num,
            }

        # Multivariate score — what % of features drifted overall
        drifted_features = [
            f for f, d in feature_results.items()
            if d["overall_severity"] in ("warning", "critical")
        ]
        n_total, n_drifted = len(all_feature_cols), len(drifted_features)
        drift_pct = n_drifted / n_total if n_total > 0 else 0.0
        mv_severity = (
            "critical" if drift_pct >= config.MULTIVARIATE_CRITICAL_PCT else
            "warning"  if drift_pct >= config.MULTIVARIATE_WARNING_PCT  else
            "stable"
        )
        log.info(f"Multivariate: {n_drifted}/{n_total} features drifted ({drift_pct * 100:.1f}%) → {mv_severity}")

        multivariate = {
            "drifted_feature_count": n_drifted,
            "total_feature_count":   n_total,
            "drifted_feature_pct":   round(drift_pct, 4),
            "severity":              mv_severity,
            "drifted_features":      drifted_features,
        }

        # DDM concept drift — requires labels in both datasets
        concept_drift_result: Optional[Dict] = None
        if ref_labels is not None and cur_labels is not None:
            concept_drift_result = self._run_concept_drift_ddm(ref_feat, ref_labels, cur_feat, cur_labels)

        # Batch trend — only if a timestamp column is configured
        batch_trend: Optional[List[Dict]] = None
        if self.timestamp_col:
            batch_trend = self._run_batch_trend(ref_feat, cur_feat, numeric_cols, categorical_cols)

        # Overall severity = worst of multivariate and concept drift
        severity_rank = {"stable": 0, "warning": 1, "critical": 2}
        overall_sev = mv_severity
        if concept_drift_result:
            cd_sev = concept_drift_result.get("severity", "stable")
            if severity_rank.get(cd_sev, 0) > severity_rank.get(overall_sev, 0):
                overall_sev = cd_sev

        drift_summary: Dict[str, Any] = {
            "metadata": {
                "run_timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "reference_path":       self.reference_path,
                "current_path":         self.current_path,
                "target_column":        self.target_col,
                "reference_rows":       len(ref_df),
                "current_rows":         len(cur_df),
                "total_features":       n_total,
                "numeric_features":     len(numeric_cols),
                "categorical_features": len(categorical_cols),
            },
            "features":         feature_results,
            "multivariate":     multivariate,
            "concept_drift":    concept_drift_result,
            "batch_trend":      batch_trend,
            "overall_severity": overall_sev,
        }

        self._generate_reports(drift_summary, ref_feat, cur_feat, numeric_cols, categorical_cols)

        log.info("Drift Detection Pipeline — COMPLETE")
        return drift_summary

    def _run_concept_drift_ddm(
        self,
        ref_X: pd.DataFrame, ref_y: pd.Series,
        cur_X: pd.DataFrame, cur_y: pd.Series,
    ) -> Dict[str, Any]:
        """
        Detect concept drift using DDM on a proxy RandomForest trained on reference data.

        We train on reference so the model represents P(Y|X) at baseline.
        If error rate increases significantly on current data, P(Y|X) has shifted.
        """
        log.info("Running DDM concept drift — training proxy model on reference data...")
        ref_enc, cur_enc, _ = self._encode_for_model(ref_X, cur_X)

        try:
            clf = RandomForestClassifier(
                n_estimators=100, max_depth=6,
                random_state=config.RANDOM_STATE, n_jobs=-1,
            )
            clf.fit(ref_enc, ref_y)

            result = ddm_concept_drift(
                y_true_ref=ref_y.values,  y_pred_ref=clf.predict(ref_enc),
                y_true_cur=cur_y.values,  y_pred_cur=clf.predict(cur_enc),
            )
            log.info(f"DDM: error_ref={result['error_rate_ref']:.4f}, error_cur={result['error_rate_cur']:.4f}, severity={result['severity']}")
            return result

        except Exception as e:
            log.error(f"DDM failed: {e}")
            return {"test_name": "DDM Concept Drift", "drift_detected": False, "severity": "unknown", "interpretation": str(e)}

    def _encode_for_model(self, ref_X: pd.DataFrame, cur_X: pd.DataFrame):
        """
        Label-encode categorical columns so sklearn can consume them.

        Fits encoders on reference only — current unseen categories fall back
        to the first reference class to avoid transform errors.
        """
        ref_enc = ref_X.copy().fillna(-1)
        cur_enc = cur_X.copy().fillna(-1)
        encoders = {}

        for col in ref_enc.select_dtypes(include=["object", "category", "bool"]).columns:
            le = LabelEncoder()
            all_vals = list(set(ref_enc[col].astype(str).tolist() + cur_enc[col].astype(str).tolist()))
            le.fit(all_vals)
            ref_enc[col] = le.transform(ref_enc[col].astype(str))
            cur_enc[col] = le.transform(
                cur_enc[col].astype(str).map(lambda v: v if v in le.classes_ else le.classes_[0])
            )
            encoders[col] = le

        return ref_enc, cur_enc, encoders

    def _run_batch_trend(
        self,
        ref_feat: pd.DataFrame, cur_feat: pd.DataFrame,
        numeric_cols: List[str], categorical_cols: List[str],
        n_batches: int = 5,
    ) -> List[Dict]:
        """
        Compute per-batch drift score to track how drift evolves over time.

        Splits current data into n equal time-ordered batches and compares
        each batch against the full reference, returning a trend list.
        """
        log.info("Running batch trend analysis...")
        batches = split_into_batches(cur_feat, timestamp_col=self.timestamp_col, n_batches=n_batches)
        all_cols = numeric_cols + categorical_cols
        trend = []

        for i, batch in enumerate(batches):
            drifted = sum(
                1 for col in all_cols
                if col in batch.columns and
                aggregate_feature_severity(
                    run_all_tests_for_feature(col, ref_feat[col], batch[col], col in numeric_cols)
                ) in ("warning", "critical")
            )
            pct = drifted / len(all_cols) if all_cols else 0.0
            sev = (
                "critical" if pct >= config.MULTIVARIATE_CRITICAL_PCT else
                "warning"  if pct >= config.MULTIVARIATE_WARNING_PCT  else
                "stable"
            )
            trend.append({"batch": i + 1, "drifted_pct": round(pct, 4), "severity": sev})

        return trend

    def _generate_reports(
        self,
        drift_summary: Dict[str, Any],
        ref_feat: pd.DataFrame, cur_feat: pd.DataFrame,
        numeric_cols: List[str], categorical_cols: List[str],
    ) -> None:
        """Dispatch all configured report outputs."""
        report_module.print_terminal_report(drift_summary)

        plot_paths = []
        if config.SAVE_PLOTS:
            plot_paths = report_module.plot_distributions(
                ref_df=ref_feat, cur_df=cur_feat, drift_summary=drift_summary,
                numeric_cols=numeric_cols, categorical_cols=categorical_cols,
                output_dir=self.output_dir,
            )

        if config.SAVE_HTML_REPORT:
            html_path = report_module.save_html_report(drift_summary, plot_paths, self.output_dir)
            log.info(f"HTML report: file://{html_path}")

        if config.SAVE_CSV_REPORT:
            report_module.save_csv_report(drift_summary, self.output_dir)

        if config.SAVE_JSON_REPORT:
            report_module.save_json_report(drift_summary, self.output_dir)

        log.info(f"All outputs → {self.output_dir}")
