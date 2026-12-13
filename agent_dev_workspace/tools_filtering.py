import pandas as pd
import numpy as np
from typing import Dict, Any
from scipy.sparse import issparse
from langchain_core.tools import tool
from agent_pipeline.session_state import SessionState

def make_tools(session: SessionState):

    @tool
    def variance_filter_tool(threshold: float = 0.0) -> Dict[str, Any]:
        """Filters low-variance terms from session.feature_matrix and session.feature_names.

        Computes sparse column-wise population variance across all documents. Terms with variance >= threshold
        are retained. Updates session.feature_matrix and session.feature_names in place preserving original
        column order. Stores the complete sorted term variance table as a DataFrame in full_report.

        Args:
            threshold: Minimum variance threshold for terms to keep (default: 0.0).

        Returns:
            Dict[str, Any]: A summary containing original and retained term counts, removed term count,
            threshold used, and a sample of kept/removed terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            raise ValueError("session.feature_matrix and session.feature_names must be built first using build_dtm_tool.")

        if threshold < 0.0:
            raise ValueError("threshold must be non-negative.")

        # Compute column-wise population variance efficiently using sparse operations: Var(X) = E[X^2] - (E[X])^2
        mean_X = np.asarray(session.feature_matrix.mean(axis=0)).ravel()
        mean_X2 = np.asarray(session.feature_matrix.power(2).mean(axis=0)).ravel()
        variances = mean_X2 - (mean_X ** 2)

        # Clamp tiny negative variances due to floating-point roundoff to 0.0
        variances = np.maximum(variances, 0.0)

        feature_names = np.array(session.feature_names)
        
        # Boolean mask for terms meeting variance >= threshold
        keep_mask = variances >= threshold
        kept_indices = np.where(keep_mask)[0]
        
        # Build complete report DataFrame before updating session state
        df_report = pd.DataFrame({
            "term": feature_names,
            "variance": variances
        })

        # Sort report DataFrame by variance descending, then alphabetically ascending for tie-breaking
        df_report_sorted = df_report.sort_values(
            by=["variance", "term"],
            ascending=[False, True]
        ).reset_index(drop=True)

        # Slice DTM and feature_names preserving original vocabulary order
        session.feature_matrix = session.feature_matrix[:, kept_indices]
        session.feature_names = feature_names[kept_indices].tolist()

        kept_terms = session.feature_names
        removed_terms = feature_names[~keep_mask].tolist()

        result_id = session.next_result_id("variance_filter")
        summary = {
            "result_id": result_id,
            "threshold": threshold,
            "original_terms": len(feature_names),
            "retained_terms": len(kept_terms),
            "removed_terms_count": len(removed_terms),
            "retained_terms_sample": kept_terms[:10],
            "removed_terms_sample": removed_terms[:10]
        }

        session.store_result(
            tool_name="variance_filter_tool",
            args={"threshold": threshold},
            summary=summary,
            full_report=df_report_sorted
        )

        return summary

    @tool
    def pearson_filter_tool(target_class: str, threshold: float = 0.0) -> Dict[str, Any]:
        """Filters terms by Pearson correlation with a target category label.

        Computes Pearson correlation (r) between each term's count and a binary target indicator (1 for target_class,
        0 otherwise). Terms with absolute correlation |r| >= threshold are retained. Updates session.feature_matrix
        and session.feature_names in place preserving original column order. Stores the complete sorted report
        DataFrame (term, pearson_r) in full_report.

        Args:
            target_class: The category name to correlate terms against (one-vs-rest).
            threshold: Minimum absolute correlation threshold |r| to keep terms (default: 0.0).

        Returns:
            Dict[str, Any]: A summary containing target_class, threshold, original and retained term counts,
            removed count, and samples of kept/removed terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            raise ValueError("session.feature_matrix and session.feature_names must be built first using build_dtm_tool.")

        if session.labels is None:
            raise ValueError("session.labels must be set before running pearson_filter_tool.")

        if threshold < 0.0:
            raise ValueError("threshold must be non-negative.")

        labels_arr = np.array(session.labels)
        if target_class not in labels_arr:
            raise ValueError(f"target_class '{target_class}' not found in session.labels.")

        # Encode target class as binary 1/0 indicator
        y = (labels_arr == target_class).astype(float)
        N = len(y)

        # Compute target mean and standard deviation
        mean_y = np.mean(y)
        std_y = np.std(y)  # Population std: sqrt(mean((y - mean_y)^2))

        # Centered target vector
        y_centered = y - mean_y

        # Sparse term statistics
        mean_X = np.asarray(session.feature_matrix.mean(axis=0)).ravel()
        mean_X2 = np.asarray(session.feature_matrix.power(2).mean(axis=0)).ravel()
        std_X = np.sqrt(np.maximum(mean_X2 - (mean_X ** 2), 0.0))

        # Sparse covariance calculation: Cov(X_j, y) = 1/N * sum(X_ij * y_centered_i)
        cov_X_y = np.asarray(session.feature_matrix.T.dot(y_centered)).ravel() / N

        # Vectorized Pearson correlation calculation
        r_values = np.zeros(len(session.feature_names), dtype=float)
        valid_mask = (std_X > 0.0) & (std_y > 0.0)
        
        if np.any(valid_mask):
            r_values[valid_mask] = cov_X_y[valid_mask] / (std_X[valid_mask] * std_y)

        # Clamp floating-point boundary issues to [-1.0, 1.0]
        r_values = np.clip(r_values, -1.0, 1.0)

        feature_names = np.array(session.feature_names)
        abs_r_values = np.abs(r_values)

        # Retain terms where absolute correlation |r| >= threshold
        keep_mask = abs_r_values >= threshold
        kept_indices = np.where(keep_mask)[0]

        # Build full_report DataFrame with signed correlation 'pearson_r'
        df_report = pd.DataFrame({
            "term": feature_names,
            "pearson_r": r_values,
            "_abs_r": abs_r_values
        })

        # Sort report DataFrame by absolute correlation descending, then term ascending for ties
        df_report_sorted = df_report.sort_values(
            by=["_abs_r", "term"],
            ascending=[False, True]
        ).drop(columns=["_abs_r"]).reset_index(drop=True)

        # Slice DTM and feature_names in place preserving original column order
        session.feature_matrix = session.feature_matrix[:, kept_indices]
        session.feature_names = feature_names[kept_indices].tolist()

        kept_terms = session.feature_names
        removed_terms = feature_names[~keep_mask].tolist()

        result_id = session.next_result_id("pearson_filter")
        summary = {
            "result_id": result_id,
            "target_class": target_class,
            "threshold": threshold,
            "original_terms": len(feature_names),
            "retained_terms": len(kept_terms),
            "removed_terms_count": len(removed_terms),
            "retained_terms_sample": kept_terms[:10],
            "removed_terms_sample": removed_terms[:10]
        }

        session.store_result(
            tool_name="pearson_filter_tool",
            args={"target_class": target_class, "threshold": threshold},
            summary=summary,
            full_report=df_report_sorted
        )

        return summary

    return [variance_filter_tool, pearson_filter_tool]
