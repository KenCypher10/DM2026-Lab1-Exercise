from typing import Optional, List, Dict, Any
import pandas as pd
from langchain_core.tools import tool
from agent_pipeline.session_state import SessionState

def make_tools(session: SessionState):

    @tool
    def inspect_data_tool(
        n: int = 5,
        columns: Optional[List[str]] = None,
        max_chars: int = 200
    ) -> Dict[str, Any]:
        """Previews the top n rows of session.dataframe without modifying the dataset.

        Args:
            n: Number of rows to inspect (default 5).
            columns: Optional list of columns to include. Defaults to key columns ['text', 'category_name'].
            max_chars: Maximum character length for text strings in the preview (default 200).

        Returns:
            Dict[str, Any]: Preview containing row count stats, column names, and record previews.
        """
        if session.dataframe is None or session.dataframe.empty:
            raise ValueError("session.dataframe is empty or not loaded.")

        df = session.dataframe

        # Determine which columns to select
        if columns is None:
            cols_to_use = [col for col in ["text", "category_name"] if col in df.columns]
            if not cols_to_use:
                cols_to_use = list(df.columns)
        else:
            cols_to_use = [col for col in columns if col in df.columns]

        # Take top n rows (copying to avoid any risk of mutating session.dataframe)
        preview_df = df[cols_to_use].head(n).copy()

        # Truncate long text strings in preview if requested
        if max_chars > 0:
            for col in preview_df.columns:
                if preview_df[col].dtype == object or isinstance(preview_df[col].dtype, pd.StringDtype):
                    preview_df[col] = preview_df[col].astype(str).apply(
                        lambda x: x if len(x) <= max_chars else x[:max_chars] + "..."
                    )

        records = preview_df.to_dict(orient="records")

        result_id = session.next_result_id("inspect")
        summary = {
            "result_id": result_id,
            "total_rows": len(df),
            "inspected_rows": len(records),
            "columns": cols_to_use,
            "max_chars": max_chars,
            "preview": records
        }

        session.store_result(
            tool_name="inspect_data_tool",
            args={
                "n": n,
                "columns": columns,
                "max_chars": max_chars
            },
            summary=summary
        )

        return summary

    @tool
    def check_missing_tool(
        text_column: str = "text"
    ) -> Dict[str, Any]:
        """Checks for missing, null, or empty/whitespace text entries in session.dataframe.

        Args:
            text_column: Column name to inspect for missing text (default "text").

        Returns:
            Dict[str, Any]: Summary containing total rows, missing count, missing row indices,
            and whether missing values exist.
        """
        if session.dataframe is None or session.dataframe.empty:
            raise ValueError("session.dataframe is empty or not loaded.")

        if text_column not in session.dataframe.columns:
            raise ValueError(f"Column '{text_column}' not found in session.dataframe.")

        df = session.dataframe
        text_series = df[text_column]

        # Identify NaNs, nulls, and empty/whitespace-only strings
        is_missing = text_series.isna() | (text_series.astype(str).str.strip() == "")
        missing_indices = df.index[is_missing].tolist()

        missing_count = len(missing_indices)
        total_rows = len(df)

        result_id = session.next_result_id("missing")
        summary = {
            "result_id": result_id,
            "total_rows": total_rows,
            "missing_count": missing_count,
            "missing_indices": missing_indices,
            "has_missing": missing_count > 0
        }

        session.store_result(
            tool_name="check_missing_tool",
            args={"text_column": text_column},
            summary=summary
        )

        return summary

    @tool
    def check_duplicates_tool(
        subset: Optional[List[str]] = None,
        drop: bool = False
    ) -> Dict[str, Any]:
        """Checks for (and optionally drops) duplicate documents in session.dataframe.

        When dropping duplicates (drop=True), uses keep=False to drop every copy of a duplicated
        row (matching Master's X.drop_duplicates(keep=False, inplace=True) behavior).

        Args:
            subset: List of columns to check for duplicates (defaults to ['text']).
            drop: If True, drops all copies of duplicated rows in place.

        Returns:
            Dict[str, Any]: Summary containing duplicate count, indices, and updated row counts.
        """
        if session.dataframe is None or session.dataframe.empty:
            raise ValueError("session.dataframe is empty or not loaded.")

        df = session.dataframe

        if subset is None:
            if "text" not in df.columns:
                raise ValueError("Default column 'text' not found in session.dataframe.")
            subset_cols = ["text"]
        else:
            if not subset:
                raise ValueError("Provided subset list cannot be empty.")
            missing_cols = [c for c in subset if c not in df.columns]
            if missing_cols:
                raise ValueError(f"Specified column(s) {missing_cols} not found in session.dataframe.")
            subset_cols = subset

        total_rows_before = len(df)
        
        # Standard duplicate check (identifies second and subsequent occurrences)
        duplicate_mask = df.duplicated(subset=subset_cols, keep="first")
        duplicate_indices = df.index[duplicate_mask].tolist()
        duplicate_count = len(duplicate_indices)

        if drop and duplicate_count > 0:
            # Drop all copies of duplicated rows using keep=False as per Master specification
            session.dataframe.drop_duplicates(subset=subset_cols, keep=False, inplace=True)
            session.dataframe.reset_index(drop=True, inplace=True)

            # Invalidate stale DTM matrix, feature names, and count_vectorizer artifact
            session.feature_matrix = None
            session.feature_names = None
            session.artifacts.pop("count_vectorizer", None)

            # Keep session labels consistent with updated dataframe
            if "category_name" in session.dataframe.columns:
                session.set_labels(session.dataframe["category_name"].values)

        total_rows_after = len(session.dataframe)

        result_id = session.next_result_id("duplicates")
        summary = {
            "result_id": result_id,
            "total_rows_before": total_rows_before,
            "duplicate_count": duplicate_count,
            "duplicate_indices": duplicate_indices,
            "dropped": drop,
            "total_rows_after": total_rows_after
        }

        session.store_result(
            tool_name="check_duplicates_tool",
            args={"subset": subset, "drop": drop},
            summary=summary
        )

        return summary

    return [inspect_data_tool, check_missing_tool, check_duplicates_tool]
