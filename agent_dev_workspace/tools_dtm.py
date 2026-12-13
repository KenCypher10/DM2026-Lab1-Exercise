import pandas as pd
from typing import Optional, List, Union, Dict, Any
import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import CountVectorizer
from langchain_core.tools import tool
from agent_pipeline.session_state import SessionState

def make_tools(session: SessionState):

    @tool
    def build_dtm_tool(
        max_features: Optional[int] = None,
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        ngram_range: List[int] = [1, 1]
    ) -> Dict[str, Any]:
        """Builds a document-term matrix (DTM) from session.dataframe["text"].

        Fits a CountVectorizer on session.dataframe["text"], computes matrix sparsity,
        stores the fitted vectorizer in session.artifacts["count_vectorizer"],
        and updates session.feature_matrix and session.feature_names.

        Args:
            max_features: Optional maximum number of features/terms to retain.
            min_df: Minimum document frequency threshold (count or float ratio).
            max_df: Maximum document frequency threshold (count or float ratio).
            ngram_range: Lower and upper boundary of the range of n-values for n-grams, e.g. [1, 1].

        Returns:
            Dict[str, Any]: A summary containing document count, term count, sparsity details,
            and vocabulary sample.
        """
        if session.dataframe is None or "text" not in session.dataframe.columns:
            raise ValueError("session.dataframe must be loaded and contain a 'text' column before building DTM.")

        # Handle empty/NaN text entries gracefully for vectorization
        texts = session.dataframe["text"].fillna("").astype(str).tolist()

        # Convert List[int] back to tuple for sklearn
        ngram_tuple = tuple(ngram_range) if isinstance(ngram_range, list) else ngram_range

        vectorizer = CountVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_tuple
        )

        dtm = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out().tolist()

        # Ensure matrix is stored as scipy sparse matrix
        session.feature_matrix = dtm
        session.feature_names = feature_names

        # Store vectorizer in session.artifacts for future tools (e.g. cosine_similarity_tool)
        session.artifacts["count_vectorizer"] = vectorizer

        # Sync labels if category_name column exists
        if "category_name" in session.dataframe.columns:
            session.set_labels(session.dataframe["category_name"].values)

        n_rows, n_cols = dtm.shape
        non_zero = int(dtm.nnz)
        total_elements = int(n_rows * n_cols)
        sparsity_pct = float(100.0 * (1.0 - (non_zero / total_elements))) if total_elements > 0 else 0.0

        result_id = session.next_result_id("dtm")
        summary = {
            "result_id": result_id,
            "n_documents": n_rows,
            "n_terms": n_cols,
            "non_zero": non_zero,
            "total_elements": total_elements,
            "sparsity_pct": round(sparsity_pct, 4),
            "vocabulary_sample": feature_names[:10]
        }

        session.store_result(
            tool_name="build_dtm_tool",
            args={
                "max_features": max_features,
                "min_df": min_df,
                "max_df": max_df,
                "ngram_range": ngram_range
            },
            summary=summary
        )

        return summary

    @tool
    def term_frequency_tool(top_n: int = 20) -> Dict[str, Any]:
        """Aggregates term frequencies across all documents in session.feature_matrix.

        Summing term counts across the DTM columns using sparse column operations,
        sorting ties alphabetically, and returning the top_n most frequent terms.
        Stores the complete term frequency table as a DataFrame in full_report.

        Args:
            top_n: Number of top terms to return in summary (default: 20).

        Returns:
            Dict[str, Any]: A summary containing top_n terms and their frequency counts.
        """
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        if session.feature_matrix is None or session.feature_names is None:
            raise ValueError("session.feature_matrix and session.feature_names must be built first using build_dtm_tool.")

        # Compute column sums efficiently using scipy sparse matrix method (A.sum(axis=0))
        col_sums = np.asarray(session.feature_matrix.sum(axis=0)).ravel()

        # Build complete report DataFrame
        df_freq = pd.DataFrame({
            "term": session.feature_names,
            "frequency": col_sums
        })

        # Sort by frequency descending, then alphabetically ascending by term for deterministic tie-breaking
        df_freq = df_freq.sort_values(by=["frequency", "term"], ascending=[False, True]).reset_index(drop=True)

        # Extract top N terms for the summary dict
        top_df = df_freq.head(top_n)
        top_terms_dict = dict(zip(top_df["term"], top_df["frequency"].astype(int).tolist()))

        result_id = session.next_result_id("term_freq")
        summary = {
            "result_id": result_id,
            "total_terms": len(df_freq),
            "top_n_requested": top_n,
            "top_terms": top_terms_dict
        }

        # Store complete report as DataFrame in full_report
        session.store_result(
            tool_name="term_frequency_tool",
            args={"top_n": top_n},
            summary=summary,
            full_report=df_freq
        )

        return summary

    return [build_dtm_tool, term_frequency_tool]
