import os
import tempfile
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Literal
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from langchain_core.tools import tool
from agent_pipeline.session_state import SessionState

# Import PAMI pattern mining algorithms
from PAMI.frequentPattern.basic import FPGrowth
from PAMI.frequentPattern.topk import FAE
from PAMI.frequentPattern.maximal import MaxFPGrowth

def make_tools(session: SessionState):

    @tool
    def mine_patterns_tool(
        category_name: str,
        filtering_method: Literal["variance", "tfidf", "term_frequency"],
        algorithm: Literal["fpgrowth", "topk", "maxfpgrowth"] = "fpgrowth",
        min_sup: Optional[int] = None,
        k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Mines frequent itemsets for a specific document category using PAMI algorithms.

        Filters session.dataframe to category_name, fits a category-local CountVectorizer(stop_words="english"),
        applies vocabulary filtering (middle 90% for variance/term_frequency, top 80% for tfidf), converts surviving
        binary terms to a transactional database, and runs the requested PAMI mining algorithm.

        Args:
            category_name: Target category label to mine.
            filtering_method: Vocabulary filtering method ('variance', 'tfidf', or 'term_frequency').
            algorithm: PAMI algorithm to use ('fpgrowth', 'topk', or 'maxfpgrowth').
            min_sup: Minimum support count (required for 'fpgrowth' and 'maxfpgrowth').
            k: Top-K pattern count (required for 'topk').

        Returns:
            Dict[str, Any]: A summary containing category_name, filtering_method, algorithm, pattern_count,
            and a sample preview of mined patterns.
        """
        if session.dataframe is None or "text" not in session.dataframe.columns:
            raise ValueError("session.dataframe must be loaded and contain a 'text' column before mining patterns.")

        if "category_name" in session.dataframe.columns:
            cat_col = "category_name"
        elif "category" in session.dataframe.columns:
            cat_col = "category"
        else:
            raise ValueError("session.dataframe must contain a 'category_name' or 'category' column.")

        # Filter dataframe to target category
        cat_df = session.dataframe[session.dataframe[cat_col] == category_name]
        if cat_df.empty:
            raise ValueError(f"No documents found for category '{category_name}'.")

        # Parameter validation for mining algorithms
        if algorithm in ["fpgrowth", "maxfpgrowth"]:
            if min_sup is None or min_sup < 1:
                raise ValueError(f"Algorithm '{algorithm}' requires min_sup as an integer >= 1.")
        elif algorithm == "topk":
            if k is None or k < 1:
                raise ValueError("Algorithm 'topk' requires k as an integer >= 1.")
        else:
            raise ValueError(f"Unsupported algorithm '{algorithm}'. Must be 'fpgrowth', 'topk', or 'maxfpgrowth'.")

        # Step 1: Fit category-local CountVectorizer with English stop words
        texts = cat_df["text"].fillna("").astype(str).tolist()
        vectorizer = CountVectorizer(stop_words="english")
        try:
            cat_dtm = vectorizer.fit_transform(texts)
            cat_vocab = np.array(vectorizer.get_feature_names_out())
        except ValueError:
            # Occurs if all terms are stopwords or text is entirely empty
            cat_dtm = None
            cat_vocab = np.array([])

        surviving_indices = np.array([], dtype=int)

        # Step 2: Apply chosen vocabulary filtering method
        if cat_dtm is not None and cat_dtm.shape[1] > 0:
            if filtering_method == "variance":
                mean_X = np.asarray(cat_dtm.mean(axis=0)).ravel()
                mean_X2 = np.asarray(cat_dtm.power(2).mean(axis=0)).ravel()
                scores = np.maximum(mean_X2 - (mean_X ** 2), 0.0)
                # Keep middle 90%: strictly greater than 5th percentile and strictly less than 95th percentile
                p5 = np.percentile(scores, 5)
                p95 = np.percentile(scores, 95)
                surviving_indices = np.where((scores > p5) & (scores < p95))[0]

            elif filtering_method == "term_frequency":
                scores = np.asarray(cat_dtm.sum(axis=0)).ravel()
                # Keep middle 90%: strictly greater than 5th percentile and strictly less than 95th percentile
                p5 = np.percentile(scores, 5)
                p95 = np.percentile(scores, 95)
                surviving_indices = np.where((scores > p5) & (scores < p95))[0]

            elif filtering_method == "tfidf":
                tfidf_matrix = TfidfTransformer().fit_transform(cat_dtm)
                scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
                # Keep top 80%: at or above 20th percentile
                p20 = np.percentile(scores, 20)
                surviving_indices = np.where(scores >= p20)[0]
            else:
                raise ValueError(f"Unsupported filtering_method '{filtering_method}'. Must be 'variance', 'tfidf', or 'term_frequency'.")

        result_id = session.next_result_id("patterns")
        artifact_key = f"patterns_{category_name}_{filtering_method}_{algorithm}"

        # Step 3: Handle zero surviving terms gracefully
        if len(surviving_indices) == 0:
            df_empty = pd.DataFrame(columns=["pattern", "support"])
            session.artifacts[artifact_key] = []
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no terms survived filtering"
            }
            session.store_result(
                tool_name="mine_patterns_tool",
                args={
                    "category_name": category_name,
                    "filtering_method": filtering_method,
                    "algorithm": algorithm,
                    "min_sup": min_sup,
                    "k": k
                },
                summary=summary,
                full_report=df_empty
            )
            return summary

        # Step 4: Build transactions (binary occurrences: each surviving term at most once per document)
        filtered_dtm = cat_dtm[:, surviving_indices]
        surviving_vocab = cat_vocab[surviving_indices]

        # Convert DTM rows into transaction lines (items separated by tab)
        transactions = []
        filtered_csr = filtered_dtm.tocsr()
        for i in range(filtered_csr.shape[0]):
            row_start = filtered_csr.indptr[i]
            row_end = filtered_csr.indptr[i + 1]
            col_indices = filtered_csr.indices[row_start:row_end]
            if len(col_indices) > 0:
                # Deduplicate and format terms present in document
                unique_terms = list(dict.fromkeys(surviving_vocab[col_indices]))
                transactions.append("\t".join(unique_terms))

        if len(transactions) == 0:
            df_empty = pd.DataFrame(columns=["pattern", "support"])
            session.artifacts[artifact_key] = []
            summary = {
                "result_id": result_id,
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "pattern_count": 0,
                "patterns": [],
                "note": "no non-empty transactions created"
            }
            session.store_result(
                tool_name="mine_patterns_tool",
                args={
                    "category_name": category_name,
                    "filtering_method": filtering_method,
                    "algorithm": algorithm,
                    "min_sup": min_sup,
                    "k": k
                },
                summary=summary,
                full_report=df_empty
            )
            return summary

        # Step 5: Write transaction file inside a TemporaryDirectory (cleaned up automatically)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "transactions.txt")
            
            # Explicitly open, write as UTF-8, and close file before PAMI opens it
            with open(tmp_path, "w", encoding="utf-8") as f:
                for line in transactions:
                    f.write(line + "\n")

            # Execute PAMI algorithm on closed transaction file
            if algorithm == "fpgrowth":
                miner = FPGrowth.FPGrowth(tmp_path, minSup=min_sup, sep="\t")
            elif algorithm == "topk":
                miner = FAE.FAE(tmp_path, k=k, sep="\t")
            elif algorithm == "maxfpgrowth":
                miner = MaxFPGrowth.MaxFPGrowth(tmp_path, minSup=min_sup, sep="\t")

            miner.mine()
            patterns_df = miner.getPatternsAsDataFrame()

        # Standardize PAMI output DataFrame columns
        if patterns_df is None or patterns_df.empty:
            df_report = pd.DataFrame(columns=["pattern", "support"])
            pattern_list = []
        else:
            # PAMI DataFrames have columns ['Patterns', 'Support'] or ['Items', 'Support']
            item_col = [c for c in patterns_df.columns if c.lower() in ["patterns", "items", "pattern"]][0]
            sup_col = [c for c in patterns_df.columns if c.lower() in ["support", "abs_support"]][0]
            
            df_report = pd.DataFrame({
                "pattern": patterns_df[item_col].astype(str),
                "support": patterns_df[sup_col].astype(int)
            }).sort_values(by=["support", "pattern"], ascending=[False, True]).reset_index(drop=True)

            pattern_list = df_report.to_dict(orient="records")

        # Store pattern list in session.artifacts
        session.artifacts[artifact_key] = pattern_list

        summary = {
            "result_id": result_id,
            "category_name": category_name,
            "filtering_method": filtering_method,
            "algorithm": algorithm,
            "pattern_count": len(pattern_list),
            "patterns": pattern_list[:10]  # Compact preview
        }

        session.store_result(
            tool_name="mine_patterns_tool",
            args={
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "min_sup": min_sup,
                "k": k
            },
            summary=summary,
            full_report=df_report
        )

        return summary

    return [mine_patterns_tool]
