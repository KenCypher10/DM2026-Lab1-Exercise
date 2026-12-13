import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Literal
from scipy.sparse import issparse
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from langchain_core.tools import tool
from agent_pipeline.session_state import SessionState

def make_tools(session: SessionState):

    @tool
    def reduce_dimensions_tool(
        method: Literal["pca", "tsne", "umap"] = "pca",
        n_components: int = 2,
        random_state: Optional[int] = None,
        perplexity: float = 30.0,
        n_neighbors: int = 15
    ) -> Dict[str, Any]:
        """Reduces document-term matrix dimensions (PCA, t-SNE, or UMAP) and plots 2D scatter coordinates.

        Requires session.feature_matrix to be built. Performs dimensionality reduction, stores 2D/ND coordinates
        in session.artifacts[f"reduced_{method}"], builds a 2D scatter plot colored by document category, sets it
        on session.pending_figure, and returns a summary dict.

        Args:
            method: Dimensionality reduction algorithm ('pca', 'tsne', or 'umap'). Default: 'pca'.
            n_components: Number of target dimensions (default: 2).
            random_state: Seed for reproducibility.
            perplexity: t-SNE perplexity parameter (must be strictly less than n_documents). Default: 30.0.
            n_neighbors: UMAP n_neighbors parameter (must be < n_documents). Default: 15.

        Returns:
            Dict[str, Any]: Summary containing method, n_components, document count, explained_variance_ratio (PCA),
            and coordinates sample.
        """
        if session.feature_matrix is None:
            raise ValueError("session.feature_matrix must be built first using build_dtm_tool.")

        n_documents = session.feature_matrix.shape[0]
        if n_documents == 0:
            raise ValueError("session.feature_matrix contains 0 documents.")

        if n_components < 1:
            raise ValueError("n_components must be at least 1.")

        # Determine labels for plotting and strictly validate length against DTM row count
        if session.labels is not None:
            if len(session.labels) != n_documents:
                raise ValueError(f"session.labels length ({len(session.labels)}) does not match DTM row count ({n_documents}).")
            labels = np.array(session.labels)
        elif session.dataframe is not None:
            if len(session.dataframe) != n_documents:
                raise ValueError(f"session.dataframe length ({len(session.dataframe)}) does not match DTM row count ({n_documents}).")
            
            if "category_name" in session.dataframe.columns:
                labels = session.dataframe["category_name"].values
            elif "category" in session.dataframe.columns:
                labels = session.dataframe["category"].values
            else:
                labels = np.array(["Unlabeled"] * n_documents)
        else:
            labels = np.array(["Unlabeled"] * n_documents)

        explained_variance_ratio = None

        if method == "pca":
            # Densify DTM only for PCA
            dtm_dense = session.feature_matrix.toarray() if issparse(session.feature_matrix) else session.feature_matrix
            model = PCA(n_components=n_components, random_state=random_state)
            coords = model.fit_transform(dtm_dense)
            explained_variance_ratio = model.explained_variance_ratio_.tolist()

        elif method == "tsne":
            if perplexity >= n_documents:
                raise ValueError(f"perplexity ({perplexity}) must be strictly less than n_documents ({n_documents}).")
            # Densify DTM only for t-SNE; use sklearn TSNE standard defaults
            dtm_dense = session.feature_matrix.toarray() if issparse(session.feature_matrix) else session.feature_matrix
            model = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                random_state=random_state
            )
            coords = model.fit_transform(dtm_dense)

        elif method == "umap":
            effective_n_neighbors = min(n_neighbors, n_documents - 1) if n_documents > 1 else 1
            if effective_n_neighbors < 2:
                effective_n_neighbors = 2
            
            # Pass sparse matrix directly to UMAP without densifying
            model = umap.UMAP(
                n_components=n_components,
                n_neighbors=effective_n_neighbors,
                random_state=random_state
            )
            coords = model.fit_transform(session.feature_matrix)

        else:
            raise ValueError(f"Unsupported method '{method}'. Must be 'pca', 'tsne', or 'umap'.")

        # Store complete 2D/ND embedding array in session.artifacts
        artifact_key = f"reduced_{method}"
        session.artifacts[artifact_key] = coords

        # Build mandatory 2D scatter plot colored by document category for session.pending_figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if n_components >= 2:
            x_coords = coords[:, 0]
            y_coords = coords[:, 1]
            ax_xlabel = "PC 1" if method == "pca" else "Dimension 1"
            ax_ylabel = "PC 2" if method == "pca" else "Dimension 2"
        else:
            x_coords = coords[:, 0]
            y_coords = np.zeros(n_documents)
            ax_xlabel = "PC 1" if method == "pca" else "Dimension 1"
            ax_ylabel = "Constant (0)"

        df_plot = pd.DataFrame({
            "x": x_coords,
            "y": y_coords,
            "category": labels
        })

        sns.scatterplot(
            data=df_plot,
            x="x",
            y="y",
            hue="category",
            palette="Set2",
            s=80,
            ax=ax
        )

        ax.set_title(f"{method.upper()} Dimensionality Reduction ({n_components}D)")
        ax.set_xlabel(ax_xlabel)
        ax.set_ylabel(ax_ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Set figure on session.pending_figure (harness will clear and render automatically)
        session.pending_figure = fig
        plt.close(fig)

        result_id = session.next_result_id(f"reduce_{method}")
        summary = {
            "result_id": result_id,
            "method": method,
            "n_components": n_components,
            "n_documents": n_documents,
            "coordinates_sample": coords[:5].tolist()
        }

        if explained_variance_ratio is not None:
            summary["explained_variance_ratio"] = [round(v, 4) for v in explained_variance_ratio]

        # full_report contains DataFrame of reduced 2D coordinates and category labels
        df_report = pd.DataFrame({
            "doc_id": list(range(n_documents)),
            "dim1": coords[:, 0],
            "dim2": coords[:, 1] if n_components >= 2 else 0.0,
            "category": labels
        })

        session.store_result(
            tool_name="reduce_dimensions_tool",
            args={
                "method": method,
                "n_components": n_components,
                "random_state": random_state,
                "perplexity": perplexity,
                "n_neighbors": n_neighbors
            },
            summary=summary,
            full_report=df_report
        )

        return summary

    return [reduce_dimensions_tool]
