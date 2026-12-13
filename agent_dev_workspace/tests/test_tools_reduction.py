import pytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_reduction import make_tools as make_reduction_tools

def setup_fixture_session():
    """Helper to initialize SessionState and load sample_fixture.csv with DTM built."""
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})
    return session

def verify_figure_scatter_points(fig: plt.Figure, expected_count: int = 8):
    """Helper to verify that session.pending_figure contains expected scatter plot points."""
    assert fig is not None
    assert isinstance(fig, plt.Figure)
    ax = fig.axes[0]
    collections = [c for c in ax.collections if hasattr(c, "get_offsets")]
    assert len(collections) > 0
    total_offsets = sum(len(c.get_offsets()) for c in collections)
    assert total_offsets == expected_count

def test_reduce_dimensions_pca_known_answer_7():
    session = setup_fixture_session()
    reduction_tools = make_reduction_tools(session)
    reduce_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")
    
    # Known Answer 7: PCA n_components=2
    result = reduce_tool.invoke({"method": "pca", "n_components": 2})
    
    assert result["method"] == "pca"
    assert result["n_components"] == 2
    assert result["n_documents"] == 8
    
    # Assert explained_variance_ratio [0.7532, 0.1965] against Known Answer 7
    expected_evr = [0.7532, 0.1965]
    for actual, expected in zip(result["explained_variance_ratio"], expected_evr):
        assert pytest.approx(actual, abs=1e-3) == expected
        
    coords = session.artifacts["reduced_pca"]
    assert coords.shape == (8, 2)
    assert np.all(np.isfinite(coords))
    
    # Known Answer 7 coordinates allowing sign flip per eigenvector component
    expected_coords = np.array([
        [2.3669, 0.8871],
        [1.7039, 0.2642],
        [1.0408, -0.3587],
        [-2.0759, 1.0129],
        [-1.4554, 0.3405],
        [-0.8349, -0.3319],
        [-0.8349, -0.3319],
        [0.0894, -1.4822]
    ])
    
    for col in range(2):
        col_actual = coords[:, col]
        col_expected = expected_coords[:, col]
        assert np.allclose(col_actual, col_expected, atol=1e-3) or np.allclose(col_actual, -col_expected, atol=1e-3)

    verify_figure_scatter_points(session.pending_figure, 8)
    
    # Verify full_report preserves original label order and matches full 2D stored embedding
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert len(full_report) == 8
    expected_labels = ["catA", "catA", "catA", "catB", "catB", "catB", "catB", "catA"]
    assert full_report["category"].tolist() == expected_labels
    assert np.allclose(full_report[["dim1", "dim2"]].values, coords)

def test_reduce_dimensions_tsne_fixture_output_properties():
    """Check t-SNE outputs using the Known Answer 8 fixture settings."""
    session = setup_fixture_session()
    reduce_tool = next(
        tool for tool in make_reduction_tools(session)
        if tool.name == "reduce_dimensions_tool"
    )

    result = reduce_tool.invoke({
        "method": "tsne",
        "n_components": 2,
        "perplexity": 2,
        "random_state": 42,
    })

    assert result["method"] == "tsne"
    assert result["n_components"] == 2
    assert result["n_documents"] == 8

    coords = session.artifacts["reduced_tsne"]
    assert coords.shape == (8, 2)
    assert np.isfinite(coords).all()

    full_report = session.results_store[result["result_id"]]["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert full_report["category"].tolist() == [
        "catA", "catA", "catA", "catB", "catB", "catB", "catB", "catA"
    ]
    np.testing.assert_allclose(full_report[["dim1", "dim2"]].to_numpy(), coords)
    verify_figure_scatter_points(session.pending_figure, 8)
    
def test_reduce_dimensions_umap_known_answer_9():
    session = setup_fixture_session()
    reduction_tools = make_reduction_tools(session)
    reduce_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")
    
    # Known Answer 9: UMAP n_neighbors=3, random_state=42
    result = reduce_tool.invoke({
        "method": "umap",
        "n_components": 2,
        "n_neighbors": 3,
        "random_state": 42
    })
    
    coords = session.artifacts["reduced_umap"]
    assert coords.shape == (8, 2)
    assert np.all(np.isfinite(coords))
    
    expected_coords = np.array([
        [6.6811, -6.8218],
        [6.9907, -7.2245],
        [7.7022, -7.3712],
        [10.2228, -6.2310],
        [9.8759, -5.6537],
        [9.3831, -6.5748],
        [9.2153, -5.8297],
        [8.5860, -7.2622]
    ])
    assert np.allclose(coords, expected_coords, atol=0.5)
    
    verify_figure_scatter_points(session.pending_figure, 8)
    
    # Compare full_report[["dim1", "dim2"]] with full stored embedding
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    expected_labels = ["catA", "catA", "catA", "catB", "catB", "catB", "catB", "catA"]
    assert full_report["category"].tolist() == expected_labels
    assert np.allclose(full_report[["dim1", "dim2"]].values, coords)

def test_reduce_dimensions_mismatched_label_count_raises():
    session = setup_fixture_session()
    reduction_tools = make_reduction_tools(session)
    reduce_tool = next(t for t in reduction_tools if t.name == "reduce_dimensions_tool")
    
    # Set session.labels with wrong length (5 instead of 8)
    session.labels = np.array(["catA", "catA", "catB", "catB", "catA"])
    
    with pytest.raises(ValueError, match="session.labels length"):
        reduce_tool.invoke({"method": "pca"})
