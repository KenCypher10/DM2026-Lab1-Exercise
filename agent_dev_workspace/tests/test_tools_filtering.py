import pytest
import numpy as np
import pandas as pd
from scipy.sparse import issparse, csr_matrix
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_filtering import make_tools as make_filtering_tools

def test_variance_filter_tool_known_answer_5():
    session = SessionState()
    
    # Load dataset
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    # Build DTM
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})
    
    # Save a copy of the original sparse DTM before filtering
    original_dtm = session.feature_matrix.copy()
    
    # Run variance_filter_tool with threshold 0.15
    filtering_tools = make_filtering_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")
    result = variance_filter_tool.invoke({"threshold": 0.15})
    
    # Assert return summary details
    assert result["original_terms"] == 5
    assert result["retained_terms"] == 4
    assert result["removed_terms_count"] == 1
    
    # Assert session updates: matrix shape (8, 4), sparse, and retained names in original order
    assert issparse(session.feature_matrix)
    assert session.feature_matrix.shape == (8, 4)
    assert session.feature_names == ["alpha", "beta", "delta", "gamma"]
    
    # Verify that filtered matrix equals columns [0, 2, 3, 4] of original_dtm
    expected_matrix = original_dtm[:, [0, 2, 3, 4]]
    assert np.array_equal(session.feature_matrix.toarray(), expected_matrix.toarray())
    
    # Verify stored full_report contains all five terms, including 'always'
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert len(full_report) == 5
    
    report_dict = dict(zip(full_report["term"], full_report["variance"]))
    expected_variances = {
        "alpha": 1.1875,
        "always": 0.109375,
        "beta": 0.234375,
        "delta": 0.25,
        "gamma": 1.109375
    }
    for term, expected_var in expected_variances.items():
        assert pytest.approx(report_dict[term], abs=1e-4) == expected_var

def test_variance_filter_tool_threshold_zero_constant_column():
    session = SessionState()
    
    # Manually populate session state with a custom sparse matrix:
    # Column 'constant': [5, 5, 5, 5] (nonzero constant column, variance = 0.0)
    # Column 'varying':  [1, 2, 3, 4] (variance > 0.0)
    matrix_data = np.array([
        [5, 1],
        [5, 2],
        [5, 3],
        [5, 4]
    ], dtype=np.int64)
    
    session.feature_matrix = csr_matrix(matrix_data)
    session.feature_names = ["constant", "varying"]
    
    filtering_tools = make_filtering_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")
    
    result = variance_filter_tool.invoke({"threshold": 0.0})
    
    assert result["retained_terms"] == 2
    assert result["removed_terms_count"] == 0
    assert session.feature_matrix.shape == (4, 2)
    assert session.feature_names == ["constant", "varying"]
    
    # Verify variance of constant column is exactly 0.0 in full_report
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    report_dict = dict(zip(full_report["term"], full_report["variance"]))
    
    assert report_dict["constant"] == 0.0
    assert report_dict["varying"] > 0.0

def test_pearson_filter_tool_known_answer_6():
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
    
    original_dtm = session.feature_matrix.copy()
    
    filtering_tools = make_filtering_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")
    
    # Run with target_class="catB" and threshold=0.7
    result = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.7})
    
    assert result["retained_terms"] == 3
    assert result["removed_terms_count"] == 2
    
    # Retained terms in original column order: beta (idx 2), delta (idx 3), gamma (idx 4)
    assert issparse(session.feature_matrix)
    assert session.feature_matrix.shape == (8, 3)
    assert session.feature_names == ["beta", "delta", "gamma"]
    
    # Verify matrix matches columns [2, 3, 4] of original_dtm
    expected_matrix = original_dtm[:, [2, 3, 4]]
    assert np.array_equal(session.feature_matrix.toarray(), expected_matrix.toarray())
    
    # Verify signed Pearson r in stored full_report against Known Answer 6
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert len(full_report) == 5
    
    report_dict = dict(zip(full_report["term"], full_report["pearson_r"]))
    expected_r = {
        "alpha": -0.6882,
        "always": 0.3780,
        "beta": -0.7746,
        "delta": 1.0000,
        "gamma": 0.8307
    }
    for term, exp_r in expected_r.items():
        assert pytest.approx(report_dict[term], abs=1e-3) == exp_r

def test_pearson_filter_tool_constant_column():
    session = SessionState()
    
    # Custom matrix with a constant column and a varying column across two target classes
    matrix_data = np.array([
        [10, 1],
        [10, 0],
        [10, 1],
        [10, 0]
    ], dtype=np.int64)
    
    session.feature_matrix = csr_matrix(matrix_data)
    session.feature_names = ["constant", "varying"]
    session.set_labels(["catA", "catA", "catB", "catB"])
    
    filtering_tools = make_filtering_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")
    
    result = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})
    
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    report_dict = dict(zip(full_report["term"], full_report["pearson_r"]))
    
    # Constant column must have correlation 0.0
    assert report_dict["constant"] == 0.0
