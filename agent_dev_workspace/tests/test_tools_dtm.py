import pytest
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools

def test_build_dtm_tool_known_answer_4():
    # 1. Single session object shared across steps
    session = SessionState()
    
    # 2. Load premade load_dataset_tool to load sample fixture
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    # 3. Instantiate build_dtm_tool from student's tools_dtm.py
    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    
    # 4. Invoke build_dtm_tool with default settings
    result = build_dtm_tool.invoke({})
    
    # 5. Assert returned values against Known Answer 4 in TEST_FIXTURE.md
    assert result["n_documents"] == 8
    assert result["n_terms"] == 5
    assert result["non_zero"] == 21
    assert result["total_elements"] == 40
    assert pytest.approx(result["sparsity_pct"], abs=1e-3) == 47.5
    
    # 6. Assert session state updates and check matrix sparsity via issparse
    assert session.feature_matrix is not None
    assert issparse(session.feature_matrix)
    assert session.feature_matrix.shape == (8, 5)
    assert session.feature_names == ["alpha", "always", "beta", "delta", "gamma"]
    assert "count_vectorizer" in session.artifacts

def test_term_frequency_tool_known_answer_14():
    # Fresh session for isolated state
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    dtm_tools = make_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    term_frequency_tool = next(t for t in dtm_tools if t.name == "term_frequency_tool")
    
    # Must build DTM first
    build_dtm_tool.invoke({})
    
    # Test top_n=2 request
    result = term_frequency_tool.invoke({"top_n": 2})
    
    # Check top_n=2 summary ordering and values (always and gamma both 7, sorted alphabetically on tie)
    top_terms = result["top_terms"]
    assert list(top_terms.keys()) == ["always", "gamma"]
    assert top_terms["always"] == 7
    assert top_terms["gamma"] == 7
    
    # Verify stored full_report in session.results_store
    stored_record = session.results_store[result["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    
    # Convert full_report to a dict mapping term -> frequency against Known Answer 14
    freq_dict = dict(zip(full_report["term"], full_report["frequency"]))
    expected_freqs = {
        "alpha": 6,
        "always": 7,
        "beta": 3,
        "delta": 4,
        "gamma": 7
    }
    for term, count in expected_freqs.items():
        assert freq_dict[term] == count
        
    # Verify top_n < 1 raises ValueError
    with pytest.raises(ValueError):
        term_frequency_tool.invoke({"top_n": 0})
