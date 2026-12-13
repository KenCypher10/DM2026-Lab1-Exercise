import pytest
import pandas as pd
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools

def test_inspect_data_tool_no_mutation_and_truncation():
    # Fresh session state for inspect_data_tool test
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    df_before = session.dataframe.copy(deep=True)
    
    data_tools = make_tools(session)
    inspect_data_tool = next(t for t in data_tools if t.name == "inspect_data_tool")
    
    result = inspect_data_tool.invoke({"n": 3, "max_chars": 10})
    
    assert result["total_rows"] == 8
    assert result["inspected_rows"] == 3
    assert len(result["preview"]) == 3
    assert result["preview"][0]["text"].endswith("...")
    assert len(result["preview"][0]["text"]) == 13
    
    pd.testing.assert_frame_equal(session.dataframe, df_before)


def test_check_missing_tool_known_answer_2():
    # Fresh session state for check_missing_tool test against fixture
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    df_before = session.dataframe.copy(deep=True)
    
    data_tools = make_tools(session)
    check_missing_tool = next(t for t in data_tools if t.name == "check_missing_tool")
    
    # Assert against Known Answer 2 in TEST_FIXTURE.md (1 missing row at index 7)
    result = check_missing_tool.invoke({"text_column": "text"})
    
    assert result["total_rows"] == 8
    assert result["missing_count"] == 1
    assert result["missing_indices"] == [7]
    assert result["has_missing"] is True
    
    pd.testing.assert_frame_equal(session.dataframe, df_before)


def test_check_missing_tool_edge_cases():
    # Fresh session testing NaN, empty string, and whitespace-only strings
    session = SessionState()
    
    session.dataframe = pd.DataFrame({
        "text": ["valid text", None, "", "   \t\n", "another valid"],
        "category_name": ["catA", "catA", "catB", "catB", "catA"]
    })
    
    df_before = session.dataframe.copy(deep=True)
    
    data_tools = make_tools(session)
    check_missing_tool = next(t for t in data_tools if t.name == "check_missing_tool")
    
    result = check_missing_tool.invoke({"text_column": "text"})
    
    assert result["total_rows"] == 5
    assert result["missing_count"] == 3
    assert result["missing_indices"] == [1, 2, 3]
    assert result["has_missing"] is True
    
    pd.testing.assert_frame_equal(session.dataframe, df_before)


def test_check_duplicates_tool_known_answer_3_nodrop():
    # Fresh session testing check_duplicates_tool (drop=False)
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    df_before = session.dataframe.copy(deep=True)
    
    data_tools = make_tools(session)
    check_duplicates_tool = next(t for t in data_tools if t.name == "check_duplicates_tool")
    
    # Assert against Known Answer 3 (1 duplicate found, row 6)
    result = check_duplicates_tool.invoke({"drop": False})
    
    assert result["total_rows_before"] == 8
    assert result["duplicate_count"] == 1
    assert result["duplicate_indices"] == [6]
    assert result["dropped"] is False
    assert result["total_rows_after"] == 8
    
    # Assert session.dataframe was NOT modified when drop=False
    pd.testing.assert_frame_equal(session.dataframe, df_before)


def test_check_duplicates_tool_known_answer_3_drop():
    # Fresh session testing check_duplicates_tool (drop=True)
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    # Simulate an existing DTM state and count_vectorizer artifact before dropping duplicates
    session.feature_matrix = "mock_matrix"
    session.feature_names = ["mock", "features"]
    session.artifacts["count_vectorizer"] = "mock_vectorizer"
    
    data_tools = make_tools(session)
    check_duplicates_tool = next(t for t in data_tools if t.name == "check_duplicates_tool")
    
    # Assert against Known Answer 3 with drop=True:
    # keep=False drops BOTH row 5 and row 6 ("always gamma delta"), leaving exactly 6 rows!
    result = check_duplicates_tool.invoke({"drop": True})
    
    assert result["total_rows_before"] == 8
    assert result["duplicate_count"] == 1
    assert result["dropped"] is True
    assert result["total_rows_after"] == 6
    assert len(session.dataframe) == 6
    
    # Assert stale DTM state and count_vectorizer artifact were invalidated
    assert session.feature_matrix is None
    assert session.feature_names is None
    assert "count_vectorizer" not in session.artifacts
    
    # Assert session labels are aligned with remaining 6 rows
    assert session.labels is not None
    assert len(session.labels) == 6
    assert (session.labels == session.dataframe["category_name"].values).all()


def test_check_duplicates_tool_invalid_subset():
    session = SessionState()
    session.dataframe = pd.DataFrame({"text": ["a", "b"], "label": [1, 2]})
    
    data_tools = make_tools(session)
    check_duplicates_tool = next(t for t in data_tools if t.name == "check_duplicates_tool")
    
    with pytest.raises(ValueError, match="non_existent_column"):
        check_duplicates_tool.invoke({"subset": ["non_existent_column"]})
