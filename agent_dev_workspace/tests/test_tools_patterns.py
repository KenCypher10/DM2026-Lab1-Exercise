import pytest
import pandas as pd
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_patterns import make_tools

def parse_items(pattern_str: str) -> set:
    """Helper to parse a PAMI tab/space-separated pattern string into a set of item strings."""
    return set(pattern_str.strip().split())

def test_mine_patterns_known_answers_17_and_20():
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    pattern_tools = make_tools(session)
    mine_patterns_tool = next(t for t in pattern_tools if t.name == "mine_patterns_tool")
    
    # 1. Known Answer 17: tfidf + fpgrowth
    # catA -> {alpha} support 3 (min_sup 1-3)
    res_catA = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 2
    })
    assert res_catA["pattern_count"] == 1
    assert parse_items(res_catA["patterns"][0]["pattern"]) == {"alpha"}
    assert res_catA["patterns"][0]["support"] == 3
    
    # catB -> {gamma} support 4 (min_sup 1-4)
    res_catB = mine_patterns_tool.invoke({
        "category_name": "catB",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 2
    })
    assert res_catB["pattern_count"] == 1
    assert parse_items(res_catB["patterns"][0]["pattern"]) == {"gamma"}
    assert res_catB["patterns"][0]["support"] == 4
    
    # 2. Known Answer 20: tfidf + topk (algorithm="topk", k=1)
    res_topk = mine_patterns_tool.invoke({
        "category_name": "catB",
        "filtering_method": "tfidf",
        "algorithm": "topk",
        "k": 1
    })
    assert res_topk["pattern_count"] == 1
    assert parse_items(res_topk["patterns"][0]["pattern"]) == {"gamma"}
    assert res_topk["patterns"][0]["support"] == 4
    
    # 3. Known Answer 20: tfidf + maxfpgrowth returns 0 patterns (both min_sup=1 and min_sup=4)
    res_max = mine_patterns_tool.invoke({
        "category_name": "catB",
        "filtering_method": "tfidf",
        "algorithm": "maxfpgrowth",
        "min_sup": 1
    })
    assert res_max["pattern_count"] == 0
    assert res_max["patterns"] == []
    
    # Verify stored full_report is empty DataFrame with pattern and support columns
    stored_record = session.results_store[res_max["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert full_report.empty
    assert list(full_report.columns) == ["pattern", "support"]

def test_mine_patterns_zero_terms_survived_fixture():
    session = SessionState()
    
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    pattern_tools = make_tools(session)
    mine_patterns_tool = next(t for t in pattern_tools if t.name == "mine_patterns_tool")
    
    # Known Answer 17: variance and term_frequency keep zero terms on sample_fixture.csv
    res_var = mine_patterns_tool.invoke({
        "category_name": "catA",
        "filtering_method": "variance",
        "algorithm": "fpgrowth",
        "min_sup": 1
    })
    assert res_var["pattern_count"] == 0
    assert res_var["note"] == "no terms survived filtering"
    
    stored_record = session.results_store[res_var["result_id"]]
    full_report = stored_record["full_report"]
    assert isinstance(full_report, pd.DataFrame)
    assert full_report.empty
    assert list(full_report.columns) == ["pattern", "support"]

def test_mine_patterns_all_three_algorithms_multi_item_mining():
    session = SessionState()
    
    # Synthetic dataset with multiple non-stopword items per document:
    # 'apple' appears 4 times, 'banana' appears 3 times, 'orange' appears 3 times.
    data = pd.DataFrame({
        "text": [
            "apple banana orange",
            "apple banana orange",
            "apple banana",
            "apple orange"
        ],
        "category_name": ["fruit", "fruit", "fruit", "fruit"]
    })
    session.dataframe = data
    
    pattern_tools = make_tools(session)
    mine_patterns_tool = next(t for t in pattern_tools if t.name == "mine_patterns_tool")
    
    # Test 1: FPGrowth (min_sup=2) -> discovers multiple itemsets including combinations
    res_fp = mine_patterns_tool.invoke({
        "category_name": "fruit",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 2
    })
    assert res_fp["pattern_count"] > 0
    patterns_map = {frozenset(parse_items(p["pattern"])): p["support"] for p in res_fp["patterns"]}
    assert patterns_map[frozenset(["apple"])] == 4
    assert patterns_map[frozenset(["apple", "banana"])] == 3
    
    # Test 2: FAE (topk) with k=1 -> unambiguously returns top pattern {apple} (support 4) avoiding ties
    res_topk = mine_patterns_tool.invoke({
        "category_name": "fruit",
        "filtering_method": "tfidf",
        "algorithm": "topk",
        "k": 1
    })
    assert res_topk["pattern_count"] == 1
    assert parse_items(res_topk["patterns"][0]["pattern"]) == {"apple"}
    assert res_topk["patterns"][0]["support"] == 4
    
    # Test 3: MaxFPGrowth with min_sup=2 -> discovers maximal frequent itemset {apple, banana, orange} (support 2)
    res_max = mine_patterns_tool.invoke({
        "category_name": "fruit",
        "filtering_method": "tfidf",
        "algorithm": "maxfpgrowth",
        "min_sup": 2
    })
    assert res_max["pattern_count"] > 0
    max_patterns_map = {frozenset(parse_items(p["pattern"])): p["support"] for p in res_max["patterns"]}
    assert max_patterns_map[frozenset(["apple", "banana", "orange"])] == 2
