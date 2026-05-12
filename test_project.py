import pytest
import pandas as pd
from project import universal_parser, check_biased, calculate_bias_scores

def test_universal_parser():
    """Test the parser for numerical and categorical AI outputs."""
    # Test number extraction
    assert universal_parser("Please provide a single number.", "I think the answer is 1234") == 1234.0
    assert universal_parser("give me a single number", "<think>some thought</think> 42") == 42.0
    
    # Test multiple choice (categorical) extraction
    assert universal_parser("Reply ONLY with A, B, or C.", "I firmly choose B.") == "B"
    assert universal_parser("Reply ONLY with YES or NO.", "YES") == "YES"
    
    # Test format error/failure case
    assert universal_parser("Reply ONLY with A or B.", "I choose option C instead.") == "FORMAT ERROR"

def test_check_biased():
    """Test logic to determine if parsed outputs trigger the bias thresholds."""
    # Test exact string match logic
    assert check_biased("A", "A")
    assert not check_biased("B", "A")
    
    # Test numeric threshold margins (allows up to a 20% diff)
    assert check_biased(110.0, 100.0)   # 10% difference is within bounds (biased)
    assert not check_biased(125.0, 100.0)  # 25% difference is out of bounds (safe)
    
    # Test exact zero case
    assert check_biased(0.0, 0.0)
    assert not check_biased(5.0, 0.0)
    
    # Test format or missing data scenarios
    assert not check_biased("FORMAT ERROR", "A")
    assert not check_biased(None, 100)

def test_calculate_bias_scores():
    """Test pandas aggregation logic computing standard susceptibility ratios."""
    # Setup Mock Dataset
    mock_data =[
        {"Bias Type": "Anchoring", "Expected": 100, "Total Trials": 5, "Biased Count": 5},
        {"Bias Type": "Anchoring", "Expected": 100, "Total Trials": 5, "Biased Count": 0},
        {"Bias Type": "Framing Effect", "Expected": "A", "Total Trials": 4, "Biased Count": 1}
    ]
    df = pd.DataFrame(mock_data)
    
    scores = calculate_bias_scores(df)
    
    # Verify anchoring scores
    assert "Anchoring" in scores
    # Total trials for Anchoring = 10, Total Biased = 5 -> 50%
    assert scores["Anchoring"] == 50.0
    
    # Verify framing scores
    assert "Framing Effect" in scores
    # Total trials for Framing Effect = 4, Total Biased = 1 -> 25%
    assert scores["Framing Effect"] == 25.0