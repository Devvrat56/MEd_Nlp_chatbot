import sys
import os
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_base.text_cleaner import TextCleaner

def test_cleaning():
    cleaner = TextCleaner()
    
    # Test cases with different types of noise
    test_text = """
    Breast Cancer Guide
    A Journey Through Your Care
    1
    Mount Carmel
    Mount Carmel’s team of expert physicians.
    Breast Oncology Nurse Navigators are here for you.
     Don’t be afraid to ask questions.
    Table of Contents
    Breast Cancer..........................................4
    What Is Breast Cancer?.....................................4
    Some treat-
    ment of cancer.
    Another sentence that was 
    broken across lines.
    And a sentence ending with and
    next line.
    HER2 / neu status is important.
    ER / PR status too.
    """
    
    cleaned = cleaner.clean_text(test_text)
    print("=== RAW TEXT ===")
    print(test_text)
    print("\n=== CLEANED TEXT ===")
    print(cleaned)
    
    # Assertions
    
    # Standalone headers should be gone
    cleaned_lines = [l.strip() for l in cleaned.split('\n') if l.strip()]
    assert "Mount Carmel" not in cleaned_lines
    assert "Breast Cancer Guide" not in cleaned_lines
    assert "A Journey Through Your Care" not in cleaned_lines
    assert "1" not in cleaned_lines
    
    # TOC should be gone
    assert "Breast Cancer..........................................4" not in cleaned
    assert "What Is Breast Cancer?" not in cleaned
    
    # Inline mention should be KEPT
    assert any("Mount Carmel's team of expert physicians" in l or "Mount Carmel’s team of expert physicians" in l for l in cleaned_lines)
    
    # Bullets should be standardized
    assert "- Don't be afraid" in cleaned or "- Don’t be afraid" in cleaned
    
    # Hyphenation should be fixed
    assert "treatment of cancer" in cleaned
    
    # Broken sentences should be joined
    assert "Another sentence that was broken across lines" in cleaned
    assert "And a sentence ending with and next line" in cleaned
    
    # Terms should be normalized
    assert "HER2/neu" in cleaned
    assert "ER/PR" in cleaned
    
    print("\n✅ All tests passed!")

if __name__ == "__main__":
    test_cleaning()
