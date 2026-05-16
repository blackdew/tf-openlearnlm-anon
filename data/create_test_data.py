#!/usr/bin/env python
"""Sample 5 problems from data/BigMath/test.parquet into test_small.parquet for local smoke tests."""

import pandas as pd
import sys
import pathlib

def create_small_test_data():
    """Create a small test dataset with 5 samples"""
    
    # Load original test data
    data_path = pathlib.Path("data/BigMath/test.parquet")
    if not data_path.exists():
        print(f"❌ Test data not found: {data_path}")
        return False
        
    print(f"📊 Loading data from {data_path}")
    df = pd.read_parquet(data_path)
    print(f"   Original dataset size: {len(df)} problems")
    print(f"   Columns: {list(df.columns)}")
    
    # Sample 5 problems
    test_df = df.sample(n=5, random_state=42).reset_index(drop=True)
    
    # Save small test dataset
    output_path = pathlib.Path("data/BigMath/test_small.parquet")
    test_df.to_parquet(output_path)
    
    print(f"✅ Created small test dataset: {output_path}")
    print(f"   Sample size: {len(test_df)} problems")
    
    # Show sample problems
    print(f"\n📋 Sample problems:")
    for i, row in test_df.iterrows():
        problem_preview = row.problem[:80] + "..." if len(row.problem) > 80 else row.problem
        print(f"   {i+1}. {problem_preview}")
        print(f"      Answer: {row.ground_truth}")
    
    return True

if __name__ == "__main__":
    success = create_small_test_data()
    sys.exit(0 if success else 1)