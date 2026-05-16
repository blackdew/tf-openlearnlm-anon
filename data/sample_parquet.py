#!/usr/bin/env python
"""Resample rows from a parquet file with replacement."""
import argparse
import pyarrow.parquet as pq
import pyarrow as pa
import random
import numpy as np

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_file", required=True, help="Input parquet file path")
    p.add_argument("--output_file", required=True, help="Output parquet file path")
    p.add_argument("--sample_size", type=int, required=True, help="Number of samples to extract")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return p.parse_args()

def main():
    args = get_args()
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Read the input parquet file
    print(f"Reading {args.input_file}...")
    table = pq.read_table(args.input_file)
    total_rows = len(table)
    
    print(f"Total rows: {total_rows:,}")
    print(f"Sampling {args.sample_size:,} rows with replacement...")
    
    # Sample with replacement
    indices = np.random.choice(total_rows, size=args.sample_size, replace=True)
    
    # Extract sampled rows
    sampled_table = table.take(indices)
    
    # Save the sampled data
    pq.write_table(sampled_table, args.output_file)
    
    print(f"Saved {len(sampled_table):,} sampled rows → {args.output_file}")
    
    # Show some statistics
    print(f"Sample size: {args.sample_size:,}")
    print(f"Original size: {total_rows:,}")
    print(f"Sampling ratio: {args.sample_size/total_rows:.1%}")

if __name__ == "__main__":
    main() 