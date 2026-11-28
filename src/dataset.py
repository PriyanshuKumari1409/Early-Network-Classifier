"""
Early Network Classifier - Dataset and Chronological Stream Loader
Handles loading, chronological ordering, and safe splitting of CESNET-TLS22 dataset.
"""

import ast
import json
import os
import numpy as np
import pandas as pd


def load_raw_or_sample_data(sample_csv_path, max_flows=100000):
    """
    Load chronological flows from processed sample or raw CESNET files.
    Ensures flows are sorted in exact chronological / arrival order.
    """
    if not os.path.exists(sample_csv_path):
        raise FileNotFoundError(f"Data file not found at {sample_csv_path}")

    # Read dataset
    df = pd.read_csv(sample_csv_path, nrows=max_flows)

    # Ensure ID or index represents arrival sequence t = 1, ..., T
    if "ID" in df.columns:
        df = df.sort_values(by="ID").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    return df


def select_top_classes_from_warmup(df_warmup, top_n=15):
    """
    Select top service classes using ONLY the warm-up data.
    Rule from project guide:
    'Select 10-20 service classes using only counts in the warm-up data.'
    """
    app_counts = df_warmup["APP"].value_counts()
    top_classes = app_counts.head(top_n).index.tolist()
    return top_classes


def prepare_chronological_splits(df, warmup_size=20000, val_size=20000, test_size=40000, top_n=15):
    """
    Splits the stream chronologically:
    1. Warm-up period: [0 : warmup_size] -> Used for initial training and selecting top classes.
    2. Validation period: [warmup_size : warmup_size + val_size] -> Used for tuning thresholds & weights.
    3. Test period: [warmup_size + val_size : warmup_size + val_size + test_size] -> Strictly for streaming evaluation.

    IMPORTANT: Never randomly reshuffle the stream.
    """
    total_needed = warmup_size + val_size + test_size
    if len(df) < total_needed:
        # Scale proportionally if dataset is smaller
        ratio_warmup = warmup_size / total_needed
        ratio_val = val_size / total_needed
        warmup_size = int(len(df) * ratio_warmup)
        val_size = int(len(df) * ratio_val)
        test_size = len(df) - warmup_size - val_size

    # Split chronologically
    df_warmup_raw = df.iloc[:warmup_size].copy()
    df_val_raw = df.iloc[warmup_size : warmup_size + val_size].copy()
    df_test_raw = df.iloc[warmup_size + val_size : warmup_size + val_size + test_size].copy()

    # Determine top classes strictly from warmup data
    top_classes = select_top_classes_from_warmup(df_warmup_raw, top_n=top_n)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(top_classes)}

    # Filter all splits to top classes
    def filter_and_encode(df_split):
        mask = df_split["APP"].isin(top_classes)
        filtered = df_split[mask].copy().reset_index(drop=True)
        filtered["target"] = filtered["APP"].map(class_to_idx)
        return filtered

    df_warmup = filter_and_encode(df_warmup_raw)
    df_val = filter_and_encode(df_val_raw)
    df_test = filter_and_encode(df_test_raw)

    split_info = {
        "top_classes": top_classes,
        "class_to_idx": class_to_idx,
        "warmup_count": len(df_warmup),
        "val_count": len(df_val),
        "test_count": len(df_test),
    }

    return df_warmup, df_val, df_test, split_info
