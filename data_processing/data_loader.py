import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """Loads the dataset from a CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please run data collection first.")
    
    # Read CSV with header
    df = pd.read_csv(filepath)
    return df

def get_features_and_labels(df):
    """Separates features (X) and labels (Y)."""
    # The label is the 'target' column, features are the rest
    Y = df['target'].values
    X = df.drop(columns=['target']).values
    return X, Y
