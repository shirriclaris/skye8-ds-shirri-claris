import pandas as pd


def load_data(filepath):
    """
    Load a CSV file into a pandas DataFrame.
    """
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {filepath}")