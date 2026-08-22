import pandas as pd


def load_data(filepath):
    """
    Load a CSV file into a pandas DataFrame.
    """
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {filepath}")
    import pytest

from src.data_loader import load_data


def test_load_data():
    df = load_data("data/sample.csv")

    assert len(df) == 3
    assert "name" in df.columns


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("data/does_not_exist.csv")