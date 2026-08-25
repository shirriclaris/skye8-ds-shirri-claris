import pandas as pd
import pytest

from src.data_loader import load_data


def test_load_data(tmp_path):
    sample_file = tmp_path / "sample.csv"

    sample_data = pd.DataFrame({
        "name": ["A", "B", "C"],
        "score": [10, 20, 30]
    })

    sample_data.to_csv(sample_file, index=False)

    df = load_data(sample_file)

    assert len(df) == 3
    assert "name" in df.columns
    assert "score" in df.columns


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("data/does_not_exist.csv")