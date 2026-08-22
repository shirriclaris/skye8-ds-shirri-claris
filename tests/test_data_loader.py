from src.data_loader import load_data


def test_load_data():
    df = load_data("data/sample.csv")

    assert len(df) == 3
    assert "name" in df.columns