from src.data_loader import load_data


def test_load_data_exists():
    assert load_data is not None