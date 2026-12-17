import numpy as np
import pandas as pd

from src.data.splits import load_and_filter_clinical_data, make_splits, parse_official_splits


def clinical_table(n=200):
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "patient_id": [f"P{i:04d}" for i in range(n)],
        "dataset": rng.choice(["DUKE", "ISPY2"], n),
        "tumor_subtype": rng.choice(["Luminal", "Triple Negative", "HER2-enriched"], n)})


def test_official_test_set_is_kept_and_val_is_15_percent_of_train():
    clinical = clinical_table()
    official = {pid: ("test" if i % 4 == 0 else "train") for i, pid in enumerate(clinical.patient_id)}
    table = make_splits(clinical, official, val_ratio=0.15, seed=42)
    test_ids = {p for p, s in official.items() if s == "test"}
    assert set(table.loc[table.split == "test", "patient_id"]) == test_ids
    n_train_val = (table.split != "test").sum()
    assert abs((table.split == "val").sum() - 0.15 * n_train_val) <= 1
    assert table.patient_id.is_unique and len(table) == len(clinical)
    again = make_splits(clinical, official, val_ratio=0.15, seed=42)
    assert table.equals(again)        # deterministic for a fixed seed


def test_cases_without_subtype_are_dropped(tmp_path):
    path = tmp_path / "clinical.xlsx"
    pd.DataFrame({"patient_id": ["A", "B", "C"], "dataset": ["DUKE"] * 3,
                  "tumor_subtype": ["luminal_a", None, "triple_negative"]}).to_excel(
        path, sheet_name="dataset_info", index=False)
    frame = load_and_filter_clinical_data(path)
    assert list(frame.patient_id) == ["A", "C"]
    assert list(frame.tumor_subtype) == ["Luminal", "Triple Negative"]


def test_official_split_csv_formats(tmp_path):
    path = tmp_path / "official.csv"
    pd.DataFrame({"train_split": ["A", "B"], "test_split": ["C", None]}).to_csv(path, index=False)
    assert parse_official_splits(path) == {"A": "train", "B": "train", "C": "test"}
