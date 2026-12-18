"""Dataset table and train / val / test split.

MAMA-MIA has 1506 cases. The 26 cases without a tumour subtype are dropped (1480 remain).
The official MAMA-MIA test list is kept as the test split (300 cases). The validation split is
15% of the official training cases, stratified by (tumour subtype, source dataset), seed 42.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_SUBTYPE_MAPPING = {
    "luminal": "Luminal", "luminal_a": "Luminal", "luminal_b": "Luminal", "Luminal": "Luminal",
    "triple_negative": "Triple Negative", "Triple Negative": "Triple Negative",
    "her2_enriched": "HER2-enriched", "HER2-enriched": "HER2-enriched",
    "her2_pure": "HER2-pure", "HER2-pure": "HER2-pure",
}
KEEP_COLUMNS = ["patient_id", "dataset", "tumor_subtype", "split"]


def load_and_filter_clinical_data(clinical_excel_path, sheet_name="dataset_info"):
    """Map subtypes to four classes and drop cases whose subtype is missing."""
    frame = pd.read_excel(clinical_excel_path, sheet_name=sheet_name)
    mapped = frame["tumor_subtype"].map(
        lambda x: RAW_SUBTYPE_MAPPING.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan)
    frame = frame.assign(tumor_subtype=mapped).dropna(subset=["tumor_subtype"])
    return frame.reset_index(drop=True)


def parse_official_splits(splits_csv_path):
    """Return {patient_id: 'train' | 'test'} from the official MAMA-MIA train_test_splits.csv."""
    frame = pd.read_csv(splits_csv_path)
    result = {}
    if {"train_split", "test_split"}.issubset(frame.columns):
        for name, label in (("train_split", "train"), ("test_split", "test")):
            for patient in frame[name].dropna().astype(str).str.strip():
                if patient:
                    result[patient] = label
    elif {"patient_id", "split"}.issubset(frame.columns):
        for _, row in frame.iterrows():
            result[str(row["patient_id"]).strip()] = str(row["split"]).strip().lower()
    else:
        raise ValueError(f"Unrecognised columns in {splits_csv_path}: {list(frame.columns)}")
    return result


def make_splits(clinical, official, val_ratio=0.15, seed=42):
    """Keep the official test set; split the official train set into train and val (stratified)."""
    from sklearn.model_selection import train_test_split

    frame = clinical.copy()
    frame["official_split"] = frame["patient_id"].map(lambda p: official.get(str(p), "train"))
    train_val = frame[frame.official_split == "train"].copy()
    test = frame[frame.official_split == "test"].copy()
    test["split"] = "test"
    strata = train_val["tumor_subtype"].astype(str) + "__" + train_val["dataset"].astype(str)
    stratify = strata if strata.value_counts().min() >= 2 else train_val["tumor_subtype"]
    train_idx, val_idx = train_test_split(train_val.index, test_size=val_ratio,
                                          random_state=seed, stratify=stratify)
    train_val.loc[train_idx, "split"] = "train"
    train_val.loc[val_idx, "split"] = "val"
    merged = pd.concat([train_val, test]).sort_values("patient_id").reset_index(drop=True)
    return merged[[c for c in KEEP_COLUMNS if c in merged.columns]]


def build_split_table(clinical_excel, official_splits_csv, output_csv, val_ratio=0.15, seed=42):
    table = make_splits(load_and_filter_clinical_data(clinical_excel),
                        parse_official_splits(official_splits_csv), val_ratio, seed)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)
    return table
