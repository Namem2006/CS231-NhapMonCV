import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import CONTRACT_VERSION


def write_case(path, shape=(40, 40, 40), seed=0, tumour=True):
    """Synthetic preprocessed case: 2 channels, a bright ball as the tumour."""
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(2, *shape)).astype(np.float32)
    mask = np.zeros((1, *shape), np.uint8)
    if tumour:
        z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
        ball = (z - 20) ** 2 + (y - 18) ** 2 + (x - 22) ** 2 <= 36
        mask[0][ball] = 1
        image[:, ball] += 3.0
    np.savez_compressed(path, contract_version=np.array(CONTRACT_VERSION), image=image, mask=mask,
                        spacing=np.ones(3), origin=np.zeros(3), direction=np.eye(3).ravel(),
                        normalization_mean=np.float64(0), normalization_std=np.float64(1))


@pytest.fixture
def synthetic_data(tmp_path):
    """Metadata CSV + npz directory: 4 train, 2 val, 2 test cases."""
    npz = tmp_path / "npz"
    npz.mkdir()
    rows = []
    for index, split in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 2):
        case_id = f"DUKE_{index:03d}"
        write_case(npz / f"{case_id}.npz", seed=index)
        rows.append({"patient_id": case_id, "dataset": "DUKE", "tumor_subtype": "Luminal", "split": split})
    csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, npz
