"""Score saved feature vectors locally. The included vectors test model loading only."""

from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
from frozen import predict


def check(folder, inputs=None):
    meta = json.loads((folder / "spot-forest.json").read_text())
    path = folder / "spot-forest.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Model checksum mismatch")
    features = json.loads((folder / "features.json").read_text())["names"]
    test = json.loads((folder / "example.json").read_text())
    with np.load(path, allow_pickle=False) as f:
        model = dict(f)
    actual = predict(np.array(test["features"]), model)
    np.testing.assert_allclose(actual, test["scores"], atol=1e-8)
    print("Model integrity and example scores verified.")
    if inputs is None:
        return
    batch = np.load(inputs, allow_pickle=False)
    if (
        batch.ndim != 2
        or batch.shape[1] != len(features)
        or not np.isfinite(batch).all()
    ):
        raise ValueError("Expected a finite matrix of complete 66-feature rows")
    print(json.dumps({"scores": predict(batch, model).tolist()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    check(args.folder, args.features)
