"""Independent cross-language feature and inference parity test."""

import io
import subprocess
import sys
from collections import deque
import numpy as np
import onnxruntime as ort
from train import rows


def main(path):
    run = subprocess.check_output(["build/audit", path])
    native = np.loadtxt(io.BytesIO(run), delimiter=",")
    runtime = ort.InferenceSession("ml/alpha.onnx", providers=["CPUExecutionProvider"])
    buffers = {k: deque(maxlen=8) for k in ["BTCUSDT", "ETHUSDT"]}
    expected = []
    for i, (sym, _, feat) in enumerate(rows(path)):
        buf = buffers[sym]
        buf.append(feat)
        prediction = 0
        if len(buf) == 8:
            x = np.asarray(buf, dtype=np.float32)[None]
            prediction = runtime.run(None, {"features": x})[0][0, 0]
        expected.append(feat + [prediction])
        if i + 1 >= len(native):
            break
    np.testing.assert_allclose(native, expected, atol=2e-5, rtol=2e-5)
    print(f"{len(native)} ticks matched Python features and ONNX Runtime")


if __name__ == "__main__":
    main(sys.argv[1])
