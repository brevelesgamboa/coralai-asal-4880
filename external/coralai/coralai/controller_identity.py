"""Shared canonical deployed-controller identity, independent of local registry IDs."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


@lru_cache(maxsize=1)
def display_architecture():
    # Reuse the recorded measurement specification, including sensing layout.
    spec = Path(__file__).resolve().parents[3] / 'configs/shared_three_mode/secondary_measurements.json'
    return json.loads(spec.read_text())['controller']['architecture']


def controller_signature(weights, biases, architecture):
    """Identity of deployed affine contents, with explicit shapes and layout."""
    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        require(value.dtype.kind in "fiu" and np.isfinite(value).all(), "Invalid controller numbers")
        result = value.astype("<f4")
        require(np.array_equal(value.astype(np.float64), result.astype(np.float64)), "Controller values lose deployed float32 precision")
        result[result == 0] = 0.  # Canonicalize signed zero.
        return np.ascontiguousarray(result)
    w, b = array(weights), array(biases)
    if w.ndim == 3 and w.shape[0] == 1:
        w = w[0]
    n_in, n_out = architecture["n_inputs"], architecture["n_outputs"]
    require(w.shape == (n_out, n_in), "Incorrect deployed weight shape")
    require(b.shape in ((n_out,), (n_out, 1), (1, n_out, 1)), "Incorrect deployed bias shape")
    b = b.reshape(n_out)
    header = {"architecture": architecture, "W_shape": list(w.shape), "b_shape": list(b.shape), "dtype": "little_endian_float32"}
    return hashlib.sha256(canonical(header) + b"\0" + w.tobytes() + b.tobytes()).hexdigest()


class SignatureCache:
    """Reuse signatures for unchanged tensor objects across append/compaction.

    Evolver replaces deployed tensors rather than editing them. Tensor version
    counters also invalidate cached entries if an in-place edit occurs.
    Retaining references prevents Python object-ID reuse from aliasing contents.
    """
    def __init__(self):
        self.entries = {}
        self.computations = 0

    def mapping(self, weights, biases):
        current, result = {}, {}
        for i, (w, b) in enumerate(zip(weights, biases)):
            key = (id(w), getattr(w, '_version', None), id(b), getattr(b, '_version', None))
            saved = self.entries.get(key)
            # Non-tensor arrays have no mutation version; hash them each call.
            if saved is None or key[1] is None or key[3] is None:
                signature = controller_signature(w, b, display_architecture())
                self.computations += 1
                saved = (w, b, signature)
            current[key] = saved
            result[i] = saved[2]
        if len(weights) != len(biases):
            raise ValueError('Controller weight/bias registry lengths differ')
        self.entries = current
        return result
