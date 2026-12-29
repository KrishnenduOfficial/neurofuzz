import numpy as np
import sklearn
import src


def test_version() -> None:
    assert src.__version__ == "0.1.0"


def test_numpy_input_allocation() -> None:
    arr = np.zeros((1, 1024), dtype=np.float32)
    assert arr.shape == (1, 1024)
    assert arr.dtype == np.float32


def test_sklearn_available() -> None:
    assert hasattr(sklearn, "__version__")