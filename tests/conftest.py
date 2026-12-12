import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
ROOT = TESTS.parent
KERNELS = TESTS / "kernels"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS))


def _has_libclang() -> bool:
    try:
        from clang import cindex

        cindex.Index.create()
        return True
    except Exception:
        return False


requires_libclang = pytest.mark.skipif(not _has_libclang(), reason="libclang not installed")


@pytest.fixture
def kernel_path():
    return lambda name: str(KERNELS / name)
