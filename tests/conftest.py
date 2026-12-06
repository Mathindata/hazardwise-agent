import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hwagent import tools  # noqa: E402
from hwagent.backends import CachedBackend  # noqa: E402

TEST_DATA = Path(__file__).parent / "data"
JASPER = "Connaught Drive, Jasper, AB"


def not_written(fn) -> bool:
    """True while a function is still the stub that raises NotImplementedError."""
    return "raise NotImplementedError(" in inspect.getsource(fn)


def spec_for(*fns):
    """Skip a spec test until every function it needs has been written."""
    missing = [f.__name__ for f in fns if not_written(f)]
    return pytest.mark.skipif(bool(missing), reason=f"not written yet: {', '.join(missing)}")


@pytest.fixture(autouse=True)
def test_backend():
    """Every test uses the test data folder (Jasper example) plus the real T0A 1N1 report."""
    class Both:
        def __init__(self):
            self.a = CachedBackend(TEST_DATA)
            self.b = CachedBackend(ROOT / "fixtures" / "reports")

        def known_addresses(self):
            return self.a.known_addresses() + self.b.known_addresses()

        def get_report(self, address):
            try:
                return self.a.get_report(address)
            except LookupError:
                return self.b.get_report(address)

    tools.set_backend(Both())
    yield
    tools.set_backend(None)
