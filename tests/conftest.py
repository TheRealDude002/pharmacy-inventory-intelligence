import pytest

from pharmacy_inventory import data as D


@pytest.fixture(scope="session")
def ds():
    return D.load()


@pytest.fixture(scope="session")
def panel(ds):
    return D.observed_panel(ds)
