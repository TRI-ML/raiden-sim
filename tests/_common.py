import os
import unittest
from functools import lru_cache


@lru_cache(maxsize=1)
def bundle():
    """The asset bundle under test: RAIDEN_SIM_ASSETS, else the pinned Hub revision."""
    from raiden_sim.assets import open_bundle

    try:
        return open_bundle(None)
    except Exception as error:  # no network
        raise unittest.SkipTest(f"No asset bundle: {error}") from None


def need_bundle(test):
    return unittest.skipUnless(
        os.environ.get("RAIDEN_SIM_ASSETS") or os.environ.get("RAIDEN_SIM_HUB_TESTS"),
        "Set RAIDEN_SIM_ASSETS to a bundle (or RAIDEN_SIM_HUB_TESTS=1 to use the Hub)",
    )(test)
