"""Suite-wide setup.

- Hide CUDA so every stage runs on CPU: deterministic, portable, and it
  avoids a real GPU-only crash in the Pulse-Shaping visualizer (windowed
  filter coefficients stay on cuda:0 and plotly cannot convert them).
- Silence loguru's stderr handler (the plugins log at DEBUG on every
  widget access, which multiplies AppTest runtimes).
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from loguru import logger

logger.remove()


import dataclasses

import pytest


def _patch_default(monkeypatch, cls, name, value):
    """Change one dataclass field's default for the duration of a test."""
    with_default = [
        f.name
        for f in dataclasses.fields(cls)
        if f.default is not dataclasses.MISSING
        or f.default_factory is not dataclasses.MISSING
    ]
    defaults = list(cls.__init__.__defaults__)
    # Parameters with a plain default come first in __init__'s tuple only
    # when every defaulted field has one; this config's do.
    index = with_default.index(name)
    defaults[index] = value
    monkeypatch.setattr(cls.__init__, "__defaults__", tuple(defaults))


@pytest.fixture(autouse=True, scope="module")
def _legacy_keygen_calibration(request):
    """The protocol-mechanics suites predate the calibration phase.

    They drive the generator with synthetic walks of 40-400 snapshots,
    which by design never reach a 1000-interval decorrelated calibration,
    so every assertion about keys, blocks and groups would test the empty
    case. They run with the phase off (``min_intervals = 0``), a 30-sample
    per-rank warm-up, no SP 800-90B and no
    matched-count charge, exactly the behaviour they were written against;
    the calibration phase, the 90B budget and the methodology have their
    own suite (``test_offline_keygen_methodology.py``), which is exempt.
    Module-scoped so it is in force before the suites' own module-scoped
    result fixtures are built.
    """
    name = request.module.__name__.rpartition(".")[2]
    if not name.startswith("test_offline_keygen") or name.endswith("methodology"):
        yield
        return
    from pages.offline_keygen.config import (
        DistributionConfig,
        InitializationConfig,
        SecurityConfig,
    )

    with pytest.MonkeyPatch.context() as monkeypatch:
        _patch_default(monkeypatch, InitializationConfig, "min_intervals", 0)
        _patch_default(monkeypatch, DistributionConfig, "min_samples_per_profile", 30)
        _patch_default(monkeypatch, SecurityConfig, "run_sp800_90b", False)
        _patch_default(
            monkeypatch, SecurityConfig, "charge_matched_count_leakage", False
        )
        yield
