"""The taps / CFR views must animate the time axis and stack both duplex sides.

Both tabs used to offer the smooth Plotly animation only when the time axis
carried *no* trajectory metadata — i.e. never on the runs where scrubbing a
walk is the whole point — and neither could draw the forward and reverse
directions together, so comparing them meant flipping a selectbox back and
forth. AppTest cannot see inside a Plotly figure, so the visualizers are
driven here against a stub Streamlit and the figure they build is inspected
directly: subplot rows, frame count, and which axis each trace lands on.
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

N_TIME = 6
N_FREQ = 32
N_TAPS = 32


@pytest.fixture(scope="module")
def cfg():
    """The CIR-Generator's config module, loaded the way the plugin loads it."""
    path = os.path.join(ROOT, "plugins", "CIR-Generator", "config.py")
    spec = importlib.util.spec_from_file_location("cir_config_figtest", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeColumn:
    """Any Streamlit container: every widget returns its default."""

    def __init__(self, owner):
        self._owner = owner

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def selectbox(self, label, options, **kw):
        index = kw.get("index") or 0
        options = list(options)
        return options[index] if options else None

    def radio(self, label, options, index=0, **kw):
        self._owner.radios.append(label)
        return list(options)[index]

    def slider(self, label, lo, hi, value=None, step=None, **kw):
        return value if value is not None else lo

    def checkbox(self, label, value=False, **kw):
        return self._owner.checkbox_values.get(label, value)

    def caption(self, text, **kw):
        self._owner.captions.append(str(text))

    def info(self, text, **kw):
        self._owner.notes.append(str(text))

    def warning(self, text, **kw):
        self._owner.notes.append(str(text))

    def markdown(self, *a, **kw):
        pass

    def write(self, *a, **kw):
        pass

    def dataframe(self, *a, **kw):
        pass

    def columns(self, spec, **kw):
        count = spec if isinstance(spec, int) else len(spec)
        return [FakeColumn(self._owner) for _ in range(count)]

    def plotly_chart(self, fig, **kw):
        self._owner.figures.append(fig)


class FakeStreamlit(FakeColumn):
    widget_labels: list[str]

    def __init__(self, checkbox_values=None):
        super().__init__(self)
        self.figures = []
        self.captions = []
        self.notes = []
        self.radios = []
        self.checkbox_values = dict(checkbox_values or {})


class FakePlugin:
    """`create_widget` without the WidgetManager: every widget stays default."""

    def __init__(self):
        self.widget_labels = []

    def create_widget(
        self,
        widget_manager=None,
        widget_type=None,
        widget_name=None,
        default_value=None,
        value_param=None,
        args=(),
        **kw,
    ):
        if args:
            self.widget_labels.append(str(args[0]))
        if value_param == "index":
            options = list(args[1]) if len(args) > 1 else []
            return options[int(default_value or 0)] if options else None
        return default_value


def _complex_block(shape, seed):
    rng = np.random.default_rng(seed)
    return {
        "re": rng.standard_normal(shape).astype(np.float32),
        "im": rng.standard_normal(shape).astype(np.float32),
    }


def _result(*, sides=2, n_time=N_TIME, trajectory=True):
    """One combo shaped like a post-rx→time measured run."""
    taps = _complex_block((sides, 1, 1, 1, 1, n_time, N_TAPS), 1)
    cfr = _complex_block((sides, 1, 1, 1, 1, n_time, N_FREQ), 2)
    duplex = (
        {
            "side_order": ["forward_ab", "reverse_ba"],
            "base_batch_size": 1,
            "physical_reverse_channel": True,
        }
        if sides == 2
        else {"side_order": ["forward_ab"]}
    )
    axis_metadata = {
        "version": 1,
        "axes": ["batch", "rx", "rx_ant", "tx", "tx_ant", "time", "path"],
        "batch": {"kind": "duplex_direction", "directions": []},
        "time": {
            "kind": "trajectory" if trajectory else "static",
            "dt": 0.5,
            "num_time_steps": n_time,
            "segments": (
                [
                    {
                        "trajectory_id": 0,
                        "tx_index": 0,
                        "start": 0,
                        "count": n_time,
                        "dt": 0.5,
                    }
                ]
                if trajectory
                else []
            ),
        },
    }
    return {
        "config_info": {
            "plugin_key": "cir_generator",
            "id": 0,
            "parameters": {"model_type": "Experimental JSON"},
        },
        "results": {
            "a": _complex_block((sides, 1, 1, 1, 1, 1, 0), 3),
            "tau": np.zeros((sides, 1, 1, 1, 1, 0, n_time), dtype=np.float32),
            "axis_metadata": axis_metadata,
            "duplex_metadata": duplex,
            "additional": {
                "taps_analysis": taps,
                "cfr_analysis": {
                    "h_freq": cfr,
                    "freq": np.linspace(2e9, 3e9, N_FREQ),
                },
            },
        },
    }


def _rx_walk_result(n_rx=8, sides=2):
    """A *pre*-swap combo: the walk is still on the RX axis, time is 1.

    This is what the additional taps / CFR results look like before the
    rx→time transfer, and the trajectory metadata lives in the config's
    ``trajectory_segments`` rather than in ``axis_metadata``.
    """
    result = _result(sides=sides, n_time=1, trajectory=False)
    result["config_info"]["parameters"]["trajectory_segments"] = [
        {"rx_start_index": 0, "n_points": n_rx, "dt": 0.5, "tx_index": 0}
    ]
    result["results"]["additional"]["taps_analysis"] = _complex_block(
        (sides, n_rx, 1, 1, 1, 1, N_TAPS), 4
    )
    result["results"]["additional"]["cfr_analysis"]["h_freq"] = _complex_block(
        (sides, n_rx, 1, 1, 1, 1, N_FREQ), 5
    )
    return result


def _run_viz(cfg, which, result, checkbox_values=None):
    fake = FakeStreamlit(checkbox_values)
    stubs = {
        "st": fake,
        "render_custom_plotly_chart": lambda fig, **kw: fake.figures.append(fig),
        "fast_plotly_chart": lambda fig, **kw: fake.figures.append(fig),
        "_render_combo_details": lambda *a, **kw: None,
    }
    # The views live in the modules next to config.py (plugin.load_sibling);
    # swap the names wherever this load of config defines them.
    modules = [cfg, *cfg.__plugin_siblings__.values()]
    saved = []
    for module in modules:
        for name, stub in stubs.items():
            if name in vars(module):
                saved.append((module, name, getattr(module, name)))
                setattr(module, name, stub)
    plugin = FakePlugin()
    try:
        which(plugin, 0, [result], None, fake)
    finally:
        for module, name, value in saved:
            setattr(module, name, value)
    assert len(fake.figures) == 1, "exactly one figure per render"
    fake.widget_labels = plugin.widget_labels
    return fake, fake.figures[0]


def _row_axes(fig):
    """Which y-axis each trace was assigned ('y', 'y2', ...)."""
    return [trace.yaxis or "y" for trace in fig.data]


# ---------------------------------------------------------------------------
# Taps
# ---------------------------------------------------------------------------


def test_taps_animate_the_time_axis_of_a_trajectory(cfg):
    """The mode that used to be unreachable: a walk on the time axis."""
    _fake, fig = _run_viz(cfg, cfg.viz_taps, _result())
    assert len(fig.frames) == N_TIME
    # Every frame carries the same traces, so scrubbing swaps them in place.
    assert len({len(frame.data) for frame in fig.frames}) == 1
    assert len(fig.frames[0].data) == len(fig.data)


def test_taps_stack_both_duplex_directions(cfg):
    _fake, fig = _run_viz(cfg, cfg.viz_taps, _result(sides=2))
    axes = set(_row_axes(fig))
    assert axes == {"y", "y2"}, "forward and reverse each get their own row"
    titles = [a.text for a in fig.layout.annotations]
    assert "TX → RX (forward)" in titles
    assert "RX → TX (reverse)" in titles
    # Shared scale: comparing two directions on different axes is not a
    # comparison.
    assert (
        fig.layout.yaxis.range is not None
        and tuple(fig.layout.yaxis.range) == tuple(fig.layout.yaxis2.range)
    )


def test_taps_single_direction_when_unstacked(cfg):
    _fake, fig = _run_viz(
        cfg,
        cfg.viz_taps,
        _result(sides=2),
        checkbox_values={"Show both duplex directions (stacked)": False},
    )
    assert set(_row_axes(fig)) == {"y"}


def test_taps_single_sided_result_has_one_row(cfg):
    _fake, fig = _run_viz(cfg, cfg.viz_taps, _result(sides=1))
    assert set(_row_axes(fig)) == {"y"}
    assert len(fig.frames) == N_TIME


def test_taps_animation_is_capped_for_a_long_walk(cfg):
    """A trajectory run has one time step per walked point."""
    from utils import MAX_ANIMATION_FRAMES

    _fake, fig = _run_viz(cfg, cfg.viz_taps, _result(n_time=3000))
    assert 1 < len(fig.frames) <= MAX_ANIMATION_FRAMES
    # Strided over the whole walk, not truncated to its first frames. The
    # slider ticks carry the real time index; frame *names* stay positional
    # because that is what the slider's animate args address.
    ticks = [int(step["label"]) for step in fig.layout.sliders[0].steps]
    assert ticks[0] == 0
    assert ticks[-1] > 3000 - 2 * (ticks[1] - ticks[0])


def test_taps_static_mode_draws_no_frames(cfg):
    """A result with a single time step needs no animation at all."""
    _fake, fig = _run_viz(cfg, cfg.viz_taps, _result(n_time=1))
    assert not fig.frames


# ---------------------------------------------------------------------------
# CFR
# ---------------------------------------------------------------------------


def test_cfr_animates_the_time_axis_of_a_trajectory(cfg):
    _fake, fig = _run_viz(cfg, cfg.viz_cfr, _result())
    assert len(fig.frames) == N_TIME
    assert len(fig.frames[0].data) == len(fig.data)


def test_cfr_stacks_magnitude_and_phase_per_direction(cfg):
    """Four rows: each direction's magnitude over its own phase."""
    _fake, fig = _run_viz(cfg, cfg.viz_cfr, _result(sides=2))
    assert set(_row_axes(fig)) == {"y", "y2", "y3", "y4"}
    titles = [a.text for a in fig.layout.annotations]
    assert titles[:4] == [
        "TX → RX (forward) — Magnitude",
        "TX → RX (forward) — Phase",
        "RX → TX (reverse) — Magnitude",
        "RX → TX (reverse) — Phase",
    ]
    # Magnitude rows share a scale, phase rows share theirs.
    assert tuple(fig.layout.yaxis.range) == tuple(fig.layout.yaxis3.range)
    assert tuple(fig.layout.yaxis2.range) == tuple(fig.layout.yaxis4.range)


def test_cfr_single_direction_keeps_two_rows(cfg):
    _fake, fig = _run_viz(
        cfg,
        cfg.viz_cfr,
        _result(sides=2),
        checkbox_values={"Show both duplex directions (stacked)": False},
    )
    assert set(_row_axes(fig)) == {"y", "y2"}


def test_cfr_animation_is_capped_for_a_long_walk(cfg):
    from utils import MAX_ANIMATION_FRAMES

    _fake, fig = _run_viz(cfg, cfg.viz_cfr, _result(n_time=3000))
    assert 1 < len(fig.frames) <= MAX_ANIMATION_FRAMES


# ---------------------------------------------------------------------------
# The pre-swap walk (still on the RX axis)
# ---------------------------------------------------------------------------


def test_taps_animate_an_rx_axis_walk_and_still_stack(cfg):
    """Trajectory on the RX axis: frames follow the walk, sides still stack."""
    _fake, fig = _run_viz(cfg, cfg.viz_taps, _rx_walk_result(n_rx=8))
    assert len(fig.frames) == 8
    assert set(_row_axes(fig)) == {"y", "y2"}


def test_cfr_animate_an_rx_axis_walk_and_still_stack(cfg):
    _fake, fig = _run_viz(cfg, cfg.viz_cfr, _rx_walk_result(n_rx=8))
    assert len(fig.frames) == 8
    assert set(_row_axes(fig)) == {"y", "y2", "y3", "y4"}


def test_an_rx_axis_walk_is_capped_too(cfg):
    """The RX walk is the same 3000 frames the time axis would be."""
    from utils import MAX_ANIMATION_FRAMES

    _fake, fig = _run_viz(cfg, cfg.viz_taps, _rx_walk_result(n_rx=3000))
    assert 1 < len(fig.frames) <= MAX_ANIMATION_FRAMES


# ---------------------------------------------------------------------------
# The direction selector is only there when it picks something
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["viz_taps", "viz_cfr"])
def test_no_direction_selector_while_both_are_stacked(cfg, which):
    """With both rows drawn there is nothing left for it to choose."""
    fake, _fig = _run_viz(cfg, getattr(cfg, which), _result(sides=2))
    assert "Duplex direction" not in fake.widget_labels


@pytest.mark.parametrize("which", ["viz_taps", "viz_cfr"])
def test_the_direction_selector_returns_when_unstacked(cfg, which):
    fake, _fig = _run_viz(
        cfg,
        getattr(cfg, which),
        _result(sides=2),
        checkbox_values={"Show both duplex directions (stacked)": False},
    )
    assert "Duplex direction" in fake.widget_labels


@pytest.mark.parametrize("which", ["viz_taps", "viz_cfr"])
def test_a_single_sided_result_still_gets_its_batch_picker(cfg, which):
    """Not duplex, so the box never appears and the selector always does."""
    fake, _fig = _run_viz(cfg, getattr(cfg, which), _result(sides=1))
    assert "Duplex direction" in fake.widget_labels
    assert "Show both duplex directions (stacked)" not in fake.widget_labels
