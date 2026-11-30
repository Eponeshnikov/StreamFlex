"""Ray rendering: batched traces, Sionna-style colouring, power brightness.

A city solve returns tens of thousands of rays, and Plotly pays a fixed cost
per trace both in the payload and in every redraw — one trace per *segment*
(32213 of them on a munich solve, measured) is what makes the 3D view
unusable long before the geometry does. The batching here must keep every
ray: it changes how many traces carry them, nothing else.
"""

from typing import Any, cast

import numpy as np
import plotly.graph_objects as go

from utils import add_paths_to_figure

PATH_COLORS = {
    "los": "gray",
    "specular": "rgb(255,153,153)",
    "diffuse": "rgb(153,255,153)",
    "refraction": "rgb(153,153,255)",
    "diffraction": "rgb(255,255,153)",
}
PATH_WIDTHS = {"los": 4}

SPECULAR, DIFFUSE = 1, 2


class _Tensor:
    """Anything the renderer reads off a Mitsuba/Dr.Jit buffer."""

    def __init__(self, array):
        self._array = np.asarray(array)

    def numpy(self):
        return self._array


class _Device:
    def __init__(self, position):
        self.position = _Tensor(np.asarray(position, dtype=float))


class _Array:
    array_size = 1


class _Scene:
    def __init__(self, n_tx=1, n_rx=1):
        self.transmitters = {
            f"tx{i}": _Device([0.0, 0.0, 20.0]) for i in range(n_tx)
        }
        self.receivers = {
            f"rx{i}": _Device([50.0 + i, 0.0, 1.5]) for i in range(n_rx)
        }
        self.tx_array = _Array()
        self.rx_array = _Array()


class _Paths:
    """Non-synthetic Paths: [depth, rx, rx_ant, tx, tx_ant, path]."""

    synthetic_array = False

    def __init__(self, interactions, amplitudes=None, n_rx=1, n_tx=1):
        interactions = np.asarray(interactions)  # [path, depth]
        n_paths, depth = interactions.shape
        self._n_paths = n_paths
        inter = interactions.T.reshape(depth, 1, 1, 1, 1, n_paths)
        self.interactions = _Tensor(np.broadcast_to(
            inter, (depth, n_rx, 1, n_tx, 1, n_paths)
        ).copy())
        rng = np.random.default_rng(0)
        vertices = rng.normal(size=(depth, n_rx, 1, n_tx, 1, n_paths, 3)) * 10
        self.vertices = _Tensor(vertices)
        self.valid = _Tensor(np.ones((n_rx, 1, n_tx, 1, n_paths), dtype=bool))
        self.sources = [_Tensor(np.zeros(3)) for _ in range(n_tx)]
        self.targets = [_Tensor(np.ones(3)) for _ in range(n_rx)]
        if amplitudes is not None:
            amp = np.asarray(amplitudes, dtype=float).reshape(
                1, 1, 1, 1, n_paths
            )
            self.a = (_Tensor(amp), _Tensor(np.zeros_like(amp)))


def _segments(fig):
    """Rays actually drawn: polylines, counted through the None breaks."""
    return sum(
        int(np.sum([v is None for v in trace.x])) for trace in cast(tuple[Any, ...], fig.data)
    )


def _many_paths(n=500):
    # Two interactions each: one specular bounce then a diffuse one.
    return np.tile(np.array([[SPECULAR, DIFFUSE, 0]]), (n, 1))


def test_every_segment_survives_the_batching():
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(_many_paths(500)),
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        global_path_opacity=0.1,
    )
    # 500 rays x 3 segments (incident + one per interaction), and a trace
    # count that does not follow the ray count at all.
    assert _segments(fig) == 1500
    assert len(cast(tuple[Any, ...], fig.data)) <= 4


def test_whole_path_mode_draws_one_polyline_per_ray():
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(_many_paths(500)),
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        global_path_opacity=0.1,
        color_paths_by_segment=False,
    )
    assert _segments(fig) == 500
    assert len(cast(tuple[Any, ...], fig.data)) <= 2


def test_empty_receiver_selection_draws_no_receivers_or_paths():
    from utils import render_sionna_scene_plotly

    scene = _Scene(n_rx=2)
    paths = _Paths(_many_paths(3), n_rx=2)
    fig = render_sionna_scene_plotly(
        scene, paths=paths, show_objects=False,
        show_segment_toggle=False, selected_rx_names=[],
    )
    assert [trace.name for trace in cast(tuple[Any, ...], fig.data)] == ["TX: tx0"]

    all_rx = render_sionna_scene_plotly(
        scene, paths=paths, show_objects=False,
        show_segment_toggle=False, selected_rx_names=None,
    )
    assert {"RX: rx0", "RX: rx1"} <= {trace.name for trace in cast(tuple[Any, ...], all_rx.data)}
    assert _segments(all_rx) > 0


def test_segment_colouring_is_the_default():
    """The renderer's own checkbox never reached the helper process, so the
    default is what that view actually got."""
    import inspect

    from utils import render_sionna_scene_plotly

    for fn in (add_paths_to_figure, render_sionna_scene_plotly):
        assert (
            inspect.signature(fn).parameters["color_paths_by_segment"].default
            is True
        )


def test_each_type_appears_once_in_the_legend():
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(_many_paths(200)),
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        opacity_from_power=True,
    )
    labelled = [t.name for t in cast(tuple[Any, ...], fig.data) if t.showlegend]
    assert sorted(labelled) == sorted(set(labelled))
    for trace in cast(tuple[Any, ...], fig.data):
        assert trace.legendgroup == f"paths_{trace.name.lower()}"


def test_brightness_follows_ray_power():
    # Three rays with distinct received powers share the same radio link.
    amps = np.sqrt([1.0, 0.3, 0.1])
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(np.tile([[SPECULAR, 0]], (3, 1)), amplitudes=amps),
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        global_path_opacity=0.8,
        opacity_from_power=True,
    )
    # Each ray draws a grey incident segment plus its specular one, so the
    # trace count is levels x types — what matters is the set of levels.
    opacities = sorted({t.opacity for t in cast(tuple[Any, ...], fig.data)})
    assert len(opacities) == 3, opacities
    assert opacities[-1] == 0.8  # the strongest ray keeps the slider's value
    assert opacities[0] < opacities[1] < opacities[-1]
    # The weakest significant ray stays visible; the strongest is thicker.
    assert 0.0 < opacities[0] < opacities[-1]
    widths = sorted({t.line.width for t in cast(tuple[Any, ...], fig.data)})
    assert widths[0] < widths[-1]
    assert widths[-1] == 6


def test_power_brightness_is_scaled_per_radio_link():
    paths = _Paths(np.tile([[SPECULAR, 0]], (3, 1)), n_rx=2)
    amplitudes = np.sqrt(
        np.array([[1.0, 0.3, 0.1], [1e-4, 3e-5, 1e-5]])
    ).reshape(2, 1, 1, 1, 3)
    paths.a = (_Tensor(amplitudes), _Tensor(np.zeros_like(amplitudes)))

    styles = []
    for rx_name in ("rx0", "rx1"):
        fig = go.Figure()
        add_paths_to_figure(
            fig, _Scene(n_rx=2), paths, PATH_COLORS, PATH_WIDTHS, True,
            selected_rx_names=[rx_name], global_path_opacity=0.8,
            opacity_from_power=True,
        )
        styles.append({(t.name, t.opacity, t.line.width) for t in cast(tuple[Any, ...], fig.data)})

    assert styles[0] == styles[1]
    assert len({opacity for _, opacity, _ in styles[0]}) == 3


def test_power_brightness_preserves_negligible_rays():
    fig = go.Figure()
    add_paths_to_figure(
        fig, _Scene(),
        _Paths(np.tile([[SPECULAR, 0]], (3, 1)),
               amplitudes=np.sqrt([1.0, 1e-3, 1e-6])),
        PATH_COLORS, PATH_WIDTHS, True,
        global_path_opacity=1.0, opacity_from_power=True,
    )
    assert _segments(fig) == 6  # all three rays, two segments each
    opacities = sorted({t.opacity for t in cast(tuple[Any, ...], fig.data)})
    assert len(opacities) == 3
    assert 0.0 < opacities[0] < opacities[1] < opacities[2] == 1.0


def test_power_brightness_uses_selected_time_step():
    from utils import _path_power_db

    paths = _Paths(np.tile([[SPECULAR, 0]], (3, 1)))
    amps = np.sqrt(np.array([[1.0, 0.1], [0.3, 0.3], [0.1, 1.0]]))
    amps = amps.reshape(1, 1, 1, 1, 3, 2)
    paths.a = (_Tensor(amps), _Tensor(np.zeros_like(amps)))
    assert np.argmax(cast(np.ndarray[Any, np.dtype[np.float64]], _path_power_db(paths, 0))) == 0
    assert np.argmax(cast(np.ndarray[Any, np.dtype[np.float64]], _path_power_db(paths, 1))) == 2


def test_global_opacity_caps_los_in_power_mode():
    fig = go.Figure()
    add_paths_to_figure(
        fig, _Scene(), _Paths([[0]], amplitudes=[1.0]),
        PATH_COLORS, PATH_WIDTHS, True,
        global_path_opacity=0.4, opacity_from_power=True,
    )
    assert {t.opacity for t in cast(tuple[Any, ...], fig.data)} == {0.4}


def test_power_brightness_is_off_by_default():
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(np.tile([[SPECULAR, 0]], (3, 1)), amplitudes=[1.0, 1e-3, 1e-6]),
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        global_path_opacity=0.8,
    )
    assert {t.opacity for t in cast(tuple[Any, ...], fig.data)} == {0.8}


def test_missing_amplitudes_fall_back_to_flat_opacity():
    """Not every Paths object carries `a`; the render must not fail."""
    fig = go.Figure()
    add_paths_to_figure(
        fig,
        _Scene(),
        _Paths(_many_paths(50)),  # no amplitudes
        PATH_COLORS,
        PATH_WIDTHS,
        True,
        global_path_opacity=0.5,
        opacity_from_power=True,
    )
    assert _segments(fig) == 150
    assert {t.opacity for t in cast(tuple[Any, ...], fig.data)} == {0.5}
