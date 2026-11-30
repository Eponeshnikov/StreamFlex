"""3D scene layers: LOD3 walls as roof shells, the detail split, the size guard."""

import os
import pathlib
from typing import Any, cast

import numpy as np
import pytest

from utils import scene_mesh as sm

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOD3 = ROOT / "sionna-scenes" / "kazan_center_v4_lod3" / "kazan_center_v4_lod3.xml"
# kazan_center_v4 carries OSM-tagged facades on 510 buildings, so the
# pure-LOD2 check reads the archived first build.
LOD2 = pathlib.Path(
    "/mnt/data/streamflex/archive/sionna-scenes/"
    "2026-10-28_v1_before_float32_lattice/kazan_center/kazan_center.xml"
)


def _layout(fig) -> Any:
    """Plotly's typed ``layout`` has no ``meta`` / ``annotations`` stubs."""
    return cast(Any, fig).layout


def test_shell_of_a_square_roof_is_four_walls_down_to_the_base():
    roof = np.array([[0, 0, 10], [4, 0, 10], [4, 3, 10], [0, 3, 10]], float)
    vertices, faces = sm.roof_shell(roof, np.array([[0, 1, 2], [0, 2, 3]]), base_z=2.0)
    assert faces.shape == (8, 3)
    assert set(np.round(vertices[:, 2], 6)) == {2.0, 10.0}
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert area.sum() == pytest.approx(2 * (4 + 3) * 8.0)  # perimeter × height


def test_a_courtyard_roof_gets_its_inner_walls_too():
    outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
    inner = [[3, 3], [7, 3], [7, 7], [3, 7]]
    roof = np.array([[*p, 6.0] for p in outer + inner])
    # A ring of 8 triangles between the outer and the inner square.
    faces = []
    for a in range(4):
        b = (a + 1) % 4
        faces += [[a, b, 4 + b], [a, 4 + b, 4 + a]]
    _, shell = sm.roof_shell(roof, np.array(faces), base_z=0.0)
    assert len(shell) == 2 * 8  # four outer and four inner walls


def test_layers_split_the_glass_from_the_frames():
    assert sm.scene_layer_of("windows") == "windows"
    assert sm.scene_layer_of("windows_lod3") == "windows"
    assert sm.scene_layer_of("windows_frames_wood") == "details"
    assert sm.scene_layer_of("facade_metal") == "details"
    assert sm.scene_layer_of("moving_people_000") == "vehicles"
    assert {"surfaces", "details", "lod3_walls"} == set(sm.DEFAULT_HIDDEN_LAYERS)


def test_lod2_walls_are_their_own_shell_and_stay():
    assert not sm._is_lod3_wall(wall_faces=8, shell_faces=8)
    assert not sm._is_lod3_wall(wall_faces=200, shell_faces=80)
    assert sm._is_lod3_wall(wall_faces=4300, shell_faces=60)


def _scene(path, merge=False):
    import sionna.rt  # noqa: F401  (selects the Mitsuba variant)

    return sm.load_scene_file(str(path), merge_shapes=merge)


@pytest.mark.skipif(not LOD3.exists(), reason="kazan LOD3 scene not installed")
def test_kazan_default_view_is_what_a_browser_can_take():
    lod3 = _scene(LOD3)
    counts = sm.scene_layer_counts(lod3)
    assert counts["lod3_walls"] > 2_000_000 and counts["details"] > 3_000_000
    _parts, info = sm._build_scene_mesh_parts(lod3, sm.DEFAULT_HIDDEN_LAYERS)
    # ~1M triangles loads in ~3 s; full LOD3 (11.5M) never appeared.
    assert info["triangles"] < 1_200_000
    assert info["lod3_shells"] > 900


@pytest.mark.skipif(not LOD2.exists(), reason="archived kazan LOD2 scene not mounted")
def test_a_lod2_scene_draws_no_roof_shells():
    lod2 = _scene(LOD2)
    assert "lod3_walls" not in sm.scene_layer_counts(lod2)
    _parts, info = sm._build_scene_mesh_parts(lod2, sm.DEFAULT_HIDDEN_LAYERS)
    assert info["lod3_shells"] == 0


@pytest.mark.skipif(not LOD3.exists(), reason="kazan LOD3 scene not installed")
def test_a_merged_scene_is_drawn_from_its_unmerged_file_and_guarded(monkeypatch):
    from utils import display_scene, render_sionna_scene_plotly

    merged = _scene(LOD3, merge=True)
    # As the tracer loads it: no names left for land cover or LOD3 walls,
    # so the old view sent ~6.4M triangles and the chart died on it.
    old = render_sionna_scene_plotly(
        merged, show_paths=False, hidden_layers=sm.DEFAULT_HIDDEN_LAYERS
    )
    assert _layout(old).meta["too_heavy"] and not old.data
    assert any("Scene left out" in a.text for a in _layout(old).annotations)
    new = render_sionna_scene_plotly(
        merged,
        show_paths=False,
        hidden_layers=sm.DEFAULT_HIDDEN_LAYERS,
        backdrop_scene=display_scene(os.fspath(LOD3)),
    )
    assert new.data and _layout(new).meta["triangles"] < 1_200_000
    assert _layout(new).meta["lod3_shells"] > 900


@pytest.mark.skipif(not LOD3.exists(), reason="kazan LOD3 scene not installed")
def test_cir_view_figure_honours_the_hidden_layers():
    """The CIR-Generator's 3D view: built in the worker from the tracer's
    merged scene, with the layer choice arriving in the render kwargs."""
    from pages import rt_solver_worker as worker

    config_path = str(ROOT / "plugins" / "CIR-Generator" / "config.py")
    init = tuple(
        sorted(
            {
                "scene_name": os.fspath(LOD3),
                "enable_radiomap": False,
                "tx_positions_override": [[-146.8, -4.89, 34.09]],
                "rx_positions_override": [[-120.0, -4.0, 1.5]],
            }.items()
        )
    )
    get3d = (("show_objects", True), ("show_paths", False))

    def figure(hidden):
        render = (("hidden_layers", hidden), ("show_objects", True), ("show_paths", False))
        fig, _ = worker.scene_figure(config_path, "Sionna Ray Tracing", init, get3d, render)
        return fig

    try:
        shown = figure(sm.DEFAULT_HIDDEN_LAYERS)
        assert _layout(shown).meta["lod3_shells"] > 900
        assert _layout(shown).meta["triangles"] < 1_200_000
        with_frames = figure(("surfaces", "lod3_walls"))
        # Around the TX, as far as the budget goes -- not all 4.9M.
        assert _layout(with_frames).meta["triangles"] > _layout(shown).meta["triangles"] + 300_000
        assert _layout(with_frames).meta["detail_radius_m"] is not None
    finally:
        worker._WARM_CHANNELS.clear()
        worker._CHANNELS.clear()


@pytest.mark.skipif(not LOD3.exists(), reason="kazan LOD3 scene not installed")
def test_frames_switched_on_are_drawn_around_the_focus_within_budget():
    """All of LOD3's frames (4.9M triangles) ended in RangeError: switched
    on, they are cut to the nearest DETAIL_BUDGET_TRIANGLES around the
    devices, and the figure says how far that reaches."""
    scene = _scene(LOD3)
    tx = np.array([-146.8, -4.89])
    _parts, info = sm._build_scene_mesh_parts(scene, ("surfaces", "lod3_walls"), focus=tx)
    assert info["triangles"] <= sm.DETAIL_BUDGET_TRIANGLES + 10
    assert 100 < info["detail_radius_m"] < 1000
    assert 3 * (info["triangles"] + info["vertices"]) < sm.MAX_BACKDROP_VALUES
    assert "drawn within" in (sm.backdrop_note(info) or "")
    # The focus is a cache key only when a heavy layer is visible.
    assert sm._focus_key(sm.DEFAULT_HIDDEN_LAYERS, tx) is None
    assert sm._focus_key(("surfaces",), tx) == (-150.0, -0.0)
