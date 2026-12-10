"""three.js renderer: a Plotly 3D figure as binary meshes plus a JSON manifest."""

import os
import pickle

import numpy as np
import plotly.graph_objects as go

from utils import scene_three as s3


def _figure():
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=[0, 1, 0, 1], y=[0, 0, 1, 1], z=[0, 0, 0, 1], i=[0, 1], j=[1, 3], k=[2, 2],
                            color="rgb(204,102,0)", opacity=0.5, name="concrete"))
    fig.add_trace(go.Mesh3d(x=[0, 1, 0, 5, 6, 5], y=[0, 0, 1, 0, 0, 1], z=[0] * 6, i=[0, 3], j=[1, 4], k=[2, 5],
                            facecolor=["#8f9aa6", "#d99e73"], name="traffic"))
    fig.add_trace(go.Scatter3d(x=[0, 1, None, 2, 3], y=[0, 1, None, 2, 3], z=[1, 1, None, 1, 1], mode="lines",
                               line={"color": "rgb(153,153,255)"}, name="specular"))
    fig.add_trace(go.Scatter3d(x=[5], y=[5], z=[30], mode="markers+text", text=["TX0"],
                               marker={"color": "red", "size": 8}, name="TX"))
    fig.add_annotation(text="frames drawn within 300 m")
    return fig


def test_manifest_writes_each_mesh_once_and_keeps_lines_and_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    manifest = s3.figure_manifest(_figure())
    concrete, traffic = manifest["meshes"]
    assert concrete["nv"] == 4 and concrete["nt"] == 2 and not concrete["colors"]
    assert concrete["color"] == [0.8, 0.4, 0.0] and concrete["opacity"] == 0.5
    blob = (tmp_path / os.path.basename(traffic["url"])).read_bytes()
    assert len(blob) == 6 * 12 + 2 * 12 + 6 * 3  # positions, faces, vertex colours
    colours = np.frombuffer(blob[-18:], dtype=np.uint8).reshape(6, 3)
    assert colours[0].tolist() == [0x8F, 0x9A, 0xA6] and colours[3].tolist() == [0xD9, 0x9E, 0x73]
    line, points = manifest["items"]
    assert line["kind"] == "line" and line["xyz"][6:9] == [None, None, None]
    assert points["kind"] == "points" and points["text"] == ["TX0"] and points["color"][0] == 1.0
    assert manifest["notes"] == ["frames drawn within 300 m"]
    assert manifest["base"].endswith("/app/static/")
    # A rerun finds the files by content and writes nothing new.
    before = sorted(os.listdir(tmp_path))
    assert s3.figure_manifest(_figure())["meshes"] == manifest["meshes"]
    assert sorted(os.listdir(tmp_path)) == before


def test_a_mesh_too_big_for_static_serving_is_split(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    monkeypatch.setattr(s3, "MAX_BLOB_BYTES", 200)
    n = 40
    x = np.arange(n + 2, dtype=float)
    fig = go.Figure(go.Mesh3d(x=x, y=x * 0, z=x % 2, i=np.arange(n), j=np.arange(n) + 1, k=np.arange(n) + 2))
    pieces = s3.figure_manifest(fig)["meshes"]
    assert len(pieces) > 1 and sum(p["nt"] for p in pieces) == n
    for p in pieces:
        assert os.path.getsize(tmp_path / os.path.basename(p["url"])) <= 200 or p["nt"] == 1


def test_swaying_foliage_keeps_the_rt_clock_and_mesh_identity(tmp_path, monkeypatch):
    from pages.position_selector.playback import (
        build_playback,
        playback_figure,
    )
    from pages.wiworld_scene.wind import crown_offset

    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    fig = _figure()
    crowns = ("enhanced_crown_00", "enhanced_crown_07")
    for trace, name in zip(fig.data[:2], crowns, strict=True):
        trace.name = "foliage"
        trace.meta = {"motion_id": name}
    rx = [[0, 0, 2], [1, 0, 2], [2, 0, 2]]
    track = {"segments": [{"dt": .1, "n_points": len(rx), "time_offset_s": 4.9}]}
    playback = build_playback(rx, track, [], ground=np.zeros_like)
    assert playback is not None
    np.testing.assert_allclose(playback.times, [4.9, 5., 5.1])
    assert all(playback.bob)
    manifest = s3.figure_manifest(playback_figure(fig, playback, [], models=True))
    assert [mesh["motion_id"] for mesh in manifest["meshes"]] == list(crowns)
    shifts = manifest["animation"]["translations"]
    assert shifts["names"] == list(crowns)
    path = tmp_path / os.path.basename(shifts["urls"][0])
    actual = np.fromfile(path, dtype=np.float32).reshape(3, 2, 3)
    expected = np.stack([crown_offset(i, playback.times) for i in [0, 7]], axis=1)
    np.testing.assert_allclose(actual, expected)


def test_manifest_accepts_a_figure_from_a_solver_process(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    fig = go.Figure([
        go.Mesh3d(x=np.array([0., 1., 0.]), y=np.array([0., 0., 1.]), z=np.zeros(3),
                  i=np.array([0]), j=np.array([1]), k=np.array([2])),
        go.Scatter3d(x=np.array([0., 1.]), y=np.zeros(2), z=np.ones(2), mode="lines"),
    ])
    restored = pickle.loads(pickle.dumps(fig))
    assert s3.figure_manifest(restored) == s3.figure_manifest(fig)


def test_numpy_markers_of_any_length_are_kept(tmp_path, monkeypatch):
    """Plotly keeps numpy input as numpy: ``trace.x or ()`` raised for 2+ TX."""
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    tx = np.array([[0.0, 0.0, 30.0], [50.0, 10.0, 25.0], [90.0, -5.0, 40.0]])
    fig = go.Figure(go.Scatter3d(x=tx[:, 0], y=tx[:, 1], z=tx[:, 2], mode="markers", name="TX"))
    (points,) = s3.figure_manifest(fig)["items"]
    assert points["xyz"] == [0.0, 0.0, 30.0, 50.0, 10.0, 25.0, 90.0, -5.0, 40.0]


def test_frames_become_tracks_of_one_binary_file(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[30], mode="markers", name="TX"))
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[1], mode="markers", marker={"color": "#1e88e5", "size": 7}, name="Bob"))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines", line={"color": "#e6194b"}, name="link"))
    fig.frames = [
        go.Frame(name=str(f), traces=[1, 2], data=[
            go.Scatter3d(x=[f], y=[0], z=[1]),
            go.Scatter3d(x=[f, 0, None] if f % 2 else [], y=[0, 0, None] if f % 2 else [],
                         z=[1, 30, None] if f % 2 else []),
        ])
        for f in range(4)
    ]
    fig.update_layout(meta={"frame_ms": 250.0})
    manifest = s3.figure_manifest(fig)
    # The moving traces leave the static items; the TX stays.
    assert [it["name"] for it in manifest["items"]] == ["TX"]
    anim = manifest["animation"]
    assert anim["labels"] == ["0", "1", "2", "3"] and anim["frame_ms"] == 250.0
    bob, link = anim["tracks"]
    assert bob["kind"] == "points" and bob["size"] == 7.0 and bob["offsets"] == [0, 1, 2, 3, 4]
    assert link["kind"] == "line" and np.diff(link["offsets"]).tolist() == [0, 3, 0, 3]
    (url,) = anim["urls"]
    blob = np.frombuffer((tmp_path / os.path.basename(url)).read_bytes(), np.float32).reshape(-1, 3)
    assert len(blob) == anim["points"] == 10
    assert blob[3].tolist() == [3.0, 0.0, 1.0]  # Bob, frame 3
    assert np.isnan(blob[link["offsets"][1] + 2]).all()  # the line's None break



def test_instance_tracks_are_split_under_the_static_file_limit(tmp_path, monkeypatch):
    """302 MB of poses in one file came back 404 (Streamlit's 200 MB cap)."""
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    monkeypatch.setattr(s3, "MAX_BLOB_BYTES", 7 * 4 * 10)  # ten bodies a file
    template = {"vertices": [0, 0, 0, 1, 0, 0, 0, 1, 0], "faces": [0, 1, 2]}
    fig = go.Figure(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", name="Cars", meta={"instances": template}))
    n = 25
    fig.frames = [
        go.Frame(name=str(f), traces=[0], data=[go.Scatter3d(
            x=np.arange(n) + f, y=np.zeros(n), z=np.ones(n),
            customdata=np.column_stack([np.zeros(n), np.full(n, f), np.ones((n, 3))]),
        )])
        for f in range(2)
    ]
    (track,) = s3.figure_manifest(fig)["animation"]["tracks"]
    assert track["kind"] == "instances" and track["count"] == 2 * n and track["offsets"] == [0, n, 2 * n]
    assert len(track["urls"]) == 5
    rows = np.concatenate([
        np.frombuffer((tmp_path / os.path.basename(u)).read_bytes(), np.float32).reshape(-1, 7) for u in track["urls"]
    ])
    assert rows.shape == (2 * n, 7)
    assert rows[n + 3].tolist() == [4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]  # x, y, z_ground, heading, scale


def test_prune_keeps_the_cache_under_streamlits_static_limit_but_not_fresh_files(tmp_path, monkeypatch):
    """Over 1 GB at start-up Streamlit turns static serving off altogether."""
    assert s3.MAX_SCENE3D_BYTES < s3.STREAMLIT_STATIC_LIMIT
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    monkeypatch.setattr(s3, "MAX_SCENE3D_BYTES", 250)
    now = s3.time.time()
    for name, age in (("old_a", 7200), ("old_b", 3600), ("fresh_a", 60), ("fresh_b", 30), ("fresh_c", 0)):
        path = tmp_path / f"{name}.bin"
        path.write_bytes(b"x" * 100)
        os.utime(path, (now - age, now - age))
    s3._prune()
    # Newest first: the fresh three already pass the cap and stay; the old go.
    assert sorted(os.listdir(tmp_path)) == ["fresh_a.bin", "fresh_b.bin", "fresh_c.bin"]


def test_a_standalone_page_carries_three_js_and_every_binary(tmp_path, monkeypatch):
    import base64
    import gzip
    import json
    import re

    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    fig = _figure()
    fig.frames = [go.Frame(name=str(f), traces=[3], data=[go.Scatter3d(x=[f], y=[0], z=[1])]) for f in range(3)]
    page = s3.standalone_html(fig, title="walk <1>").decode()
    assert list(tmp_path.iterdir()) == []  # offline packing writes no static blobs
    s3.figure_manifest(fig)  # the same binaries, now in static/ to compare with
    assert "<title>walk &lt;1&gt;</title>" in page
    assert "export default" not in page and "sf3dStandalone" in page
    blobs_match = re.search(r'id="sf3d-blobs">(.*?)</script>', page)
    data_match = re.search(r'id="sf3d-data">(.*?)</script>', page)
    assert blobs_match is not None and data_match is not None
    ids = json.loads(blobs_match.group(1))
    manifest = json.loads(data_match.group(1))
    assert set(ids) == {m["url"] for m in manifest["meshes"]} | set(manifest["animation"]["urls"])
    for url, element in ids.items():
        packed = re.search(rf'id="{element}">(.*?)</script>', page)
        assert packed is not None
        assert gzip.decompress(base64.b64decode(packed.group(1))) == (tmp_path / os.path.basename(url)).read_bytes()
    lib = re.search(r'id="sf3d-three-module">(.*?)</script>', page)
    assert lib is not None
    assert b"./three.core.js" in base64.b64decode(lib.group(1))


def test_standalone_export_reuses_preview_blobs_and_recovers_if_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "SCENE3D_DIR", str(tmp_path))
    fig = _figure()
    manifest = s3.figure_manifest(fig)
    build_manifest = s3.figure_manifest
    builds = []

    def record_build(figure):
        builds.append(figure)
        return build_manifest(figure)

    monkeypatch.setattr(s3, "figure_manifest", record_build)
    rendered = s3.standalone_html(fig, prepared_manifest=manifest)
    assert builds == [] and manifest["base"].endswith("/app/static/")

    (tmp_path / os.path.basename(manifest["meshes"][-1]["url"])).unlink()
    assert s3.standalone_html(fig, prepared_manifest=manifest) == rendered
    assert builds == [fig]


def test_a_plotly_page_keeps_the_animation():
    fig = _figure()
    fig.frames = [go.Frame(name="0", traces=[3], data=[go.Scatter3d(x=[0], y=[0], z=[1])])]
    page = s3.plotly_html(fig, title="walk").decode()
    assert "<title>walk</title>" in page and "addFrames" in page


def test_a_download_of_an_undrawn_view_builds_the_figure_on_click():
    built, seen = [], {}

    def build():
        built.append(1)
        return _figure()

    class _Host:
        def download_button(self, label, *, data, file_name, **kwargs):
            seen.update(data=data, file_name=file_name)

    s3.scene_download(build, renderer="Plotly", key="k", name="kazan walk", container=_Host())
    assert built == [] and seen["file_name"] == "kazan_walk_plotly.html"
    assert b"<title>kazan walk</title>" in seen["data"]() and built == [1]
