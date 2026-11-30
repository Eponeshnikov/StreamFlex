"""A building corner written as two wall patches diffracts only when welded.

Sionna finds a wedge where two faces share vertex *indices*. The OSM
builder used to write one patch per wall, so 42 % of kazan_center's
building corners diffracted nothing; ``create_base_scene`` now welds on
request (the CIR-Generator's ``weld_scene_vertices``, on by default).
"""

import numpy as np
import pytest

pytest.importorskip("sionna.rt")


def _write_corner(tmp_path):
    # Two 20 m x 10 m walls meeting at the origin, the building filling
    # x > 0, y > 0. Each wall has its own four vertices, so the corner
    # edge is duplicated -- exactly how the unwelded scenes are written.
    verts = [
        [0, 0, 0], [20, 0, 0], [20, 0, 10], [0, 0, 10],  # wall A, y = 0
        [0, 0, 0], [0, 20, 0], [0, 20, 10], [0, 0, 10],  # wall B, x = 0
    ]
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    ply = tmp_path / "corner.ply"
    with open(ply, "w", encoding="ascii") as handle:
        handle.write(
            "ply\nformat ascii 1.0\nelement vertex 8\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element face 4\nproperty list uchar int vertex_indices\nend_header\n"
        )
        handle.writelines(" ".join(str(float(c)) for c in v) + "\n" for v in verts)
        handle.writelines("3 " + " ".join(str(i) for i in f) + "\n" for f in faces)
    xml = tmp_path / "corner.xml"
    xml.write_text(
        '<scene version="2.1.0">'
        '<bsdf type="itu-radio-material" id="c"><string name="type" value="concrete"/></bsdf>'
        '<shape type="ply" id="corner"><string name="filename" value="corner.ply"/>'
        '<ref id="c" name="bsdf"/></shape></scene>'
    )
    return str(xml)


@pytest.mark.parametrize("weld", [False, True])
def test_the_corner_diffracts_only_when_welded(tmp_path, weld):
    from mitsuba import Point3f
    from sionna.rt import Receiver, Transmitter
    from sionna.rt.constants import InteractionType

    from pages.scene_preview.solver import create_base_scene, solve_paths

    scene = create_base_scene(
        _write_corner(tmp_path),
        tx_array_pattern="iso",
        rx_array_pattern="iso",
        remove_duplicate_vertices=weld,
    )
    # The straight line crosses wall B: the receiver is in the corner's
    # shadow, reachable only by diffraction around the vertical edge.
    scene.add(Transmitter(name="tx", position=Point3f(-10.0, 10.0, 2.0)))
    scene.add(Receiver(name="rx", position=Point3f(12.0, -6.0, 2.0)))
    paths = solve_paths(
        scene,
        max_depth=1,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
        diffraction=True,
        samples_per_src=int(1e6),
        max_num_paths_per_src=int(1e5),
    )
    valid = paths.valid.numpy().ravel()
    kinds = paths.interactions.numpy().reshape(1, -1)[0][valid]
    diffracted = int(np.sum(kinds == InteractionType.DIFFRACTION))
    if weld:
        assert diffracted >= 1
    else:
        assert diffracted == 0
