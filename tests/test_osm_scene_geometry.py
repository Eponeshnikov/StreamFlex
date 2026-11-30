"""Geometry guarantees of the OSM -> Sionna scene builder.

The builder replaces the Blender/blosm round trip, so nothing external
validates its output any more: if the extrusion winds a wall the wrong
way, or the emitted XML is not what Sionna accepts, the failure only
shows up as wrong path gains much later. These tests pin the parts that
have to hold for the ray tracer, and stay offline (no Overpass calls) by
feeding synthetic payloads through the parser.
"""

import os
import tempfile
import unittest
from typing import Any, cast

import numpy as np

from pages.osm_scene import materials as mat
from pages.osm_scene.buildings import (
    LOD1,
    LOD2,
    LOD3,
    BuildingOptions,
    build_building,
    compose_parts,
)
from pages.osm_scene.clip import clip_polyline_rect, clip_rings_rect
from pages.osm_scene.facades import FacadeOptions
from pages.osm_scene.features import (
    KIND_BUILDING,
    KIND_FOREST,
    KIND_WATER,
    AreaFeature,
    building_height,
    parse_features,
    parse_length,
    signed_area,
)
from pages.osm_scene.mesh import (
    extrude_rings,
    grid_height_fn,
    merge_meshes,
    road_mesh,
    surface_mesh,
    thicken,
)
from pages.osm_scene.projection import LocalProjection, bbox_size_m
from pages.osm_scene.roofs import build_roof, roof_height, roof_shape
from pages.osm_scene.terrain import despike, despike_limit
from pages.osm_scene.vegetation import VegetationOptions, scatter_points
from pages.osm_scene.writer import SceneWriter

SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
HOLE = np.array([[3.0, 3.0], [3.0, 6.0], [6.0, 6.0], [6.0, 3.0]])


def signed_volume(mesh):
    """Divergence-theorem volume; positive iff normals point outwards."""
    tri = mesh.vertices[mesh.faces].astype(np.float64)
    return float(
        np.sum(
            np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        )
        / 6.0
    )


class ExtrusionTest(unittest.TestCase):
    def test_solid_is_closed_and_outward_facing(self):
        mesh = extrude_rings([SQUARE], 0.0, 5.0)
        self.assertAlmostEqual(signed_volume(mesh), 500.0, places=3)

    def test_holes_are_subtracted(self):
        mesh = extrude_rings([SQUARE, HOLE], 0.0, 5.0)
        self.assertAlmostEqual(signed_volume(mesh), (100.0 - 9.0) * 5.0, 3)

    def test_input_winding_does_not_matter(self):
        """OSM ways come in either winding; the solid must not invert."""
        as_given = extrude_rings([SQUARE, HOLE], 0.0, 5.0)
        reversed_rings = extrude_rings([SQUARE[::-1], HOLE[::-1]], 0.0, 5.0)
        self.assertAlmostEqual(
            signed_volume(as_given), signed_volume(reversed_rings), places=3
        )

    def test_base_offset_is_respected(self):
        mesh = extrude_rings([SQUARE], 2.0, 7.0)
        low, high = mesh.bounds()
        self.assertAlmostEqual(float(low[2]), 2.0, places=5)
        self.assertAlmostEqual(float(high[2]), 7.0, places=5)


class SurfaceTest(unittest.TestCase):
    def test_flat_surface_faces_up(self):
        mesh = surface_mesh([SQUARE], lambda x, _y: np.zeros_like(x))
        tri = mesh.vertices[mesh.faces].astype(np.float64)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue(np.all(normals[:, 2] > 0))

    def test_subdivision_follows_the_height_field(self):
        """Without subdivision a big polygon would cut through terrain."""

        def slope(x, _y):
            return 0.05 * x

        coarse = surface_mesh([SQUARE * 10], slope)
        fine = surface_mesh([SQUARE * 10], slope, max_edge=5.0)
        self.assertGreater(fine.num_faces, coarse.num_faces * 4)

    def test_road_ribbon_has_the_requested_width(self):
        line = np.array([[0.0, 0.0], [50.0, 0.0]])
        mesh = road_mesh(line, 8.0, lambda x, _y: np.zeros_like(x))
        low, high = mesh.bounds()
        self.assertAlmostEqual(float(high[1] - low[1]), 8.0, places=4)
        self.assertAlmostEqual(float(high[0] - low[0]), 50.0, places=4)


class ClippingTest(unittest.TestCase):
    """Overpass returns whole ways, so surfaces must be cut to the scene."""

    def test_polygon_is_cut_to_the_rectangle(self):
        rings = clip_rings_rect([SQUARE], (0.0, 0.0, 5.0, 10.0))
        assert rings is not None
        self.assertAlmostEqual(abs(signed_area(rings[0])), 50.0, places=6)

    def test_polygon_fully_outside_disappears(self):
        self.assertIsNone(
            clip_rings_rect([SQUARE + 100.0], (0.0, 0.0, 10.0, 10.0))
        )

    def test_polyline_splits_into_inside_pieces(self):
        line = np.array([[-5.0, 5.0], [5.0, 5.0], [15.0, 5.0], [25.0, 5.0]])
        pieces = clip_polyline_rect(line, (0.0, 0.0, 10.0, 10.0))
        self.assertEqual(len(pieces), 1)
        self.assertAlmostEqual(float(pieces[0][0][0]), 0.0, places=6)
        self.assertAlmostEqual(float(pieces[0][-1][0]), 10.0, places=6)


class TagParsingTest(unittest.TestCase):
    def test_length_units(self):
        self.assertEqual(parse_length("12"), 12.0)
        self.assertEqual(parse_length("12.5 m"), 12.5)
        feet = parse_length("40'")
        assert feet is not None
        self.assertAlmostEqual(feet, 12.192, places=3)
        self.assertIsNone(parse_length("about three"))

    def test_height_tag_beats_levels(self):
        base, top = building_height({"height": "21", "building:levels": "2"})
        self.assertEqual((base, top), (0.0, 21.0))

    def test_levels_beat_the_default(self):
        _, top = building_height({"building:levels": "4"}, level_height=3.0)
        self.assertAlmostEqual(top, 12.0)

    def test_default_applies_when_nothing_is_tagged(self):
        _, top = building_height({}, default_height=9.0)
        self.assertAlmostEqual(top, 9.0)

    def test_min_height_lifts_the_base(self):
        base, top = building_height({"height": "30", "min_height": "10"})
        self.assertEqual((base, top), (10.0, 30.0))


def _way(way_id, coords, tags):
    return {
        "type": "way",
        "id": way_id,
        "tags": tags,
        "geometry": [{"lon": x, "lat": y} for x, y in coords],
    }


class ParseFeaturesTest(unittest.TestCase):
    def test_closed_way_becomes_a_building(self):
        ring = [(0, 0), (0.001, 0), (0.001, 0.001), (0, 0.001), (0, 0)]
        parsed = parse_features(
            {"elements": [_way(1, ring, {"building": "yes"})]}
        )
        self.assertEqual(len(parsed.areas), 1)
        self.assertEqual(parsed.areas[0].kind, KIND_BUILDING)
        self.assertEqual(len(parsed.areas[0].rings[0]), 4)
        self.assertEqual(parsed.lines, [])

    def test_open_way_is_not_an_area(self):
        ring = [(0, 0), (0.001, 0), (0.001, 0.001)]
        parsed = parse_features(
            {"elements": [_way(1, ring, {"building": "yes"})]}
        )
        self.assertEqual(parsed.areas, [])

    def test_multipolygon_members_are_stitched_and_holed(self):
        """A split outer boundary plus an inner ring, as OSM stores lakes."""
        outer_a = [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 0}]
        outer_b = [
            {"lon": 1, "lat": 0},
            {"lon": 1, "lat": 1},
            {"lon": 0, "lat": 1},
            {"lon": 0, "lat": 0},
        ]
        inner = [
            {"lon": 0.2, "lat": 0.2},
            {"lon": 0.4, "lat": 0.2},
            {"lon": 0.4, "lat": 0.4},
            {"lon": 0.2, "lat": 0.2},
        ]
        relation = {
            "type": "relation",
            "id": 7,
            "tags": {"natural": "water", "type": "multipolygon"},
            "members": [
                {
                    "type": "way",
                    "ref": 11,
                    "role": "outer",
                    "geometry": outer_a,
                },
                {
                    "type": "way",
                    "ref": 12,
                    "role": "outer",
                    "geometry": outer_b,
                },
                {"type": "way", "ref": 13, "role": "inner", "geometry": inner},
            ],
        }
        parsed = parse_features({"elements": [relation]})
        self.assertEqual(len(parsed.areas), 1)
        self.assertEqual(parsed.areas[0].kind, KIND_WATER)
        self.assertEqual(len(parsed.areas[0].rings), 2)
        self.assertEqual(len(parsed.areas[0].rings[0]), 4)

    def test_untagged_relation_members_are_not_emitted_twice(self):
        member = _way(11, [(0, 0), (1, 0), (1, 1), (0, 0)], {})
        relation = {
            "type": "relation",
            "id": 7,
            "tags": {"building": "yes", "type": "multipolygon"},
            "members": [
                {
                    "type": "way",
                    "ref": 11,
                    "role": "outer",
                    "geometry": member["geometry"],
                }
            ],
        }
        parsed = parse_features({"elements": [relation, member]})
        self.assertEqual(len(parsed.areas), 1)

    def test_highway_becomes_a_line(self):
        parsed = parse_features(
            {
                "elements": [
                    _way(2, [(0, 0), (0.001, 0)], {"highway": "residential"})
                ]
            }
        )
        self.assertEqual(parsed.areas, [])
        self.assertEqual(len(parsed.lines), 1)


class ProjectionTest(unittest.TestCase):
    def test_round_trip(self):
        projection = LocalProjection(55.79, 49.12)
        lat, lon = projection.inverse(*projection.forward(55.795, 49.13))
        self.assertAlmostEqual(float(lat), 55.795, places=9)
        self.assertAlmostEqual(float(lon), 49.13, places=9)

    def test_bbox_size_matches_great_circle_scale(self):
        width, height = bbox_size_m((55.790, 49.120, 55.795, 49.128))
        self.assertAlmostEqual(width, 500.0, delta=15.0)
        self.assertAlmostEqual(height, 556.0, delta=15.0)


class SceneOutputTest(unittest.TestCase):
    """The written XML/PLY pair has to load in Sionna unchanged."""

    def test_scene_loads_in_sionna_with_z_up_geometry(self):
        try:
            from sionna.rt import load_scene
        except ImportError:  # pragma: no cover - sionna is a dev extra
            self.skipTest("sionna not installed")

        with tempfile.TemporaryDirectory() as tmp:
            writer = SceneWriter(tmp)
            writer.add_mesh(
                "building_w1",
                extrude_rings([SQUARE], 0.0, 12.0),
                mat.itu("concrete", 0.2),
            )
            writer.add_mesh(
                "ground",
                surface_mesh([SQUARE * 4], lambda x, _y: np.zeros_like(x)),
                mat.itu("medium_dry_ground", 1.0),
            )
            path = os.path.join(tmp, "scene.xml")
            writer.write_xml(path)

            scene = load_scene(path, merge_shapes=False)
            self.assertEqual(len(scene.objects), 2)
            # sionna annotates `mi_scene` as a plain dict.
            bbox = cast(Any, scene.mi_scene).bbox()
            # z carries the building height: the scene must not come out
            # y-up the way a Blender export would.
            self.assertAlmostEqual(float(bbox.max[2]), 12.0, places=3)
            self.assertAlmostEqual(float(bbox.min[2]), 0.0, places=3)
            materials = {
                obj.radio_material.name for obj in scene.objects.values()
            }
            self.assertEqual(materials, {"concrete", "medium_dry_ground"})

    def test_same_material_at_different_thickness_stays_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = SceneWriter(tmp)
            walls = writer.material_id(mat.itu("concrete", 0.2))
            road = writer.material_id(mat.itu("concrete", 0.1))
            self.assertNotEqual(walls, road)
            self.assertEqual(
                writer.material_id(mat.itu("concrete", 0.2)), walls
            )


if __name__ == "__main__":
    unittest.main()


class RoofTest(unittest.TestCase):
    """Roof shapes are the LOD2 payload; their volume has to be right."""

    RECT = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])

    def test_shape_falls_back_to_flat_when_unmappable(self):
        self.assertEqual(roof_shape({"roof:shape": "many"}), "flat")
        self.assertEqual(roof_shape({}), "flat")
        self.assertEqual(roof_shape({"roof:shape": "GABLED"}), "gabled")

    def test_explicit_roof_height_wins_over_the_default(self):
        self.assertAlmostEqual(
            roof_height({"roof:height": "4"}, "gabled", 10.0), 4.0
        )
        self.assertAlmostEqual(
            roof_height({"roof:levels": "2"}, "gabled", 10.0, 3.0), 6.0
        )
        self.assertAlmostEqual(roof_height({}, "gabled", 10.0), 5.0)

    def test_gabled_roof_has_the_exact_prism_volume(self):
        roof = build_roof(
            [self.RECT], 10.0, {"roof:shape": "gabled", "roof:height": "5"}
        )
        walls = extrude_rings([self.RECT], 0.0, 10.0, cap_top=False)
        solid = merge_meshes([walls, roof.band, roof.surface])
        # box + triangular prism on top
        expected = 20 * 10 * 10 + 20 * 10 * 5 / 2
        self.assertAlmostEqual(signed_volume(solid), expected, places=2)
        self.assertAlmostEqual(roof.top_z, 15.0, places=6)

    def test_flat_roof_needs_no_gable_band(self):
        roof = build_roof([self.RECT], 10.0, {})
        self.assertTrue(roof.is_flat)
        self.assertTrue(roof.band.is_empty)

    def test_every_shape_stays_a_closed_solid(self):
        for shape in ("hipped", "pyramidal", "skillion", "dome", "mansard"):
            with self.subTest(shape=shape):
                roof = build_roof(
                    [self.RECT], 10.0, {"roof:shape": shape}, max_edge=2.0
                )
                walls = extrude_rings([self.RECT], 0.0, 10.0, cap_top=False)
                solid = merge_meshes([walls, roof.band, roof.surface])
                # A leaking mesh gives a volume far off the wall box.
                self.assertGreater(signed_volume(solid), 20 * 10 * 10)
                self.assertLess(signed_volume(solid), 20 * 10 * 22)


BUILDING_TAGS = {"building": "yes", "height": "12", "building:levels": "4"}


class LevelOfDetailTest(unittest.TestCase):
    RECT = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
    TAGS = BUILDING_TAGS

    def _solid(self, built):
        return merge_meshes([built.walls, built.roof, built.windows])

    def test_lod1_is_a_plain_box(self):
        built = build_building(
            [self.RECT],
            self.TAGS,
            0.0,
            BuildingOptions(lod=LOD1, sink_m=0.0, roof_edge_wedge=False),
        )
        self.assertEqual(built.lod, LOD1)
        self.assertEqual(built.num_windows, 0)
        self.assertAlmostEqual(
            signed_volume(self._solid(built)), 20 * 10 * 12, places=3
        )

    def test_lod2_applies_the_roof_shape(self):
        tags = {**self.TAGS, "roof:shape": "gabled", "roof:height": "4"}
        built = build_building(
            [self.RECT],
            tags,
            0.0,
            BuildingOptions(lod=LOD2, sink_m=0.0, roof_edge_wedge=False),
        )
        self.assertEqual(built.lod, LOD2)
        self.assertEqual(built.roof_shape, "gabled")
        # `height` includes the roof, so the ridge stays at 12 m.
        self.assertAlmostEqual(built.top_z, 12.0, places=6)
        self.assertAlmostEqual(
            signed_volume(self._solid(built)),
            20 * 10 * 8 + 20 * 10 * 4 / 2,
            places=2,
        )

    def test_lod3_carves_the_windows_out_of_the_walls(self):
        import json
        import tempfile

        style = {
            "floor_height": 12.0, "ground_floor_height": 12.0,
            "window_width": 2.0, "window_height": 2.0, "window_pitch": 10.0,
            "lintel": 4.0, "corner_pier": 1.0, "recess": 0.5,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"styles": {"plain": style}}, fh)
        old = os.environ.get("STREAMFLEX_FACADE_STYLES")
        os.environ["STREAMFLEX_FACADE_STYLES"] = fh.name
        try:
            options = BuildingOptions(
                lod=LOD3,
                sink_m=0.0,
                facade=FacadeOptions(styles=("plain",), elements=("windows",)),
            )
            built = build_building([self.RECT], self.TAGS, 0.0, options)
        finally:
            if old is None:
                os.environ.pop("STREAMFLEX_FACADE_STYLES")
            else:
                os.environ["STREAMFLEX_FACADE_STYLES"] = old
            os.unlink(fh.name)
        self.assertEqual(built.lod, LOD3)
        self.assertGreater(built.num_windows, 0)
        # The panes close the recesses, so walls + roof + glass is a solid.
        recess = built.num_windows * 2.0 * 2.0 * 0.5
        self.assertAlmostEqual(
            signed_volume(self._solid(built)),
            20 * 10 * 12 - recess,
            places=2,
        )

    def test_any_lod_gets_a_roof_edge_wedge(self):
        """The coping is a closed solid on top of the walls."""
        plain = build_building(
            [self.RECT], self.TAGS, 0.0,
            BuildingOptions(lod=LOD1, sink_m=0.0, roof_edge_wedge=False),
        )
        coped = build_building(
            [self.RECT], self.TAGS, 0.0, BuildingOptions(lod=LOD1, sink_m=0.0)
        )
        self.assertGreater(signed_volume(coped.walls), signed_volume(plain.walls))
        self.assertAlmostEqual(
            float(coped.walls.vertices[:, 2].max()), 12.15, places=4
        )

    def test_lod3_falls_back_without_storey_tags(self):
        """OSM has no facade data, so a guessed height must not fake one."""
        built = build_building(
            [self.RECT],
            {"building": "yes"},
            0.0,
            BuildingOptions(lod=LOD3, sink_m=0.0),
        )
        self.assertEqual(built.lod, LOD1)
        self.assertEqual(built.num_windows, 0)

    def test_tiny_footprints_are_dropped(self):
        built = build_building(
            [SQUARE * 0.2],
            self.TAGS,
            0.0,
            BuildingOptions(min_area_m2=12.0),
        )
        self.assertTrue(built.is_empty)


class BuildingPartTest(unittest.TestCase):
    """Simple 3D Buildings: the outline is a boundary, parts are volume."""

    OUTLINE = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]])
    PART = np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]])

    def test_outline_is_superseded_by_its_parts(self):
        features = [
            AreaFeature(
                "w1", KIND_BUILDING, [self.OUTLINE], {"building": "yes"}
            ),
            AreaFeature(
                "w2",
                KIND_BUILDING,
                [self.PART],
                {"building:part": "yes", "height": "120"},
            ),
        ]
        kept, superseded = compose_parts(features)
        self.assertEqual(superseded, 1)
        # The part is the volume where it stands; the rest of the outline
        # stays, with the part's footprint as a hole.
        self.assertEqual([f.osm_id for f in kept], ["w1", "w2"])
        self.assertEqual(len(kept[0].rings), 2)

    def test_a_fully_covered_outline_is_gone(self):
        features = [
            AreaFeature("w1", KIND_BUILDING, [self.OUTLINE], {"building": "yes"}),
            AreaFeature("w2", KIND_BUILDING, [self.OUTLINE.copy()], {"building:part": "yes"}),
        ]
        kept, superseded = compose_parts(features)
        self.assertEqual(superseded, 1)
        self.assertEqual([f.osm_id for f in kept], ["w2"])

    def test_raised_parts_stand_on_the_whole_outline(self):
        # The Palace of Farmers: towers from the 4th floor, the body only
        # an outline -- dropping it left them 14 m in the air.
        features = [
            AreaFeature("w1", KIND_BUILDING, [self.OUTLINE], {"building": "office", "building:levels": "4"}),
            AreaFeature(
                "w2",
                KIND_BUILDING,
                [self.PART],
                {"building:part": "yes", "building:min_level": "4", "building:levels": "6"},
            ),
        ]
        kept, superseded = compose_parts(features)
        self.assertEqual(superseded, 1)
        self.assertEqual([f.osm_id for f in kept], ["w1", "w2"])
        self.assertEqual(len(kept[0].rings), 1)
        np.testing.assert_allclose(
            np.sort(kept[0].rings[0], axis=0), np.sort(self.OUTLINE, axis=0), atol=1e-9
        )

    def test_buildings_without_parts_are_untouched(self):
        features = [
            AreaFeature(
                "w1", KIND_BUILDING, [self.OUTLINE], {"building": "yes"}
            )
        ]
        kept, superseded = compose_parts(features)
        self.assertEqual(superseded, 0)
        self.assertEqual(len(kept), 1)

    def test_a_part_elsewhere_supersedes_nothing(self):
        features = [
            AreaFeature(
                "w1", KIND_BUILDING, [self.OUTLINE], {"building": "yes"}
            ),
            AreaFeature(
                "w2",
                KIND_BUILDING,
                [self.PART + 100.0],
                {"building:part": "yes"},
            ),
        ]
        kept, superseded = compose_parts(features)
        self.assertEqual(superseded, 0)
        self.assertEqual(len(kept), 2)


class SlenderPartTest(unittest.TestCase):
    """The area floor must not decapitate landmarks.

    A minaret, an onion dome or a tower spire covers a few square
    metres, well under the footprint filter that keeps garden sheds out
    of the scene. Applying that filter to `building:part` polygons
    silently deletes the top of every church and mosque in the area --
    the Kazan Kremlin lost four of five minarets, both upper tiers of
    the Suyumbike tower and every onion dome of its cathedral that way.
    """

    SPIRE = np.array([[0.0, 0.0], [1.6, 0.0], [1.6, 1.6], [0.0, 1.6]])
    OPTIONS = BuildingOptions(lod=LOD2, min_area_m2=12.0)

    def test_a_slender_part_survives_the_area_floor(self):
        built = build_building(
            [self.SPIRE],
            {
                "building:part": "yes",
                "height": "58",
                "min_height": "45",
                "roof:shape": "pyramidal",
                "roof:height": "9",
            },
            0.0,
            self.OPTIONS,
        )
        self.assertFalse(built.is_empty)
        self.assertAlmostEqual(built.top_z, 58.0, places=3)

    def test_a_shed_of_the_same_size_is_still_dropped(self):
        built = build_building(
            [self.SPIRE], {"building": "shed"}, 0.0, self.OPTIONS
        )
        self.assertTrue(built.is_empty)

    def test_building_part_no_is_not_a_part(self):
        built = build_building(
            [self.SPIRE],
            {"building": "tower", "building:part": "no", "height": "12"},
            0.0,
            self.OPTIONS,
        )
        self.assertTrue(built.is_empty)

    def test_a_degenerate_part_is_still_rejected(self):
        sliver = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 0.01], [0.0, 0.01]])
        built = build_building(
            [sliver],
            {"building:part": "yes", "height": "20"},
            0.0,
            self.OPTIONS,
        )
        self.assertTrue(built.is_empty)


class TerrainDespikeTest(unittest.TestCase):
    """Corrupt Terrarium pixels become cones in the ground mesh.

    The AWS pyramid carries occasional samples whose red channel is off
    by one, decoding a few hundred metres below the surrounding ground.
    Bilinear sampling smears each one across a grid cell, so a handful
    of pixels is enough to punch visible pits through a city.
    """

    CITY_LIMIT = despike_limit(2.7)  # zoom 15, mid latitude

    def test_isolated_pits_are_replaced_by_the_local_median(self):
        field = np.full((32, 32), 60.0)
        field[10, 10] = -339.0
        field[20, 7] = -120.0
        field[20, 8] = -95.0  # spikes arrive in short streaks
        cleaned, repaired = despike(field, self.CITY_LIMIT)
        self.assertEqual(repaired, 3)
        self.assertAlmostEqual(float(cleaned.min()), 60.0, places=6)
        self.assertAlmostEqual(float(cleaned.max()), 60.0, places=6)

    def test_a_real_slope_is_left_alone(self):
        ys, xs = np.mgrid[0:32, 0:32]
        field = 60.0 + 4.0 * xs + 2.0 * ys
        cleaned, repaired = despike(field.astype(np.float64), self.CITY_LIMIT)
        self.assertEqual(repaired, 0)
        np.testing.assert_allclose(cleaned, field)

    def test_a_coarse_zoom_mountain_face_survives(self):
        # 600 m pixels: a 400 m step between neighbours is a real face,
        # so the limit has to scale with the ground sample distance.
        field = np.full((64, 64), 800.0)
        field[:, 32:] += 400.0
        cleaned, repaired = despike(field, despike_limit(600.0))
        self.assertEqual(repaired, 0)
        np.testing.assert_allclose(cleaned, field)

    def test_the_same_step_at_city_resolution_is_a_decode_error(self):
        field = np.full((64, 64), 800.0)
        field[10, 10] += 400.0
        _, repaired = despike(field, self.CITY_LIMIT)
        self.assertEqual(repaired, 1)

    def test_nodata_is_repaired_even_when_it_matches_its_neighbours(self):
        field = np.full((16, 16), 55.0)
        field[4:6, 4:6] = -32768.0
        cleaned, repaired = despike(field, self.CITY_LIMIT)
        self.assertEqual(repaired, 4)
        self.assertAlmostEqual(float(cleaned.min()), 55.0, places=6)


class BridgeTest(unittest.TestCase):
    def test_deck_becomes_a_closed_slab(self):
        line = np.array([[0.0, 0.0], [50.0, 0.0]])
        deck = road_mesh(line, 8.0, lambda x, _y: np.full(len(x), 10.0))
        slab = thicken(deck, 0.5)
        self.assertAlmostEqual(signed_volume(slab), 50 * 8 * 0.5, places=3)
        low, high = slab.bounds()
        self.assertAlmostEqual(float(high[2]), 10.0, places=4)
        self.assertAlmostEqual(float(low[2]), 9.5, places=4)


class VegetationTest(unittest.TestCase):
    def test_scatter_is_deterministic_and_inside_the_polygon(self):
        rings = [SQUARE * 10]  # 100 x 100 m = 1 ha
        options = VegetationOptions(forest_density_per_ha=50.0)
        first = scatter_points(
            rings, options.forest_density_per_ha, np.random.default_rng(7), 500
        )
        second = scatter_points(
            rings, options.forest_density_per_ha, np.random.default_rng(7), 500
        )
        np.testing.assert_allclose(first, second)
        self.assertGreater(len(first), 20)
        self.assertTrue(np.all(first >= 0.0))
        self.assertTrue(np.all(first <= 100.0))

    def test_density_scales_the_count(self):
        rings = [SQUARE * 10]
        sparse = scatter_points(rings, 20.0, np.random.default_rng(1), 5000)
        dense = scatter_points(rings, 200.0, np.random.default_rng(1), 5000)
        self.assertGreater(len(dense), 3 * len(sparse))

    def test_forest_polygons_are_recognised(self):
        parsed = parse_features(
            {
                "elements": [
                    _way(
                        3,
                        [(0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01), (0, 0)],
                        {"natural": "wood"},
                    )
                ]
            }
        )
        self.assertEqual(len(parsed.areas), 1)
        self.assertEqual(parsed.areas[0].kind, KIND_FOREST)

    def test_mapped_trees_come_through_as_points(self):
        parsed = parse_features(
            {
                "elements": [
                    {
                        "type": "node",
                        "id": 5,
                        "lat": 55.79,
                        "lon": 49.12,
                        "tags": {"natural": "tree", "height": "14"},
                    }
                ]
            }
        )
        self.assertEqual(len(parsed.points), 1)
        self.assertEqual(parsed.points[0].tags["height"], "14")


class CustomMaterialTest(unittest.TestCase):
    """Water, asphalt and foliage have no ITU entry and go out custom."""

    def test_custom_material_loads_with_its_constants(self):
        try:
            from sionna.rt import load_scene
        except ImportError:  # pragma: no cover - sionna is a dev extra
            self.skipTest("sionna not installed")

        with tempfile.TemporaryDirectory() as tmp:
            writer = SceneWriter(tmp)
            writer.add_mesh(
                "surface_water",
                surface_mesh([SQUARE], lambda x, _y: np.zeros_like(x)),
                mat.CUSTOM_MATERIALS["water"],
            )
            writer.add_mesh(
                "building_w1",
                extrude_rings([SQUARE + 50.0], 0.0, 10.0),
                mat.itu("concrete", 0.2),
            )
            path = os.path.join(tmp, "scene.xml")
            writer.write_xml(path)

            scene = load_scene(path, merge_shapes=False)
            water = scene.radio_materials["water"]
            self.assertEqual(type(water).__name__, "RadioMaterial")
            self.assertAlmostEqual(
                float(np.asarray(water.relative_permittivity).ravel()[0]),
                77.8,
                places=3,
            )
            self.assertAlmostEqual(
                float(np.asarray(water.conductivity).ravel()[0]),
                2.17,
                places=3,
            )
            concrete = scene.radio_materials["concrete"]
            self.assertEqual(type(concrete).__name__, "ITURadioMaterial")

    def test_shape_and_material_ids_never_collide(self):
        """Mitsuba keeps both in one namespace: a clash fails the parse."""
        with tempfile.TemporaryDirectory() as tmp:
            writer = SceneWriter(tmp)
            writer.add_mesh(
                "water",
                surface_mesh([SQUARE], lambda x, _y: np.zeros_like(x)),
                mat.CUSTOM_MATERIALS["water"],
            )
            ids = {entry.shape_id for entry in writer.shapes}
            ids |= set(writer.material_ids)
            self.assertEqual(len(ids), 2)


class TerrainOverlayTest(unittest.TestCase):
    """Roads and land cover must sit on the ground, not in it."""

    RING = np.array(
        [[10.0, 10.0], [190.0, 10.0], [190.0, 110.0], [10.0, 110.0]]
    )

    @staticmethod
    def _hills(x, y):
        return 12.0 * np.sin(x / 40.0) + 7.0 * np.cos(y / 33.0)

    def test_overlay_follows_the_ground_mesh_exactly(self):
        ground = grid_height_fn(0, 0, 200, 120, self._hills, 25.0)
        overlay = surface_mesh([self.RING], ground, max_edge=4.0)
        under = overlay.vertices[:, 2] - ground(
            overlay.vertices[:, 0], overlay.vertices[:, 1]
        )
        self.assertLess(float(np.abs(under).max()), 1e-3)

    def test_sampling_the_height_field_instead_sinks_into_slopes(self):
        """The premise: the ground is planes, the field is curved."""
        ground = grid_height_fn(0, 0, 200, 120, self._hills, 25.0)
        overlay = surface_mesh([self.RING], self._hills, max_edge=4.0)
        under = overlay.vertices[:, 2] - ground(
            overlay.vertices[:, 0], overlay.vertices[:, 1]
        )
        self.assertGreater(float(np.abs(under).max()), 0.5)

    def test_grid_interpolator_matches_the_grid_nodes(self):
        ground = grid_height_fn(0, 0, 100, 100, self._hills, 25.0)
        nodes = np.array([[0.0, 0.0], [25.0, 50.0], [100.0, 100.0]])
        np.testing.assert_allclose(
            ground(nodes[:, 0], nodes[:, 1]),
            self._hills(nodes[:, 0], nodes[:, 1]),
            atol=1e-6,
        )


class TxPlacementTest(unittest.TestCase):
    """What the CIR-Generator and Scene Preview offer as TX spots.

    Both pages read `analyze_buildings` from `pages.scene_preview.scenes`.
    Before this was fixed it walked every mesh in the scene, so the
    merged window panes — one object spanning the whole city — showed up
    as the tallest "building" and put the TX in mid-air.
    """

    def _write_scene(self, tmp):
        walls = extrude_rings([SQUARE], 0.0, 10.0, cap_top=False)
        roof = build_roof(
            [SQUARE], 10.0, {"roof:shape": "gabled", "roof:height": "4"}
        )
        writer = SceneWriter(tmp)
        writer.add_mesh(
            "building_w1",
            merge_meshes([walls, roof.band]),
            mat.itu("concrete", 0.2),
        )
        writer.add_mesh("roof_w1", roof.surface, mat.itu("concrete", 0.15))
        # Panes of the whole scene in one mesh, far from the building.
        writer.add_mesh(
            "windows",
            extrude_rings([SQUARE + 500.0], 40.0, 41.0),
            mat.itu("glass", 0.01),
        )
        writer.add_mesh(
            "ground",
            surface_mesh(
                [SQUARE * 40 - 200.0], lambda x, _y: np.zeros_like(x)
            ),
            mat.itu("medium_dry_ground", 1.0),
        )
        path = os.path.join(tmp, "scene.xml")
        writer.write_xml(path)
        return path

    def _analyse(self, scene_path):
        try:
            import sionna.rt  # noqa: F401  (registers the mitsuba plugins)
        except ImportError:  # pragma: no cover - sionna is a dev extra
            self.skipTest("sionna not installed")

        from pages.scene_preview.scenes import analyze_buildings

        return analyze_buildings(scene_path, use_cache=False)

    def test_only_buildings_are_offered(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._analyse(self._write_scene(tmp))
        self.assertEqual(list(data), ["building_w1"])

    def test_roof_is_part_of_its_building(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._analyse(self._write_scene(tmp))
        info = data["building_w1"]
        # Ridge at 14 m: the walls alone would stop at 10.
        self.assertAlmostEqual(info["bbox_max"][2], 14.0, places=2)
        self.assertAlmostEqual(info["tx_center"][2], 14.0, places=1)

    def test_corners_are_on_the_roof(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._analyse(self._write_scene(tmp))
        info = data["building_w1"]
        self.assertLessEqual(len(info["tx_corners"]), 4)
        self.assertGreaterEqual(len(info["tx_corners"]), 3)
        for x, y, z in info["tx_corners"]:
            self.assertGreaterEqual(x, -1e-3)
            self.assertLessEqual(x, 10.0 + 1e-3)
            self.assertGreaterEqual(y, -1e-3)
            self.assertLessEqual(y, 10.0 + 1e-3)
            self.assertGreater(z, 9.0)
            self.assertLessEqual(z, 14.0 + 1e-3)
