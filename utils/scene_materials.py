"""One sRGB palette for survey, solver and playback meshes. No changes to RF materials."""

import re
from xml.etree import ElementTree as ET

# Aliases encode the same surface in survey and solver XMLs.
MATERIALS = {
    "m_walls": "#c8bfad",
    "brick": "#c8bfad",
    "concrete": "#aaa9a1",
    "m_equipment": "#89949c",
    "plasterboard": "#d4d1c5",
    "chipboard": "#b69c7d",
    "table_chipboard_25mm": "#b69c7d",
    "wood": "#87745d",
    "stack_chair_plywood": "#927457",
    "metal": "#64727e",
    "copper_cladding": "#cc773e",
    "window_infill_polymer": "#b2c2c8",
    "lowe": "#85a7b9",
    "glass": "#688498",
    "sweep_frames": "#496b7b",
    "sweep_moving_plate": "#d89b3a",
    "operator": "#406f85",
    "measurement_vehicle": "#c8ccca",
    "asphalt": "#55595a",
    "campus_paving": "#afa99b",
    "campus_lawn": "#77904e",
    "campus_road_paint": "#e8e2c6",
    "campus_brick": "#a57861",
    "campus_concrete": "#b8b4a9",
    "wet_ground": "#73614d",
    "medium_dry_ground": "#84745d",
    "very_dry_ground": "#96846a",
    "foliage": "#567b3d",
    "hedge": "#496e3e",
    "water": "#428199",
    "roof_tiles": "#928a7c",
    "whitewashed_wood": "#d3d0c3",
    "marble": "#d5d4cb",
    "bike_trim": "#406577",
    "frame_metal": "#607079",
    "round_metal": "#697983",
    "louver": "#859095",
    "m_frame_metal": "#68717a",
    "m_facade_metal": "#879297",
    "m_frame_wood": "#785c46",
    "m_glass": "#688498",
}


def _hex(rgb):
    return "#" + "".join(
        f"{round(255 * min(1.0, max(0.0, c))):02x}" for c in rgb
    )


def canopy_color(thickness):
    """Use one continuous scale for all material bands, including partial scenes."""
    depth = max(0.0, float(thickness))
    t = depth / (depth + 0.008)
    return _hex([0.66 - 0.51 * t, 0.79 - 0.47 * t, 0.37 - 0.18 * t])


def material_color(name):
    key = re.sub(r"_?\d+$", "", name.lower().removeprefix("itu_"))
    key = key.removeprefix("wiworld_furniture_").removesuffix("_mat")
    return MATERIALS.get(key)


def xml_palette(path):
    """For unknown materials, respect explicit XML colours, never loader RNG."""
    result = {}
    for material in ET.parse(path).findall("bsdf"):
        name = material.get("id", "")
        color = material_color(name)
        if name.startswith("canopy"):
            depth = material.find("float[@name='thickness']")
            if depth is not None:
                color = canopy_color(depth.get("value"))
        if not color:
            rgb = material.find("rgb[@name='color']")
            if rgb is not None:
                values = rgb.get("value", "").replace(",", " ").split()
                if len(values) == 3:
                    color = _hex(map(float, values))
        result[name] = color or "#a6aaac"
    return result
