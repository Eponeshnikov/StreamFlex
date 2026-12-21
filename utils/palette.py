"""Semantic colors for CIR plots, antenna markers and ray renderers."""

_LIGHT = {
    "measured": "#17618d",
    "simulated": "#9b4b10",
    "truth": "#7846a1",
    "detected": "#007768",
    "error": "#b4233a",
    "tx": "#ad431a",
    "rx": "#165c92",
    "variants": ("#9b4b10", "#7250a1", "#09755f", "#8d535f"),
}

_DARK = {
    "measured": "#91ccff",
    "simulated": "#ffb064",
    "truth": "#d3aeff",
    "detected": "#72dbc6",
    "error": "#ff97a7",
    "tx": "#ff9a69",
    "rx": "#7ec6ff",
    "variants": ("#ffb064", "#d3aeff", "#79d9a6", "#f4a8c5"),
}

# Sionna's published color values. The CSS strings work in Plotly and Three.js.
SIONNA_PATH_COLORS = {
    "los": "rgb(128,128,128)",
    "specular": "rgb(153,153,255)",
    "diffuse": "rgb(153,255,153)",
    "refraction": "rgb(255,153,153)",
    "diffraction": "rgb(232,130,236)",
}


def signal_colors(dark: bool = False) -> dict[str, str | tuple[str, ...]]:
    return dict(_DARK if dark else _LIGHT)
