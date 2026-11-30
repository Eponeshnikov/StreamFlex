"""Object colours and radio maps (planar and mesh) on a Plotly figure."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def get_object_color(obj):
    """
    Extract color/texture information from a scene object.
    Returns RGB color as hex string.
    """
    try:
        if hasattr(obj, "radio_material") and obj.radio_material is not None:
            mat = obj.radio_material
            if hasattr(mat, "color"):
                color = mat.color
                rgb = np.array(color)
                return f"#{int(rgb[0] * 255):02x}{int(rgb[1] * 255):02x}{int(rgb[2] * 255):02x}"
    except Exception:
        pass
    return "lightgray"


def radio_map_to_numpy(radio_map, metric, tx_idx, db_scale):
    """
    Convert radiomap data to numpy array with proper scaling

    :param radio_map: RadioMap instance
    :param metric: Metric to extract ('path_gain', 'rss', 'sinr')
    :param tx_idx: Transmitter index (None for max over all TXs)
    :param db_scale: Whether to convert to dB scale
    :return: numpy array of radiomap values
    """
    if metric == "path_gain":
        data = radio_map.path_gain
    elif metric == "rss":
        data = radio_map.rss
    elif metric == "sinr":
        data = radio_map.sinr
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if tx_idx is not None:
        data = data[tx_idx]
    else:
        import drjit as dr

        data = dr.max(data, axis=0)

    data_np = data.numpy()
    return _power_to_db(data_np, metric) if db_scale else data_np


def _power_to_db(power, metric):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(power) + (30 if metric == "rss" else 0)


def _vertex_power(face_power, indices, n_vertices):
    """Average incident faces in linear scale, leaving unobserved vertices missing."""
    valid = np.isfinite(face_power) & (face_power >= 0)
    summed = np.zeros(n_vertices)
    counts = np.zeros(n_vertices, dtype=np.int64)
    for index in indices:
        np.add.at(summed, index[valid], face_power[valid])
        np.add.at(counts, index[valid], 1)
    return np.divide(summed, counts, out=np.full(n_vertices, np.nan), where=counts > 0)


# Max radiomap cells per axis sent to Plotly. A go.Surface / Mesh3d with
# millions of cells (small cell_size + large area) serializes a huge JSON
# payload and hangs/crashes the browser's WebGL renderer. We decimate the
# *display* grid above this cap; the full-resolution map is still used for
# RX sampling and metrics — only the on-screen trace is coarsened.
MAX_RADIOMAP_CELLS_PER_AXIS = 400


def add_planar_radiomap_to_figure(
    fig,
    radio_map,
    metric="path_gain",
    tx_idx=None,
    db_scale=True,
    vmin=None,
    vmax=None,
    colorscale="Viridis",
    show_colorbar=True,
    opacity=0.8,
):
    """
    Add a planar radiomap to a Plotly figure.
    """
    from sionna.rt import PlanarRadioMap

    if not isinstance(radio_map, PlanarRadioMap):
        raise TypeError("This function only works with PlanarRadioMap")

    data_np = radio_map_to_numpy(radio_map, metric, tx_idx, db_scale)
    num_cells_y, num_cells_x = data_np.shape

    # Decimate the display grid so the browser can render it (see the
    # MAX_RADIOMAP_CELLS_PER_AXIS note). Strided slicing keeps the full
    # spatial extent; only the on-screen resolution is reduced.
    step_y = max(1, int(np.ceil(num_cells_y / MAX_RADIOMAP_CELLS_PER_AXIS)))
    step_x = max(1, int(np.ceil(num_cells_x / MAX_RADIOMAP_CELLS_PER_AXIS)))
    data_np = data_np[::step_y, ::step_x]
    try:
        centers = radio_map.cell_centers[::step_y, ::step_x, :].numpy()
        x, y, z = np.moveaxis(centers, -1, 0)
    except Exception as e:
        st.error(f"Could not reconstruct radiomap grid from bbox: {e}")
        return

    finite_data = data_np[np.isfinite(data_np)]
    if vmin is None:
        vmin = np.min(finite_data) if finite_data.size > 0 else 0
    if vmax is None:
        vmax = np.max(finite_data) if finite_data.size > 0 else 1

    if db_scale:
        colorbar_title = (
            f"{metric.upper()} [dBm]"
            if metric == "rss"
            else f"{metric.upper()} [dB]"
        )
    else:
        colorbar_title = metric.upper()
    custom_data_stacked = data_np[..., None]

    fig.add_trace(
        go.Surface(
            x=x,
            y=y,
            z=z,
            surfacecolor=data_np,
            customdata=custom_data_stacked,
            cmin=vmin,
            cmax=vmax,
            colorscale=colorscale,
            opacity=opacity,
            showscale=show_colorbar,
            name=f"RadioMap ({metric})",
            hovertemplate=(
                f"{metric}: "
                + "%{customdata[0]:.2f}<br>X: %{x:.2f}m<br>Y: %{y:.2f}m<br>Z: %{z:.2f}m<br><extra></extra>"
            ),
            colorbar={"title": colorbar_title, "x": 1.02}
            if show_colorbar
            else None,
            showlegend=True,
            legendgroup="Radiomap",
            hoverinfo="name",
        )
    )


def add_mesh_radiomap_to_figure(
    fig,
    radio_map,
    metric="path_gain",
    tx_idx=None,
    db_scale=True,
    vmin=None,
    vmax=None,
    colorscale="Viridis",
    show_colorbar=True,
    opacity=0.8,
):
    """
    Add a mesh-based radiomap to a Plotly figure
    """
    from sionna.rt import MeshRadioMap

    if not isinstance(radio_map, MeshRadioMap):
        raise TypeError("This function only works with MeshRadioMap")

    face_power = radio_map_to_numpy(radio_map, metric, tx_idx, False)
    mesh = radio_map.measurement_surface
    vertices = mesh.vertex_positions_buffer().numpy()
    faces = mesh.faces_buffer().numpy()

    x, y, z = vertices[0::3], vertices[1::3], vertices[2::3]
    i, j, k = faces[0::3], faces[1::3], faces[2::3]

    # Add slight visual offset to avoid z-fighting with the actual ground object
    z = z + 0.05

    data_np = _power_to_db(face_power, metric) if db_scale else face_power
    finite_data = data_np[np.isfinite(data_np)]
    if vmin is None:
        vmin = np.min(finite_data) if finite_data.size > 0 else 0
    if vmax is None:
        vmax = np.max(finite_data) if finite_data.size > 0 else 1

    if db_scale:
        colorbar_title = (
            f"{metric.upper()} [dBm]"
            if metric == "rss"
            else f"{metric.upper()} [dB]"
        )
    else:
        colorbar_title = metric.upper()

    vertex_values = _vertex_power(face_power, (i, j, k), len(x))
    if db_scale:
        vertex_values = _power_to_db(vertex_values, metric)

    fig.add_trace(
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            intensity=vertex_values,
            cmin=vmin,
            cmax=vmax,
            colorscale=colorscale,
            opacity=opacity,
            showscale=show_colorbar,
            name=f"RadioMap ({metric})",
            hovertemplate=(
                f"{metric}: %{{intensity:.2f}}<br>"
                "X: %{x:.2f}m<br>Y: %{y:.2f}m<br>Z: %{z:.2f}m<br>"
                "<extra></extra>"
            ),
            colorbar={"title": colorbar_title, "x": 1.02}
            if show_colorbar
            else None,
            showlegend=True,
            legendgroup="Radiomap",
            hoverinfo="name",
        )
    )
