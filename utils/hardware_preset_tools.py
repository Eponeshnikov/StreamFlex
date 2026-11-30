"""Shared registry parsing and widget helpers for hardware presets."""

from pathlib import Path
from typing import Any

import streamlit as st
import toml


def as_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_preset_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return toml.load(fh)
    except FileNotFoundError:
        return {}
    except toml.TomlDecodeError as exc:
        st.error(f"Failed to parse hardware presets from {path}: {exc}")
        return {}


def preset_by_name(
    items: list[dict[str, Any]], name: str | None
) -> dict[str, Any] | None:
    if not items:
        return None
    for item in items:
        if item.get("name") == name:
            return item
    return items[0]


def set_default_preset_state(
    key: str, items: list[dict[str, Any]], preferred: str | None = None
) -> None:
    if key in st.session_state or not items:
        return
    names = [item.get("name") for item in items]
    st.session_state[key] = preferred if preferred in names else names[0]


def selected_preset_name(state_key: str, default: str) -> str:
    value = st.session_state.get(state_key)
    return default if value is None else str(value)


def save_preset_widget(
    widget_manager: Any, plugin_name: str, widget_name: str, value: Any
) -> None:
    widget_manager.save_widget_state(plugin_name, widget_name, value)
    current = st.session_state.setdefault("current_value", {})
    plugin_current = current.setdefault(plugin_name, {})
    plugin_current[widget_name] = value
    # Target widgets are rendered after the preset controls. Removing their
    # Streamlit keys makes create_widget initialize them from the freshly saved
    # WidgetManager value, without mixing Session State with an explicit value.
    st.session_state.pop(widget_name, None)
    st.session_state.pop(f"{plugin_name}_{widget_name}", None)


def applied_preset_name(
    widget_manager: Any, plugin_name: str, marker: str
) -> str | None:
    value, _ = widget_manager.load_widget_state(plugin_name, marker, None)
    return None if value is None else str(value)


def preset_warning(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "message": message, "details": details}
