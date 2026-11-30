"""Streamlit harness for AppTest-driven plugin-chain tests.

The test process passes a JSON spec through the STREAMFLEX_TEST_SPEC env
var:

    {
      "plugins": ["gold", "iq", "pulse", ...],   # execution order
      "widget_states": {"<plugin name>": {"<widget>": <serialized value>}},
      "global_trigger": true
    }

Widget states are seeded into st.session_state.widget_states *before* the
plugins run, so every `Plugin.create_widget` call picks them up exactly as
if the user had set them in the UI (values must be in the serialized form
each widget stores: selectboxes → option index, multiselects/pills → the
raw selection, number/text inputs → the raw value).

The real DataManager/WidgetManager are used, so plugins communicate through
the same in-memory bus as in production.
"""

import importlib.util
import json
import os
import sys
from datetime import datetime
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

spec = json.loads(os.environ.get("STREAMFLEX_TEST_SPEC", "{}"))

st.session_state["global_trigger"] = bool(spec.get("global_trigger", True))
st.session_state["timestemp"] = (
    datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
)

if "widget_states" not in st.session_state:
    st.session_state["widget_states"] = {}
for _plugin_name, _states in (spec.get("widget_states") or {}).items():
    st.session_state["widget_states"].setdefault(_plugin_name, {}).update(
        _states
    )

# Direct session-state seeding for widgets whose create_widget value_param
# doesn't match the widget signature (their WidgetManager state is ignored;
# in the live app they persist through st.session_state[key] instead).
for _key, _value in (spec.get("session_state") or {}).items():
    st.session_state[_key] = _value

from data_manager import DataManager
from widget_manager import WidgetManager

data_manager = DataManager()
widget_manager = WidgetManager()

# key → (plugin file, class name, stable sys.modules key). The module key is
# shared where several plugin classes live in one file, and kept stable so
# repeated AppTest runs inside one pytest process reuse the loaded module.
PLUGIN_DEFS = {
    "gold": (
        "plugins/CodeGenerator/plugin.py",
        "GoldCodeGenerator",
        "sf_mod_codegen",
    ),
    "mseq": (
        "plugins/CodeGenerator/plugin.py",
        "MSequenceGenerator",
        "sf_mod_codegen",
    ),
    "kasami": (
        "plugins/CodeGenerator/plugin.py",
        "KasamiCodeGenerator",
        "sf_mod_codegen",
    ),
    "iq": ("plugins/IQGenerator/plugin.py", "IQGenerator", "sf_mod_iq"),
    "pulse": (
        "plugins/Pulse-Shaping/plugin.py",
        "PulseShaping",
        "sf_mod_pulse",
    ),
    "cir": ("plugins/CIR-Generator/plugin.py", "CIRGenerator", "sf_mod_cir"),
    "channel": (
        "plugins/SignalChannelizer/plugin.py",
        "ChannelApplication",
        "sf_mod_channel",
    ),
    "receiver": (
        "plugins/OptiReceiver/plugin.py",
        "OptimalReceiver",
        "sf_mod_receiver",
    ),
    "saver": (
        "plugins/ResultsSaverPlugin/plugin.py",
        "SaveResultsPlugin",
        "sf_mod_saver",
    ),
}


# ---------------------------------------------------------------------------
# Hardware presets
# ---------------------------------------------------------------------------
# Every hardware-carrying plugin copies its selected preset into the widget
# state the first time it sees it, and records that in an `_applied_*`
# marker so later manual edits survive. Two consequences for tests:
#
#   * The app deliberately starts on a real device ("NI Ettus USRP X410"),
#     so an unconfigured chain measures that SDR's front end rather than the
#     signal processing. Tests want the ideal devices unless they say
#     otherwise.
#   * Without a marker, the copy happens during the run and overwrites
#     whatever the spec seeded. Pre-seeding the marker with the signature of
#     the preset that will be selected puts the run in the state these tests
#     actually describe: preset applied earlier, fields then edited.
#
# `hardware_presets` in the spec overrides the preset names; each entry is
# a state key suffix -> preset name.
IDEAL_PRESETS = {
    "hardware_tx_base_preset_name": "Ideal TX",
    "hardware_tx_mobile_preset_name": "Ideal TX",
    "hardware_rx_base_preset_name": "Ideal RX",
    "hardware_rx_mobile_preset_name": "Ideal RX",
    "hardware_sync_preset_name": "ideal_common_clock",
}

# plugin key -> (hardware_presets module path, module key,
#                [(marker widget name, registry list, state key)])
PRESET_MARKERS = {
    "pulse": (
        "plugins/Pulse-Shaping/hardware_presets.py",
        "sf_hw_pulse",
        "Pulse-Shaping",
        [
            (
                "_applied_tx_base_preset_0",
                "tx_presets",
                "hardware_tx_base_preset_name",
            ),
            (
                "_applied_tx_mobile_preset_0",
                "tx_presets",
                "hardware_tx_mobile_preset_name",
            ),
        ],
    ),
    "channel": (
        "plugins/SignalChannelizer/hardware_presets.py",
        "sf_hw_channel",
        "Signal Channelizer",
        [
            (
                "_applied_sync_preset_0",
                "sync_presets",
                "hardware_sync_preset_name",
            )
        ],
    ),
    "receiver": (
        "plugins/OptiReceiver/hardware_presets.py",
        "sf_hw_receiver",
        "Optimal Receiver",
        [
            (
                "_applied_rx_base_preset",
                "rx_presets",
                "hardware_rx_base_preset_name",
            ),
            (
                "_applied_rx_mobile_preset",
                "rx_presets",
                "hardware_rx_mobile_preset_name",
            ),
            (
                "_applied_rx_sync_preset",
                "sync_presets",
                "hardware_sync_preset_name",
            ),
        ],
    ),
}


def _load_module(rel_path, module_key):
    if module_key in sys.modules:
        return sys.modules[module_key]
    module_spec = cast(ModuleSpec, importlib.util.spec_from_file_location(
        module_key, os.path.join(ROOT, rel_path)
    ))
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_key] = module
    try:
        cast(SourceFileLoader, module_spec.loader).exec_module(module)
    except Exception:
        del sys.modules[module_key]
        raise
    return module


if spec.get("hardware_presets") != "app_defaults":
    for _state_key, _name in {
        **IDEAL_PRESETS,
        **(spec.get("hardware_presets") or {}),
    }.items():
        st.session_state[_state_key] = _name

    for _plugin_key in spec.get("plugins", []):
        _entry = PRESET_MARKERS.get(_plugin_key)
        if _entry is None:
            continue
        _rel, _mod_key, _plugin_name, _markers = _entry
        _hw = _load_module(_rel, _mod_key)
        _registry = _hw.load_hardware_presets()
        _seeded = st.session_state["widget_states"].setdefault(
            _plugin_name, {}
        )
        for _marker, _list_name, _state_key in _markers:
            _wanted = st.session_state.get(_state_key)
            _preset = next(
                (
                    item
                    for item in _registry.get(_list_name, [])
                    if item.get("name") == _wanted
                ),
                None,
            )
            if _preset is not None and _marker not in _seeded:
                _seeded[_marker] = _hw._preset_signature(_preset)

executed = []
for plugin_key in spec.get("plugins", []):
    rel_path, class_name, module_key = PLUGIN_DEFS[plugin_key]
    module = _load_module(rel_path, module_key)
    plugin = getattr(module, class_name)()
    st.header(plugin.get_name())
    plugin.run(data_manager, widget_manager)
    executed.append(plugin_key)

st.session_state["executed_plugins"] = executed
st.success("harness complete")
