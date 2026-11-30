"""Streamlit harness for the autosave/resume tests.

Two runs of this app are two separate AppTest sessions, which is the only
honest way to test "close the browser and come back": the save run puts
state into a session and writes the autosave, the restore run starts with an
empty session_state and has to get that state back off disk.

Driven by env vars so the app itself stays trivial:
    STREAMFLEX_AUTOSAVE_TEST_DIR   snapshots directory to use
    STREAMFLEX_AUTOSAVE_TEST_MODE  "save" | "save_widgets_only" | "restore"
"""

import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data_manager import DataManager
from state_manager import StateManager
from widget_manager import WidgetManager

mode = os.environ["STREAMFLEX_AUTOSAVE_TEST_MODE"]
state_mgr = StateManager(snapshots_dir=os.environ["STREAMFLEX_AUTOSAVE_TEST_DIR"])
data_mgr = DataManager()
widget_mgr = WidgetManager()

if mode in {"save", "save_widgets_only"}:
    data_mgr.set_data("cir_generator", {"id": 7})
    widget_mgr.save_widget_state("CIR Generator", "batch_size", 128)
    state_mgr.autosave(
        data_mgr,
        widget_mgr,
        ["CIR Generator", "Signal Channelizer"],
        include_data=mode == "save",
    )
    st.write("saved")
else:
    selected = state_mgr.restore_autosave(data_mgr, widget_mgr)
    st.write(repr(selected))
    st.write(repr(data_mgr.get_data("cir_generator")))
    st.write(repr(widget_mgr.peek_widget_state("CIR Generator", "batch_size")))
