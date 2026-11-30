"""Session-local interface language shared across Streamlit pages."""

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

LANGUAGE_KEY = "streamflex_language"
LANGUAGES = {"en": "English", "ru": "Русский"}
DEFAULT_LANGUAGE = "en"


def language() -> str:
    if get_script_run_ctx(suppress_warning=True) is not None:
        selected = st.session_state.get(LANGUAGE_KEY)
        if selected in LANGUAGES:
            return selected
    return DEFAULT_LANGUAGE


def tr(english: str, russian: str) -> str:
    return russian if language() == "ru" else english


def language_picker() -> None:
    st.sidebar.selectbox(
        "Language / Язык",
        tuple(LANGUAGES),
        format_func=LANGUAGES.__getitem__,
        key=LANGUAGE_KEY,
    )
