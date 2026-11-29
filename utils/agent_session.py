"""Agent session detection for actions that affect shared workspace state."""

from streamlit.elements.lib.agent_spec import is_recording


def is_agent_session() -> bool:
    # The experiment uses an ordinary AppSession with a separate recorder.
    # Request headers and the agent's public session handle are not reliable
    # identifiers for the AppSession executing this script.
    return is_recording()
