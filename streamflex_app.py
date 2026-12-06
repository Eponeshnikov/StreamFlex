import hashlib
import os
import shutil
import time
from datetime import datetime

import psutil
import streamlit as st
from loguru import logger

from data_manager import DataManager
from plugin_manager import PluginManager
from session_guard import detached_runs, install_session_guards
from state_manager import AUTOSAVE_NAME, StateManager
from utils import (
    STORAGE_ROOTS,
    all_cache_dirs,
    all_tmp_dirs,
    get_colored_logs,
    logger_init,
)
from utils.agent_session import is_agent_session
from utils.i18n import tr
from utils.logs import archive_current_log
from widget_manager import WidgetManager


class SnapshotError(RuntimeError):
    """A snapshot could not be saved or deleted."""


class Toc:
    def __init__(self):
        self._items = []
        self._placeholder = None

    def title(self, text):
        self._markdown(text, "h1")

    def header(self, text):
        self._markdown(text, "h2", " " * 2)

    def subheader(self, text):
        self._markdown(text, "h3", " " * 4)

    def placeholder(self, sidebar=False):
        self._placeholder = st.sidebar.empty() if sidebar else st.empty()

    def generate(self):
        if self._placeholder:
            self._placeholder = self._placeholder.container()
            self._placeholder.subheader("Table of Contents", divider="blue")
            self._placeholder.markdown(
                "\n".join(self._items), unsafe_allow_html=True
            )

    def _markdown(self, text, level, space=""):
        key = "".join([c if c.isalnum() else "-" for c in text]).lower()

        st.markdown(
            f"<{level} id='{key}' style='color: #5DADE2; font-style: italic;'>{text}</{level}><hr style='margin: 15px 0; background-color: #5DADE2; height: 1px; border: none;'>",
            unsafe_allow_html=True,
        )
        self._items.append(f"{space}* <a href='#{key}'>{text}</a>")


toc = Toc()


def get_dir_size(directory):
    """
    Calculate total size of all files in a directory (recursively) in bytes

    Args:
        directory (str): Path to directory

    Returns:
        int: Total size in bytes (0 if directory doesn't exist)
    """
    total_size = 0
    if not os.path.exists(directory):
        return 0

    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            try:
                total_size += os.path.getsize(filepath)
            except OSError:
                continue
    return total_size


def format_size(size_bytes):
    """
    Convert size in bytes to human-readable format

    Args:
        size_bytes (int): Size in bytes

    Returns:
        str: Formatted size string (e.g., "1.23 MB")
    """
    if size_bytes == 0:
        return "0 bytes"

    units = ["bytes", "KB", "MB", "GB", "TB"]
    unit_index = 0

    while size_bytes >= 1024 and unit_index < len(units) - 1:
        size_bytes /= 1024
        unit_index += 1

    return f"{size_bytes:.2f} {units[unit_index]}"


def get_cache_sizes():
    """
    Get sizes of all cache directories

    Returns:
        dict: Dictionary with sizes of each directory in bytes
              Format: {
                  'tmp': {'size_bytes': int, 'formatted': str},
                  'cache': {'size_bytes': int, 'formatted': str},
                  'output': {'size_bytes': int, 'formatted': str}
              }
    """
    # Summed over every root: the scratch and results locations are per-plugin
    # choices, so one session's files can sit on both disks and a hard-coded
    # folder would under-report.
    totals = {
        "tmp": sum(get_dir_size(d) for d in all_tmp_dirs()),
        "cache": sum(get_dir_size(d) for d in all_cache_dirs()),
        "output": sum(get_dir_size(r) for r in STORAGE_ROOTS.values()),
    }
    return {
        name: {"size_bytes": size, "formatted": format_size(size)}
        for name, size in totals.items()
    }


def clear_cache_dirs(
    clear_cache=False, clear_output=False, cache_categories=None
):
    """
    Clear specified cache directories with options for selective clearing.
    Clears temporary files only with cache files.

    Args:
        clear_cache (bool): Clear all files in .cache directory (if True) or selected categories (if False)
        clear_output (bool): Clear all files in output_data directory
        cache_categories (list): List of categories to clear from .cache directory

    Returns:
        tuple: (success, message) where success is boolean and message is status string
    """

    def _unlink_files(directory, keep=None):
        """Delete the plain files directly inside ``directory``.

        ``keep`` filters by ``cache_result``'s ``Category^hash.ext`` naming;
        None deletes everything. Returns how many files went. A
        ``Category^hash.parts`` directory -- the resumable blocks of a
        ray-tracing entry that never finished -- goes with its category.
        """
        if not os.path.exists(directory):
            return 0
        deleted = 0
        for filename in os.listdir(directory):
            if keep is not None and filename.split("^")[0] not in keep:
                continue
            file_path = os.path.join(directory, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                    deleted += 1
                elif filename.endswith(".parts") and os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                    deleted += 1
            except Exception as e:
                logger.error(f"Failed to delete {file_path}: {e}")
        return deleted

    try:
        cleared = []

        if clear_cache and sum(_unlink_files(d) for d in all_tmp_dirs()):
            cleared.append("temporary files")

        # Clear .cache directories
        if clear_cache:
            categories = set(cache_categories) if cache_categories else None
            if sum(_unlink_files(d, categories) for d in all_cache_dirs()):
                cleared.append(
                    f"selected cache categories: {', '.join(cache_categories)}"
                    if cache_categories
                    else "entire cache"
                )

        # Clear the results roots
        if clear_output and sum(
            _unlink_files(root) for root in STORAGE_ROOTS.values()
        ):
            cleared.append("output files")

        if not cleared:
            return False, "Nothing was cleared (no options selected)"

        return True, f"Successfully cleared: {', '.join(cleared)}"

    except Exception as e:
        logger.error(f"Cache clearing failed: {e}")
        return False, f"Failed to clear: {e!s}"


# One ``plugins/`` directory per results root: which disk a run landed on is
# a per-plugin choice, so both have to be listed and both have to stay
# deletable.
PLUGIN_OUTPUT_ROOTS = tuple(
    os.path.join(root, "plugins") for root in STORAGE_ROOTS.values()
)


def list_plugin_outputs(roots=PLUGIN_OUTPUT_ROOTS):
    """
    Enumerate the per-run artifacts each plugin writes under <root>/plugins.

    Plugins with a "save results to file" option (SignalChannelizer,
    OptiReceiver) dump their heavy payloads into
    ``<root>/plugins/<plugin>/<timestamp>/``, and ResultsSaver writes its
    parquets next to them. Those are the only parts of a results root that are
    disposable once the results have been processed — everything else
    (processed/, dataset/, models/, first_component/) must stay.

    Args:
        roots (tuple): Base folders holding the per-plugin subfolders.

    Returns:
        dict: ``{plugin_name: [(entry_name, path, size_bytes), ...]}`` with the
              entries of every plugin sorted newest first, merged across roots.
    """
    if isinstance(roots, str):
        roots = (roots,)
    collected = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for plugin_name in os.listdir(root):
            plugin_dir = os.path.join(root, plugin_name)
            if os.path.islink(plugin_dir) or not os.path.isdir(plugin_dir):
                continue
            entries = collected.setdefault(plugin_name, [])
            for entry_name in os.listdir(plugin_dir):
                entry_path = os.path.join(plugin_dir, entry_name)
                if os.path.islink(entry_path):
                    continue
                try:
                    size = (
                        get_dir_size(entry_path)
                        if os.path.isdir(entry_path)
                        else os.path.getsize(entry_path)
                    )
                    mtime = os.path.getmtime(entry_path)
                except OSError:
                    continue
                entries.append((entry_name, entry_path, size, mtime))

    outputs = {}
    for plugin_name in sorted(collected):
        entries = sorted(
            collected[plugin_name], key=lambda item: item[3], reverse=True
        )
        outputs[plugin_name] = [
            (name, path, size) for name, path, size, _ in entries
        ]
    return outputs


def delete_plugin_outputs(paths, roots=PLUGIN_OUTPUT_ROOTS):
    """
    Delete plugin run folders/files, refusing anything outside a plugins/ root.

    Args:
        paths (list): Paths previously reported by :func:`list_plugin_outputs`.
        roots (tuple): Guard directories — nothing outside them is removed.

    Returns:
        tuple: ``(removed, freed_bytes, errors)``
    """
    if isinstance(roots, str):
        roots = (roots,)
    roots_abs = [os.path.abspath(root) for root in roots]
    bounds = [(root, os.path.realpath(root)) for root in roots_abs]
    removed, errors = [], []
    freed = 0

    def _inside_a_root(path_abs):
        if os.path.islink(path_abs):
            return False
        path_real = os.path.realpath(path_abs)
        for root_abs, root_real in bounds:
            if path_abs == root_abs or path_real == root_real:
                continue
            try:
                if (
                    os.path.commonpath([root_abs, path_abs]) == root_abs
                    and os.path.commonpath([root_real, path_real]) == root_real
                ):
                    return True
            except ValueError:
                continue
        return False

    for path in paths:
        path_abs = os.path.abspath(path)
        if not _inside_a_root(path_abs):
            errors.append(f"{path}: outside {', '.join(roots)}, skipped")
            continue
        try:
            if os.path.isdir(path_abs):
                size = get_dir_size(path_abs)
                shutil.rmtree(path_abs)
            elif os.path.exists(path_abs):
                size = os.path.getsize(path_abs)
                os.unlink(path_abs)
            else:
                continue
            freed += size
            removed.append(path)
            logger.info(f"Removed plugin output {path} ({format_size(size)})")
        except OSError as e:
            logger.error(f"Failed to delete {path}: {e}")
            errors.append(f"{path}: {e}")

    return removed, freed, errors


def plugin_output_cleanup_ui():
    """Per-plugin cleanup of the run folders under output_data/plugins."""
    st.caption(
        "Remove the per-run files written by the plugins' *save results to "
        "file* option. Only `output_data/plugins/` is touched — datasets, "
        "models and processed results stay."
    )
    outputs = list_plugin_outputs()
    if not outputs:
        st.info("No plugin output folders yet.")
        return

    plugin_names = sorted(outputs)
    plugin_choice = st.selectbox(
        "Plugin",
        plugin_names,
        format_func=lambda name: (
            f"{name} ({format_size(sum(e[2] for e in outputs[name]))})"
        ),
        key="plugin_output_cleanup_plugin",
    )
    entries = outputs.get(plugin_choice, [])
    if not entries:
        st.info(f"'{plugin_choice}' has no output files.")
        return

    sizes = {
        path: size for _, path, size in entries
    }

    select_all = st.checkbox(
        f"Select all {len(entries)} runs",
        key="plugin_output_cleanup_all",
    )
    if select_all:
        selected_paths = list(sizes)
    else:
        selected_paths = st.multiselect(
            "Runs (newest first)",
            list(sizes),
            format_func=lambda path: f"{path} — {format_size(sizes[path])}",
            key="plugin_output_cleanup_runs",
        )

    selected_size = sum(sizes[path] for path in selected_paths)
    confirmed = False
    if selected_paths:
        selection_id = hashlib.sha256(
            "\0".join(sorted(selected_paths)).encode()
        ).hexdigest()
        confirmed = st.text_input(
            f"Type {plugin_choice!r} to confirm deletion",
            key=f"plugin_output_cleanup_confirm_{selection_id}",
        ) == plugin_choice

    if st.button(
        f"🗑️ Delete selected ({format_size(selected_size)})",
        key="plugin_output_cleanup_delete",
        disabled=not confirmed,
    ) and confirmed:
        removed, freed, errors = delete_plugin_outputs(selected_paths)
        if removed:
            st.success(
                f"Deleted {len(removed)} entries, freed {format_size(freed)}"
            )
        if errors:
            st.error("\n\n".join(errors))
        if not removed and not errors:
            st.info("Nothing to delete.")


@st.fragment
def cache_management_ui():
    """Streamlit UI for cache management operations"""
    with st.expander(" Clear Cache Directories", icon="🧹"):
        # col1, col2 = st.columns([9, 1], vertical_alignment='top')
        # col1.subheader("Clear Cache Directories")
        st.button(
            "Refresh",
            key="refresh_cache_btn",
            icon=":material/restart_alt:",
            type="primary",
        )
        sizes = get_cache_sizes()
        col1, col2, col3, col4 = st.tabs(
            [".tmp", ".cache", "Output", "Plugins"]
        )
        with col1:
            st.metric(".tmp Size", sizes["tmp"]["formatted"])
        with col2:
            st.metric(".cache Size", sizes["cache"]["formatted"])
        with col3:
            st.metric("Output Size", sizes["output"]["formatted"])
        with col4:
            st.metric(
                "Plugin Outputs Size",
                format_size(sum(get_dir_size(r) for r in PLUGIN_OUTPUT_ROOTS)),
            )
        # Cache files section
        clear_select = st.pills(
            "Select folder for clearing",
            [".cache + .tmp", "output_data"],
            selection_mode="multi",
            key="clear_trash_select",
        )
        clear_cache_box = ".cache + .tmp" in clear_select
        # cache_categories = set()
        # cache_dir = ".cache"
        # if os.path.exists(cache_dir):
        #     for filename in os.listdir(cache_dir):
        #         if '^' in filename:  # Changed to handle new format
        #             cache_categories.add(filename.split('^')[0])

        # clear_all_cache = st.toggle("Clear ALL cached data", key="clear_all_cache")
        # if cache_categories:
        #     selected_categories = st.multiselect(
        #         "Or select categories to clear:",
        #         sorted(cache_categories),
        #         disabled=clear_all_cache
        #     )

        clear_output = "output_data" in clear_select
        global_targets = []
        if clear_cache_box:
            global_targets.extend([*all_cache_dirs(), *all_tmp_dirs()])
        if clear_output:
            global_targets.extend(STORAGE_ROOTS.values())
        confirmed = False
        if global_targets:
            st.caption("Files directly under " + ", ".join(f"`{root}`" for root in global_targets))
            confirmed = st.text_input("Type CLEAR to confirm", key=f"clear_confirm_{tuple(clear_select)}") == "CLEAR"

        if st.button(
            "🗑️ Execute Clearing",
            key="execute_clearing",
            disabled=not confirmed,
        ):
            success, msg = clear_cache_dirs(
                clear_cache=clear_cache_box,
                clear_output=clear_output,
                cache_categories=None,
            )
            if success:
                st.success(msg)
            else:
                st.error(msg)

    with st.expander(" Clear Plugin Outputs", icon="🔌"):
        plugin_output_cleanup_ui()


@st.fragment
def session_state_manager():
    toggle_state = st.toggle("Show Session State", key="show_session_state")
    if toggle_state:
        st.json(st.session_state, expanded=3)
        st.button("Refresh")
    else:
        st.info("Session state hidden")


# Logging configuration
logger_init()


def _trace_session_events():
    """Record who asks streamlit to stop a running script.

    A stop request raises StopException, which derives from BaseException and
    therefore leaves no trace in the app's own handlers. This version of
    streamlit does not log back messages either, so wrap the single funnel all
    three sources go through — the client's `stop_script` message, session
    shutdown, and websocket disconnect — and log the caller.
    """
    import traceback

    from streamlit.runtime.app_session import AppSession

    if getattr(AppSession, "_streamflex_traced", False):
        return

    original_request_script_stop = AppSession.request_script_stop

    def request_script_stop(self, *args, **kwargs):
        callers = " <- ".join(
            f"{frame.name}:{frame.lineno}"
            for frame in reversed(traceback.extract_stack()[-6:-1])
        )
        logger.bind(class_name="streamlit").warning(
            f"request_script_stop for session "
            f"{getattr(self, 'id', '?')} via {callers}"
        )
        return original_request_script_stop(self, *args, **kwargs)

    AppSession.request_script_stop = request_script_stop
    AppSession._streamflex_traced = True  # ty: ignore[missing-attribute]

    # The disconnect itself is decided one layer lower: uvicorn/websockets know
    # the close code (1009 = message too big, 1006 = abnormal, ...). Those are
    # stdlib-logging records that only reach stderr, so mirror them into the
    # loguru file.
    import logging

    class _ToLoguru(logging.Handler):
        def emit(self, record):
            # Routine chatter (session lifecycle, runtime states) goes to TRACE
            # so it stays out of the DEBUG log; anything at WARNING or above
            # keeps its own level, since that is where close codes show up.
            level = (
                record.levelname
                if record.levelno >= logging.WARNING
                else "TRACE"
            )
            logger.bind(class_name=record.name).log(level, record.getMessage())

    handler = _ToLoguru()
    for name in (
        "uvicorn.error",
        "websockets",
        "websockets.server",
        "streamlit.runtime.runtime",
        "streamlit.runtime.websocket_session_manager",
    ):
        stdlib_logger = logging.getLogger(name)
        stdlib_logger.setLevel(logging.DEBUG)
        if not any(isinstance(h, _ToLoguru) for h in stdlib_logger.handlers):
            stdlib_logger.addHandler(handler)

    from streamlit.runtime.runtime_util import get_max_message_size_bytes
    from streamlit.web.server.starlette.starlette_server import (
        _get_websocket_settings,
    )

    logger.bind(class_name="streamlit").info(
        f"websocket settings: ping(interval, timeout)="
        f"{_get_websocket_settings()}, "
        f"max_message_size={get_max_message_size_bytes() / 1024**2:.0f}MB"
    )

    # How much is actually pushed at the client, and whether one message gets
    # near the size limit right before a disconnect.
    original_enqueue = AppSession._enqueue_forward_msg
    big_message_mb = 5

    def _enqueue_forward_msg(self, msg):
        try:
            size = msg.ByteSize()
            total = getattr(self, "_streamflex_bytes", 0) + size
            self._streamflex_bytes = total
            if size > big_message_mb * 1024**2:
                logger.bind(class_name="streamlit").warning(
                    f"forward msg {size / 1024**2:.1f}MB "
                    f"(type '{msg.WhichOneof('type')}'), "
                    f"session total {total / 1024**2:.1f}MB"
                )
        except Exception:  # never break rendering over instrumentation
            pass
        return original_enqueue(self, msg)

    AppSession._enqueue_forward_msg = _enqueue_forward_msg

    # Streamlit disconnects a client whose send queue overflows ("slow clients
    # (bad network, paused tabs)"), and that disconnect is what stops the run.
    # Watch the queue depth, and widen the limit: a single remote user over a
    # ~9 Mbit link cannot drain a heavy CIR render within 500 pending messages.
    from streamlit.web.server.starlette import (
        starlette_websocket as _ws_module,
    )

    send_queue_size = 20000
    _ws_module.WEBSOCKET_MAX_SEND_QUEUE_SIZE = send_queue_size  # ty: ignore[invalid-assignment]

    original_write = _ws_module.StarletteSessionClient.write_forward_msg

    def write_forward_msg(self, msg):
        queue = getattr(self, "_send_queue", None)
        if queue is not None:
            # A client that connected before this module first ran (e.g. the
            # tab that reconnects after a server restart) got its queue
            # sized from the old constant; widen it in place.
            if 0 < queue.maxsize < send_queue_size:
                queue._maxsize = send_queue_size
            depth = queue.qsize()
            if depth and depth % 250 == 0:
                logger.bind(class_name="streamlit").warning(
                    f"client send queue depth {depth}/{queue.maxsize} "
                    "— client is not draining"
                )
        try:
            return original_write(self, msg)
        except Exception:
            logger.bind(class_name="streamlit").error(
                "write_forward_msg failed: closed="
                f"{getattr(self, '_closed', None) and self._closed.is_set()}, "
                f"queue={queue.qsize() if queue else '?'}/"
                f"{queue.maxsize if queue else '?'}"
            )
            raise

    _ws_module.StarletteSessionClient.write_forward_msg = write_forward_msg


_trace_session_events()
# Also installed from app.py, which is what covers the offline pages; the
# call is idempotent and keeps this module standalone.
install_session_guards()


def load_monitor():
    """
    Display real-time CPU and memory usage metrics using Streamlit components.

    This function creates a two-column layout to show:
    1. CPU usage as a percentage and progress bar
    2. Memory usage as a percentage and progress bar

    It also displays warning messages if CPU or memory usage exceeds 90%.

    Note:
    This function relies on the Streamlit (st) and psutil libraries to be imported and available.
    """
    cpu_percent = psutil.cpu_percent()
    mem_percent = psutil.virtual_memory().percent
    grid = st.grid(2, min_column_width=150, key="system_resources")
    with grid.cell():
        st.metric("CPU Usage", f"{cpu_percent}%")
        st.progress(cpu_percent / 100)

    with grid.cell():
        st.metric("Memory Usage", f"{mem_percent}%")
        st.progress(mem_percent / 100)

    # Optional: Add warning thresholds
    if cpu_percent > 90:
        st.error("High CPU usage detected!")
    if mem_percent > 90:
        st.error("High Memory usage detected!")


@st.fragment(run_every="1s")
def live_load_monitor():
    load_monitor()


@st.fragment
def rerun_bttn():
    rerun_all = st.button(
        "Rerun all", type="primary", icon=":material/autorenew:", key="rerun_all"
    )
    if rerun_all:
        st.rerun(scope="app")


def autoresume_state(state_mgr, data_mgr, widget_mgr):
    """Load the autosaved state into a fresh session, once.

    A reload always gets a new session (streamlit's reconnect id never leaves
    the page it was created in), so this is what makes closing the browser and
    coming back continue instead of reset. `session_guard` covers the other
    half: the run itself is not stopped when the tab goes away.

    Must be called before the plugin multiselect is created — the restored
    selection is written straight into its session-state key.
    """
    if st.session_state.get("_autosave_restored"):
        return
    # Set before restoring, not after: a failed restore must not be retried on
    # every rerun of the session.
    st.session_state["_autosave_restored"] = True

    if not state_mgr.autosave_settings().get("enabled", True):
        return
    if not state_mgr.autosave_status():
        return

    with st.spinner("♻️ Restoring the previous session..."):
        selected_plugins = state_mgr.restore_autosave(data_mgr, widget_mgr)
    if selected_plugins is None:
        return

    st.session_state["selected_plugins"] = selected_plugins
    st.session_state["_autosave_resumed"] = True
    logger.info(
        "Resumed session from autosave with {} plugins selected",
        len(selected_plugins),
    )


def autosave_state(state_mgr, data_mgr, widget_mgr):
    """Write the autosave at the end of a run. Never raises at the caller.

    The widgets half is written every run; the data bus is throttled by
    `autosave_data_due`, since it can run to gigabytes. A failure disables
    further attempts for this session rather than repeating the same
    traceback on every rerun — an unpicklable object in the data bus would
    otherwise fail forever.
    """
    if not state_mgr.autosave_settings().get("enabled", True):
        return
    if st.session_state.get("_autosave_broken"):
        return

    include_data = state_mgr.autosave_data_due(
        st.session_state.get("_autosave_duration", 0.0),
        st.session_state.get("_autosave_written_at"),
    )
    try:
        duration = state_mgr.autosave(
            data_mgr,
            widget_mgr,
            st.session_state.get("selected_plugins", []),
            include_data=include_data,
        )
    except Exception as e:
        st.session_state["_autosave_broken"] = True
        logger.warning("Autosave disabled for this session: {}", e)
        return

    if include_data:
        st.session_state["_autosave_duration"] = duration
        st.session_state["_autosave_written_at"] = time.time()


def autosave_ui(state_mgr, data_mgr, widget_mgr):
    """Sidebar controls for the autosave: toggle, status, restore, delete."""
    settings = state_mgr.autosave_settings()
    enabled = st.toggle(
        "Resume after reload",
        value=settings.get("enabled", True),
        help=(
            "Save widgets and the data bus to snapshots/_autosave*.pkl and "
            "load them back into the next session. Widgets are written every "
            "run; the data bus at most every few minutes, since it can be "
            "gigabytes."
        ),
    )
    if enabled != settings.get("enabled", True):
        # The toggle already triggered this run; persist and carry on rather
        # than forcing a second full rerun of a heavy page.
        state_mgr.save_autosave_settings({**settings, "enabled": enabled})

    status = state_mgr.autosave_status()
    if not status:
        st.caption("No autosave yet.")
        return

    for name, (mtime, size) in sorted(status.items()):
        label = "data + widgets" if name == AUTOSAVE_NAME else "widgets"
        stamp = datetime.fromtimestamp(mtime).astimezone().strftime("%H:%M:%S")
        st.caption(f"{label}: {stamp}, {size / 1024**2:.1f} MB")

    if st.session_state.get("_autosave_resumed"):
        st.caption("✅ This session was resumed from the autosave.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("♻️ Restore", key="autosave_restore_btn"):
            selected_plugins = state_mgr.restore_autosave(
                data_mgr, widget_mgr
            )
            if selected_plugins is None:
                st.error("❌ Failed to restore autosave")
            else:
                st.session_state["selected_plugins"] = selected_plugins
                st.session_state["_autosave_resumed"] = True
                st.rerun()
    with col2:
        drop = st.checkbox("Confirm dropping autosave", key="autosave_drop_confirm")
        if st.button("🗑️ Drop", key="autosave_drop_btn", disabled=not drop):
            state_mgr.clear_autosave()
            st.rerun()


def _wait_for_detached_run():
    """Hold the plugins back while another tab's run is still going.

    A fresh page load gets a new session while the old one keeps running
    detached (`session_guard`). This one then restores the autosave, finds
    Generate set and would start the same work again beside it -- the same
    scene in more solver processes, racing it for the card. So it waits;
    the detached run writes its results to the cache and output folders,
    and once it has finished a rerun here picks them up.
    """
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    others = detached_runs(exclude=ctx.session_id if ctx else None)
    if not others or st.session_state.get("_run_beside_detached"):
        return False
    since = datetime.fromtimestamp(min(run["since"] for run in others))
    st.warning(
        f"A run from a closed tab is still going (detached since "
        f"{since:%H:%M:%S}). Plugins are not run here until it finishes -- "
        "it writes its results to the cache, and a rerun after that "
        "picks them up instead of tracing again.",
        icon=":material/hourglass_top:",
    )
    left, right = st.columns(2)
    left.button(
        "Check again", icon=":material/refresh:", key="detached_run_check"
    )
    if right.button(
        "Run plugins here anyway",
        icon=":material/play_arrow:",
        key="detached_run_override",
        help="Starts this tab's plugin chain next to the detached run.",
    ):
        st.session_state["_run_beside_detached"] = True
        st.rerun()
    return True


def global_trigger_onclick():
    st.session_state.pop("_streamflex_run_links", None)
    st.session_state["global_trigger"] = True
    st.session_state["timestemp"] = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")


def global_trigger():
    """Styled global trigger with visual feedback and enhanced UI"""
    st.markdown("### ⚡ Global Control")
    if snapshot := st.session_state.get("_snapshot_loaded_for_run"):
        st.caption(tr(f"Loaded snapshot · {snapshot}", f"Загруженный снимок · {snapshot}"))

    if st.button(
        "Execute Global Trigger",
        type="primary",
        width="stretch",
        icon="⚡",
        help="Trigger action across all plugins simultaneously",
        on_click=global_trigger_onclick,
        key="execute_global_trigger",
    ):
        st.toast("Trigger activated system-wide!", icon=":material/flash_on:")


def snapshot_management_ui(state_mgr, data_mgr, widget_mgr):
    st.header("📸 Snapshot Management")

    # Save Snapshot
    with st.expander("💾 Save Snapshot", expanded=True):
        snapshot_name = st.text_input("Name your snapshot")
        include_data = st.checkbox("Include plugin results", value=False)
        if st.button("💾 Save", key="save_btn"):
            if snapshot_name:
                try:
                    selected_plugins = st.session_state.get(
                        "selected_plugins", []
                    )
                    if state_mgr.save_snapshot(
                        snapshot_name,
                        data_mgr,
                        widget_mgr,
                        selected_plugins,
                        include_data=include_data,
                    ):
                        logger.info(f"Saved snapshot: {snapshot_name}")
                        st.success(f"✅ Saved: {snapshot_name}")
                    else:
                        raise SnapshotError("Snapshot save failed")
                except Exception as e:
                    logger.error(f"Save error: {e}")
                    st.error("❌ Failed to save snapshot")
            else:
                st.warning("⚠️ Please enter a snapshot name")

    # Load/Delete Snapshots
    with st.expander("📂 Manage Snapshots", expanded=True):
        snapshots = state_mgr.list_snapshots()
        selected_snapshot = st.selectbox(
            "Available snapshots", snapshots, key="snap_sel"
        )
        confirmed = (
            st.text_input(
                "Type the snapshot name to delete it",
                key=f"delete_snapshot_confirm_{selected_snapshot}",
            ) == selected_snapshot
            if selected_snapshot else False
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📂 Load", key="load_btn", disabled=not selected_snapshot):
                try:
                    selected_plugins = state_mgr.load_snapshot(
                        selected_snapshot, data_mgr, widget_mgr
                    )
                    if selected_plugins is not None:
                        st.session_state.selected_plugins = (
                            selected_plugins
                        )
                        st.session_state["_snapshot_loaded_for_run"] = selected_snapshot
                        st.session_state["_snapshot_show_run"] = True
                        st.session_state.pop("_streamflex_run_links", None)
                        logger.info(
                            f"Loaded snapshot: {selected_snapshot}"
                        )
                        st.success(f"✅ Loaded: {selected_snapshot}")
                        st.rerun()
                except Exception as e:
                    logger.error(f"Load error: {e}")
                    st.error("❌ Failed to load snapshot")

        with col2:
            if st.button("🗑️ Delete", key="del_btn", disabled=not confirmed):
                try:
                    if state_mgr.delete_snapshot(selected_snapshot):
                        logger.info(
                            f"Deleted snapshot: {selected_snapshot}"
                        )
                        st.success(f"✅ Deleted: {selected_snapshot}")
                        st.rerun()
                    else:
                        raise SnapshotError("Snapshot delete failed")
                except Exception as e:
                    logger.error(f"Delete error: {e}")
                    st.error("❌ Failed to delete snapshot")
    with st.expander("♻️ Auto-resume", expanded=False):
        autosave_ui(state_mgr, data_mgr, widget_mgr)


def main():
    # Plugins read this key by index, so it must exist on the very first run of
    # a session. setdefault (not a plain assignment) keeps the value written by
    # the trigger's on_click callback, which fires before this rerun.
    st.session_state.setdefault("global_trigger", False)
    st.session_state.setdefault(
        "timestemp", datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    )
    st.set_page_config(page_title="StreamFlex", layout="wide")

    st.title("StreamFlex")

    # Initialize managers with logging
    try:
        logger.info("Initializing application managers")
        data_mgr = DataManager()
        widget_mgr = WidgetManager()
        plugin_mgr = PluginManager()
        state_mgr = StateManager()
        logger.success("Managers initialized successfully")
    except Exception as e:
        logger.error(f"Manager initialization failed: {e}")
        st.error("Failed to initialize application components")
        return

    agent = is_agent_session()

    # Before any widget is created: a restored selection is written into the
    # multiselect's session-state key, which only counts ahead of the widget.
    if not agent:
        autoresume_state(state_mgr, data_mgr, widget_mgr)

    # Sidebar Section
    run_controls = None
    with st.sidebar:
        if not agent:
            if st.session_state.pop("_snapshot_show_run", False):
                st.session_state["workspace_sidebar_section"] = "Run"
            section = st.segmented_control(
                "Workspace", ("Run", "Snapshots", "Storage"),
                default="Run", key="workspace_sidebar_section",
                format_func=lambda value: {
                    "Run": tr("Run", "Запуск"),
                    "Snapshots": tr("Snapshots", "Снимки"),
                    "Storage": tr("Storage", "Хранилище"),
                }[value],
            ) or "Run"
            if section == "Snapshots":
                snapshot_management_ui(state_mgr, data_mgr, widget_mgr)
            elif section == "Storage":
                cache_management_ui()
            else:
                run_controls = st.empty()
                if st.session_state["global_trigger"]:
                    run_controls.info(tr("Running pipeline…", "Цепочка выполняется…"))
        toc.placeholder(sidebar=True)
        with st.expander(
            "Rerun Control",
            expanded=False,
            icon=":material/published_with_changes:",
        ):
            rerun_bttn()

    if not agent and not st.session_state.get("selected_plugins"):
        st.caption(tr("Tools for radio-channel simulation, CIR analysis and key generation.", "Рабочая среда для моделирования радиоканалов, анализа CIR и экспериментов с генерацией ключей."))
        base = str(st.get_option("server.baseUrlPath") or "").strip("/")
        prefix = f"/{base}/" if base else "/"
        paths = st.session_state.get("_navigation_paths", ())
        with st.container(horizontal=True):
            if "cir_lab" in paths:
                st.link_button(tr("Compare measurements and simulation", "Сравнить измерение и модель"), f"{prefix}cir_lab?tab=comparison")
                st.link_button(tr("Browse measured CIRs", "Открыть измеренные CIR"), f"{prefix}cir_lab?tab=datasets")
            if "key_generation" in paths:
                st.link_button(tr("Key generation", "Генерация ключей"), f"{prefix}key_generation")
        st.markdown(tr("**Processing chain**", "**Цепочка обработки**"))
    # Plugin Selection
    available_plugins = list(plugin_mgr.available_plugin_paths())
    selected_plugins = st.multiselect(
        tr("Processing plugins", "Плагины цепочки"),
        available_plugins,
        key="selected_plugins",
        help=tr("Select tools for your own simulation or processing workflow.", "Выберите инструменты для собственного сценария моделирования или обработки."),
    )

    # Plugin Execution
    try:
        if selected_plugins and not _wait_for_detached_run():
            plugin_mgr.load_plugins(selected_plugins)
            st.subheader(tr("Active plugins", "Активные плагины"))
            for plugin_name in selected_plugins:
                with st.container():
                    plugin = plugin_mgr.plugins.get(plugin_name)
                    if plugin:
                        try:
                            toc.header(f"{plugin_name}")
                            plugin.run_notification(
                                data_mgr, widget_mgr, manage_resources=True
                            )
                            logger.info(f"Executed plugin: {plugin_name}")
                        except Exception as e:
                            logger.error(f"Plugin {plugin_name} failed: {e}")
                            st.error(f"❌ Error in {plugin_name}: {e!s}")
                        except BaseException as e:
                            # Streamlit's StopException/RerunException derive from
                            # BaseException, so an interrupted run leaves no trace
                            # in the handler above. Name it, then let it through.
                            logger.warning(
                                f"Plugin {plugin_name} interrupted by "
                                f"{type(e).__module__}.{type(e).__name__}: {e!r}"
                            )
                            raise
                    else:
                        st.error(f"Plugin unavailable: {plugin_name}")
            toc.generate()
    finally:
        # Must run even when the script is interrupted: otherwise the trigger
        # stays latched and every later rerun regenerates everything.
        st.session_state["global_trigger"] = False

    # Placed right after the chain rather than at the end of the script, so
    # the state a long run produced is on disk before the debug console (or
    # anything else below) gets a chance to fail or be interrupted.
    if agent:
        return
    if run_controls is not None:
        with run_controls.container():
            global_trigger()
            if links := st.session_state.get("_streamflex_run_links"):
                st.markdown(tr("**Run outputs**", "**Результаты запуска**"))
                for url, label in links.items():
                    st.link_button(label, url, key=f"run_output_{url}")
    autosave_state(state_mgr, data_mgr, widget_mgr)

    # Enhanced Debug Section
    console = st.sidebar.expander("🔍 Debug Console", key="streamflex_debug", on_change="rerun")
    if not console.open:
        return
    with console:
        st.subheader("📊 System Resources (Beta)")
        real_time_monitor = st.checkbox(
            "Enable real time monitor", key="real_time_monitor"
        )
        if real_time_monitor:
            live_load_monitor()
        else:
            load_monitor()
        tab1, tab2 = st.tabs(["📝 Session State", "📟 Terminal Output"])

        with tab1:
            session_state_manager()

        with tab2:
            # Colored log display with auto-scroll (existing code)
            # st.iframe: components.v1.html is removed after Streamlit
            # 2026-06; an HTML string is embedded the same way, with JS.
            st.iframe(
                f"""
                <div id="logContainer" 
                    style="
                        height: 300px;
                        overflow-y: auto;
                        background-color: #262730;
                        color: white;
                        padding: 10px;
                        border-radius: 5px;
                        font-family: monospace;
                        white-space: pre-wrap;
                    ">
                    {get_colored_logs(100)}
                </div>
                <script>
                    // Auto-scroll to bottom. The frame sits in a tab that is
                    // hidden on load (zero height, nothing to scroll), so
                    // scroll again once it is laid out / becomes visible.
                    var container = document.getElementById('logContainer');
                    function toBottom() {{
                        container.scrollTop = container.scrollHeight;
                    }}
                    toBottom();
                    window.addEventListener('load', toBottom);
                    window.addEventListener('resize', toBottom);
                </script>
                """,
                height=300,
            )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Refresh All"):
                st.rerun()
        with col2:
            if st.button("Archive current log"):
                try:
                    archived = archive_current_log()
                except OSError as error:
                    st.error(str(error))
                else:
                    if archived is not None:
                        st.toast(f"Log archived to `{archived}`")
                        st.rerun()
                    st.info("No active log to archive.")


if __name__ == "__main__":
    main()
