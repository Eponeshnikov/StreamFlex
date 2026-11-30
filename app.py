import os
import tomllib
from functools import partial

import streamlit as st
import yaml  # Required to parse the config file

from project_paths import PROJECT
from session_guard import install_session_guards
from utils import (
    configure_joblib_temp_folder,
    logger,
    release_scene_memory,
    sweep_orphaned_joblib_folders,
)
from utils.i18n import language_picker, tr
from utils.memmap_scratch import PRIVATE_MEMMAP_DIR
from utils.storage import all_tmp_dirs
from utils.workers import sweep_orphaned_process_dirs

PUBLIC_PAGES = {"csv_plot_editor.py", "plotly_style_configurator.py"}

# Every page runs through this entry script, so this is the one place that
# covers the offline pages too: without it a closed tab aborts a peaks-
# processing or training run exactly the way it aborts a plugin chain.
install_session_guards()

# ...and the same reason puts these two here. joblib hands its workers'
# array arguments over through a spill folder, and left to itself it picks
# /dev/shm — tmpfs, i.e. RAM that belongs to no process: it is in neither
# the app's RSS nor the cgroup's usage, and it outlives whatever made it.
# A run killed for using too much memory therefore leaves its spill behind
# for the *next* run to start against (measured: 50 GiB from two processes
# that had already died). So the folder is moved onto a disk, and start-up
# is the only moment after such a death when anything can sweep up.
_joblib_folder = configure_joblib_temp_folder()
_swept, _swept_bytes = sweep_orphaned_joblib_folders()
if _swept:
    logger.info(
        f"Reclaimed {_swept_bytes / 1024**3:.1f} GiB from {_swept} joblib "
        f"spill folder(s) left behind by processes that are gone."
    )


@st.cache_resource(ttl="10m", show_spinner=False)
def _sweep_worker_scratch():
    removed = sweep_orphaned_process_dirs(all_tmp_dirs(), PRIVATE_MEMMAP_DIR)
    if removed:
        logger.info("Reclaimed {} private scratch directories from dead workers", removed)
    return removed


_sweep_worker_scratch()


# --- Helper Function for Formatting Titles ---
def format_title(filename):
    """
    Formats a filename into a human-readable title.
    - Removes the .py extension.
    - Replaces underscores with spaces.
    - Capitalizes the title.
    - Removes the 'Private ' prefix if it exists.
    """
    name_without_extension = os.path.splitext(filename)[0]
    title = name_without_extension.replace("_", " ").title()
    if title.startswith("Private "):
        title = title.replace("Private ", "", 1)
    return title


# --- Functions for Loading and Applying Config Rules ---
def load_config(path="configs/page_categories.yaml"):
    """Loads the category configuration from a YAML file."""
    try:
        with open(PROJECT / path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        st.error(
            f"Configuration file not found at '{path}'. Please create it."
        )
        return None
    except yaml.YAMLError as e:
        st.error(f"Error parsing YAML file: {e}")
        return None


def check_file_match(filename, rules, match_type):
    """
    Checks if a filename matches a set of rules.
    - filename: The name of the file to check.
    - rules: A list of rule dictionaries (e.g., {'type': 'startswith', 'value': 'prefix'}).
    - match_type: 'all' (all rules must pass) or 'any' (at least one rule must pass).
    """
    results = []
    for rule in rules:
        rule_type = rule.get("type")
        value = rule.get("value")
        if rule_type == "startswith":
            results.append(filename.startswith(value))
        elif rule_type == "contains":
            results.append(value in filename)
        elif rule_type == "endswith":
            results.append(filename.endswith(value))

    if match_type == "all":
        return all(results)
    elif match_type == "any":
        return any(results)
    return False


def switch_to_canonical_page(page: st.Page, defaults: dict[str, str]) -> None:
    query = {key: st.query_params.get_all(key) for key in st.query_params}
    for key, value in defaults.items():
        query.setdefault(key, [value])
    st.switch_page(page, query_params=query)


# --- Main Application Logic ---

# Select the locale before navigation and page widgets are built.
language_picker()
config = load_config()

# Initialize the pages dictionary with a default page
pages = {
    tr("Home", "Главная"): [
        st.Page(
            "streamflex_app.py",
            title=tr("Overview", "Обзор"),
            icon=":material/hub:",
            default=True,
            url_path="",
        ),
    ],
}

if config and "categories" in config:
    # Dynamically add keys for each configured category and a default "Resources" category
    for category, details in config["categories"].items():
        pages[tr(category, details.get("title_ru", category))] = []
    resources = tr("Tools", "Инструменты")
    pages[resources] = []

    # Get the list of files from the 'pages' directory
    try:
        files_in_pages = os.listdir(PROJECT / "pages")
    except FileNotFoundError:
        st.error(
            "The 'pages' directory was not found. Please ensure it exists."
        )
        files_in_pages = []

    # Files listed under `exclude` in the config are import-only modules
    # (e.g. shared configuration) that live under pages/ but are not pages —
    # skip them so they don't show up as nav entries.
    excluded_files = set(config.get("exclude", []))
    page_options = config.get("pages", {})
    private_pages = {name for name in page_options if name.startswith("private_")}
    local_pages = PROJECT / "configs/local_pages.toml"
    if local_pages.is_file():
        private_pages = set()
        try:
            with local_pages.open("rb") as handle:
                names = tomllib.load(handle).get("private")
            if not isinstance(names, list) or not all(
                isinstance(name, str) for name in names
            ):
                raise ValueError("Expected an array of page names under 'private'")
            private_pages = set(names)
            private_pages.update(
                name for name, options in page_options.items()
                if private_pages.intersection(options.get("replaces", []))
            )
        except (OSError, ValueError) as error:
            st.error(f"Cannot read the private page selection: {error}")

    # Scan pages directory and assign files to categories. Files ending in
    # `_worker.py` are import-only helpers that must live under pages/ (so
    # multiprocessing can pickle them by qualified name) but are not pages —
    # skip them so they don't show up as blank nav entries.
    for filename in sorted(files_in_pages):
        if (
            filename.endswith(".py")
            and not filename.endswith("_worker.py")
            and filename not in excluded_files
            and (
                not filename.startswith("private_")
                or filename in PUBLIC_PAGES
                or filename in private_pages
            )
        ):
            page_path = f"pages/{filename}"
            options = page_options.get(filename, {})
            title = options.get("title", format_title(filename))
            page = st.Page(
                page_path,
                title=tr(title, options.get("title_ru", title)),
                icon=options.get("icon"),
                visibility=options.get("visibility", "visible"),
                url_path=options.get("url_path") or os.path.splitext(filename)[0],
            )

            matched_category = None
            # Check the file against the rules from the config
            for category, details in config["categories"].items():
                rules = details.get("rules", [])
                match_type = details.get("match", "all")
                if check_file_match(filename, rules, match_type):
                    matched_category = tr(category, details.get("title_ru", category))
                    break  # Stop at the first matching category

            section = pages[matched_category or resources]
            section.append(page)
            for alias, query in options.get("aliases", {}).items():
                section.append(st.Page(
                    partial(switch_to_canonical_page, page, query),
                    title=page.title,
                    url_path=alias,
                    visibility="hidden",
                ))

# Remove any empty categories before displaying the navigation
final_pages = {category: pgs for category, pgs in pages.items() if pgs}
st.session_state["_navigation_paths"] = {
    page.url_path for section in final_pages.values() for page in section
}

# Create and run the navigation
if final_pages:
    pg = st.navigation(final_pages, position="top")
    # Leaving a page drops the scenes it loaded and hands their VRAM back:
    # the Position Selector traces radio maps and ray casts in this process,
    # and Dr.Jit keeps every byte it ever used until asked (20 GB measured).
    _previous_page = st.session_state.get("_active_page")
    if _previous_page is not None and _previous_page != pg.url_path:
        _freed = release_scene_memory()
        logger.info(f"Left page '{_previous_page}': {_freed / 2**30:.1f} GiB VRAM released")
    st.session_state["_active_page"] = pg.url_path
    pg.run()
else:
    st.warning("No pages were found or configured.")
