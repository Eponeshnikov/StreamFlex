"""ETA estimates, coloured logs and logger setup."""

import os
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from threading import RLock

from loguru import logger

_LOCK = RLock()
_LOG_DIR: Path | None = None
_FILE_SINK: int | None = None


def calculate_eta(total_work, completed_work, time_elapsed) -> float | str:
    """
    Calculate the estimated time remaining (eta) in seconds.

    Parameters:
        total_work (float or int): Total amount of work to be done (e.g., bytes, tasks).
        completed_work (float or int): Amount of work already completed.
        time_elapsed (float): Time elapsed so far in seconds.

    Returns:
        float: Estimated time remaining in seconds, or 0.0 if work is complete.
        None: If eta cannot be estimated due to insufficient data.

    Raises:
        ValueError: If total_work is not positive, or if completed_work or time_elapsed is negative.
    """
    # Input validation
    if total_work <= 0:
        raise ValueError("total_work must be positive")
    if completed_work < 0:
        raise ValueError("completed_work cannot be negative")
    if time_elapsed < 0:
        raise ValueError("time_elapsed cannot be negative")

    # If work is complete or overdone, no time remains
    if completed_work >= total_work:
        return 0.0

    # If no work is done or no time has elapsed, eta cannot be estimated
    if completed_work == 0 or time_elapsed == 0:
        return "Estimated..."

    # Calculate eta: time_elapsed * (remaining_work / completed_work)
    return time_elapsed * (total_work - completed_work) / completed_work


def get_colored_logs(lines=100, log_dir="logs"):
    """
    Retrieve logs and add color based on log level.

    This function reads the most recent log file from the specified directory,
    retrieves the specified number of lines, and applies HTML color formatting
    based on the log level of each line.
    Parameters:
    -----------
    lines : int, optional
        The number of lines to retrieve from the log files. Default is 100.
    log_dir : str, optional
        The directory where log files are stored. Default is 'logs'.

    Returns:
    --------
    str
        A string containing the colored log lines in HTML format.
        If the logs directory is not found, returns an error message in red.
        If no log files are available, returns a warning message in yellow.
        If an error occurs during processing, returns an error message in red.
    """
    try:
        if not os.path.exists(log_dir):
            return "<span style='color: red'>Logs directory not found</span>"

        log_files = [
            os.path.join(log_dir, f)
            for f in os.listdir(log_dir)
            if f.endswith(".log")
        ]
        if not log_files:
            return "<span style='color: yellow'>No log files available</span>"

        latest_file = max(log_files, key=os.path.getmtime)

        with open(latest_file, "rb") as f:
            pos = f.seek(0, os.SEEK_END)
            chunks = []
            found = 0
            while pos and found <= lines:
                end = pos
                pos = max(0, pos - 8192)
                f.seek(pos)
                chunk = f.read(end - pos)
                chunks.append(chunk)
                found += chunk.count(b"\n")
            content = b"".join(reversed(chunks)).decode("utf-8", errors="replace").splitlines(keepends=True)[-lines:]
            colored_lines = []
            for line in content:
                line = escape(line)
                # Add color based on log level
                if "ERROR" in line:
                    colored_lines.append(
                        f"<span style='color: #ff4b4b'>{line}</span>"
                    )
                elif "WARNING" in line:
                    colored_lines.append(
                        f"<span style='color: #faca2b'>{line}</span>"
                    )
                elif "INFO" in line:
                    # Changed INFO to white
                    colored_lines.append(
                        f"<span style='color: #FFFFFF'>{line}</span>"
                    )
                elif "DEBUG" in line:
                    # Changed DEBUG to light blue
                    colored_lines.append(
                        f"<span style='color: #4DCFFF'>{line}</span>"
                    )
                else:
                    colored_lines.append(
                        f"<span style='color: white'>{line}</span>"
                    )
            return "".join(colored_lines)
    except Exception as e:
        return f"<span style='color: red'>Error reading logs: {e!s}</span>"


def logger_init(log_dir="logs"):
    """
    Initialize and configure the logger for both file and console output.

    This function sets up logging to both a file and the console. It creates
    a log directory if it doesn't exist, configures file logging with rotation
    and retention policies, and sets up console logging with color output.

    Parameters:
    -----------
    log_dir : str, optional
        The directory where log files will be stored. Default is 'logs'.

    Returns:
    --------
    None
    """
    global _LOG_DIR, _FILE_SINK
    directory = Path(log_dir).resolve()
    with _LOCK:
        if _LOG_DIR == directory and _FILE_SINK is not None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        logger.remove()
        _FILE_SINK = _add_log_file(directory)
        _LOG_DIR = directory
        logger.add(sys.stderr, level="DEBUG", colorize=True)


def _add_log_file(directory: Path) -> int:
    return logger.add(
        str(directory / "{time:YYYY-MM-DD}.log"),
        rotation="00:00", retention="1 week", level="DEBUG", enqueue=True,
        compression="zip",
    )


def archive_current_log() -> Path | None:
    """Archive the active log after closing its sink, then reopen logging."""
    global _FILE_SINK
    with _LOCK:
        if _LOG_DIR is None or _FILE_SINK is None:
            return None
        now = datetime.now().astimezone()
        path = _LOG_DIR / now.strftime("%Y-%m-%d.log")
        if not path.is_file():
            return None
        saved = _LOG_DIR / "archive" / now.strftime("%Y-%m-%d_%H%M%S_%f.log")
        saved.parent.mkdir(exist_ok=True)
        logger.remove(_FILE_SINK)
        _FILE_SINK = None
        try:
            path.rename(saved)
        finally:
            _FILE_SINK = _add_log_file(_LOG_DIR)
        return saved
