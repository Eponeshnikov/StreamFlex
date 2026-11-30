"""Coverage for the receiver's run folder: with "Save Results in File" on, it
must only persist artifacts the payload actually references.

A response that nothing points at can never be reclaimed — the saver's
streaming cleanup only deletes files listed in the parquet — so one 2160-config
run left 116 GB of unreferenced .bin behind (convolution + wavelet output
dropped because "Signal" was unselected)."""

import os
import shutil

from testlib import (
    FULL_CHAIN,
    assert_clean,
    recv_ws,
    run_app,
    shared_data,
    small_chain_ws,
)

RECEIVER_ROOT = os.path.join("output_data", "plugins", "optimal_receiver")


def _run_dirs():
    if not os.path.isdir(RECEIVER_ROOT):
        return set()
    return {
        os.path.join(RECEIVER_ROOT, name)
        for name in os.listdir(RECEIVER_ROOT)
        if os.path.isdir(os.path.join(RECEIVER_ROOT, name))
    }


def _referenced_paths(payload):
    """Every file path the receiver payload points at."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)
        elif isinstance(node, str) and node.endswith((".bin", ".pickle")):
            found.add(os.path.abspath(node))

    walk(payload)
    return found


def _saving_recv_ws(save_signal, wavelet):
    """Receiver states with the per-block "Save Results in File" pill on."""
    states = recv_ws(wavelet=wavelet, save_signal=save_signal)
    for block in ("Convolution", "Wavelet Denoising", "Peak Detection"):
        states["Optimal Receiver"][f"enable_cache_save_file_{block}"] = [
            "Save Results in File",
            "Use np.memmap",
        ]
    return states


def _run_and_collect(save_signal, wavelet):
    before = _run_dirs()
    try:
        at = run_app(
            FULL_CHAIN,
            small_chain_ws(recv=_saving_recv_ws(save_signal, wavelet)),
        )
        assert_clean(at)
        new_dirs = _run_dirs() - before
        written = {
            os.path.abspath(os.path.join(d, f))
            for d in new_dirs
            for f in os.listdir(d)
        }
        payload = shared_data(at)["optimal_receiver"]
        return written, _referenced_paths(payload), payload
    finally:
        for directory in _run_dirs() - before:
            shutil.rmtree(directory, ignore_errors=True)


def test_no_orphan_files_when_signal_unselected():
    """ "Signal" off: the response is dropped from the payload, so neither the
    convolution nor the denoised output may be written to the run folder."""
    written, referenced, _ = _run_and_collect(
        save_signal=False, wavelet="sym4"
    )
    assert written, "the run wrote no files at all — check the save pills"
    assert written <= referenced, (
        "unreferenced files left in the run folder: "
        f"{sorted(written - referenced)}"
    )


def test_no_orphan_files_with_signal_and_wavelet():
    """ "Signal" on with denoising: only the denoised response is reported, so
    the pre-wavelet convolution output must not be persisted either."""
    written, referenced, _ = _run_and_collect(save_signal=True, wavelet="sym4")
    assert written, "the run wrote no files at all — check the save pills"
    assert written <= referenced, (
        "unreferenced files left in the run folder: "
        f"{sorted(written - referenced)}"
    )


def test_response_still_persisted_when_requested():
    """The guard must not swallow a response that is actually reported:
    "Signal" on without denoising still writes it as a referenced file."""
    written, referenced, payload = _run_and_collect(
        save_signal=True, wavelet=None
    )
    responses = [cfg["results"]["response"] for cfg in payload]
    assert all(r is not None and r["save_file"] for r in responses)
    response_paths = _referenced_paths(responses)
    assert response_paths, "no response file path in the payload"
    assert response_paths <= written
    assert written <= referenced
