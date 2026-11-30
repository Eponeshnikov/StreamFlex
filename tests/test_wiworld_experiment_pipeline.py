"""WiWorld MAT to saved complex CIR and unlabelled peak features."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import polars as pl
from streamlit.testing.v1 import AppTest
from testlib import (
    CIR,
    SESSION,
    assert_clean,
    merge,
    recv_ws,
    run_app,
    saver_ws,
    shared_data,
    to_complex,
)

from pages.datasets import wiworld


def test_wiworld_pipeline(tmp_path, monkeypatch):
    taps = np.zeros((3, wiworld.TAPS), dtype=np.complex64)
    taps[:, 50] = (0.7 + 0.5j) * np.arange(1, 4)
    taps[:, 57] = 0.4 + 0.3j
    provider = tmp_path / "source.mat"
    compound = np.empty(taps.T.shape, [("real", "<f4"), ("imag", "<f4")])
    compound["real"], compound["imag"] = taps.T.real, taps.T.imag
    with h5py.File(provider, "w") as stream:
        stream.create_dataset("CIR/data", data=compound)

    index = pd.DataFrame({
        "mat": [provider.name] * 3,
        "mat_path": [str(provider)] * 3,
        "ordinal": [49, 149, 249],
        "row": [0, 1, 2],
        "t_s": [0.001003, 0.003050, 0.005097],
    })
    monkeypatch.setattr(wiworld, "index", lambda band: index)
    monkeypatch.setattr(
        wiworld, "measurement",
        lambda band: {"frequencyMHz": 3700, "dt_ns": 5, "taps": wiworld.TAPS},
    )

    archive = tmp_path / "output_data/plugins/resultsaver/wiworld.parquet"
    state = merge(
        {CIR: {"config_0_model_type": 4},
         SESSION: {"CIR Generator_config_0_wiworld_count": 3}},
        recv_ws(norm="rician_aware", peak_height=0.05),
        saver_ws("optimal_receiver", str(archive), stream=True),
        {"Save Results Plugin": {"selected_sources": ["cir_generator"]}},
    )
    app = run_app(["cir", "pulse", "channel", "receiver", "saver"], state)
    assert_clean(app)
    bus = shared_data(app)
    assert not bus.get("pulse_shaping")
    assert not bus.get("signal_channelizer")
    source = bus["cir_generator"][0]
    assert source["config_info"]["parameters"]["snapshot_ids"] == [49, 149, 249]
    assert source["results"]["tau"].size == 0
    raw = source["results"]["additional"]["taps_analysis"]
    np.testing.assert_array_equal(to_complex(raw).reshape(taps.shape), taps)
    response = bus["optimal_receiver"][0]["results"]["response"]["data"]
    np.testing.assert_array_equal(to_complex(response).reshape(taps.shape), taps)

    for path in (archive, archive.with_name("wiworld_processed.parquet")):
        row = pl.read_parquet(path).row(0, named=True)
        original = row["cir_generator.results"]["additional"]["taps_analysis"]
        np.testing.assert_array_equal(
            to_complex(original).reshape(taps.shape), taps,
        )

    project = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    peaks = AppTest.from_file(str(project / "pages/private_peaks_processing.py")).run()
    next(w for w in peaks.number_input if w.label == "Parallel workers").set_value(1)
    next(w for w in peaks.button if w.label == "Compute").click().run()
    assert_clean(peaks)
    preparation = AppTest.from_file(
        str(project / "pages/private_peak_dataset_preparation.py")
    ).run()
    next(w for w in preparation.button if w.label == "Compute").click().run()
    assert_clean(preparation)
    dataset = pl.read_parquet(tmp_path / "output_data/dataset/results.parquet")
    assert sorted(dataset["snapshot_id"].unique()) == [49, 149, 249]
    assert dataset["label"].unique().to_list() == [-1]
    assert dataset["matched_true_delay"].null_count() == dataset.height
    assert "cir_generator.results" not in dataset
