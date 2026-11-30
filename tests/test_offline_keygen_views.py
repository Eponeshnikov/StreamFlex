"""The result views' data: bit-level LDPC, frame contents, the yield audit.

These pin what the offline key generator's page *explains*, not how it
looks: that every diagram's text fits its boxes, that a block's stored
helper and codeword reproduce Bob's correction bit for bit, that a frame's
content is read back from the bytes actually sent, and that the simulator
audit splits the detection ceiling the way the labels say.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Sized
from typing import cast
from xml.etree import ElementTree

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from plotly.basedatatypes import BaseTraceType

from pages.offline_keygen import diagrams
from pages.offline_keygen.config import GeneratorConfig
from pages.offline_keygen.domain import (
    BoolArray,
    ErasureMaskEvent,
    PeakCandidate,
    PublishedCandidate,
    SessionInput,
    SessionResult,
    Snapshot,
    TransmissionResult,
)
from pages.offline_keygen.explain import (
    describe_payload,
    erasure_mask_frames,
    frame_attempts_figure,
    frame_group_label,
    frame_groups,
    ldpc_block_figure,
    ldpc_block_rows,
    ldpc_block_summary,
    yield_funnel_figure,
    yield_funnel_rows,
)
from pages.offline_keygen.ingest import (
    _missed_components,
    _visible_components,
    component_margin_cut,
)
from pages.offline_keygen.pipeline import run_experiment
from pages.offline_keygen.reconciliation import encode_publication


def _labelled(delays, indices, labels, confidence=0.97):
    return [
        PeakCandidate(
            original_index=position,
            delay_s=float(delay),
            amplitude=1.0,
            confidence=confidence,
            oracle_label=label,
            oracle_index=index,
        )
        for position, (delay, index, label) in enumerate(
            zip(delays, indices, labels, strict=True)
        )
    ]


def _labelled_session(length: int = 40, *, components: bool) -> SessionInput:
    """Four true components on both sides, plus one false alarm on Alice's.

    Component 30 is visible to both receivers but only Bob detects it, so
    the resolvable ceiling exceeds what both detected by one interval.
    """
    rng = np.random.default_rng(7)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray(
                [0.0, 3.0 + 0.4 * np.sin(time_idx / 5), 8.0, 15.0, 21.0]
            )
            * 1e-9
        )
        jitter = rng.normal(0, 0.01e-9, base.size)
        alice = _labelled(
            [*(base[:4] + jitter[:4]), 11.5e-9],
            [10, 11, 12, 13, None],
            [1, 1, 1, 1, 0],
        )
        alice.sort(key=lambda peak: peak.delay_s)
        for position, peak in enumerate(alice):
            peak.original_index = position
        bob = _labelled(base + jitter, [10, 11, 12, 13, 30], [1, 1, 1, 1, 1])
        snapshots.append(
            Snapshot(
                "labelled",
                time_idx,
                float(time_idx),
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                alice,
                bob,
                alice_visible_components=(
                    (10, 11, 12, 13, 30) if components else None
                ),
                bob_visible_components=(
                    (10, 11, 12, 13, 30) if components else None
                ),
            )
        )
    return SessionInput("labelled", "trajectory-0", "base-0", snapshots)


def _ideal_config() -> GeneratorConfig:
    config = GeneratorConfig(seed=11)
    config.public_channel.mode = "ideal"
    config.security.run_nist = False
    return config


@pytest.fixture(scope="module")
def labelled_result():
    return run_experiment(
        [_labelled_session(components=True)], _ideal_config()
    )


def test_every_diagram_keeps_its_text_inside_its_boxes(labelled_result):
    session = labelled_result.sessions[0]
    rendered = labelled_result.config
    realistic = GeneratorConfig().as_dict()
    svgs: dict[str, str] = {}
    for name in (
        "cir_pipeline_diagram",
        "mpc_publication_diagram",
        "public_phy_diagram",
        "profile_quantization_diagram",
        "adaptive_shape_diagram",
        "adaptive_bits_diagram",
        "ldpc_reconciliation_diagram",
        "adaptive_code_rate_diagram",
    ):
        function = getattr(diagrams, name)
        takes_session = "session" in inspect.signature(function).parameters
        for label, config in (("run", rendered), ("realistic", realistic)):
            svgs[f"{name}/{label}"] = (
                function(config, session) if takes_session else function(config)
            )
    for name in ("bit_streams_diagram", "bit_budget_diagram", "eve_security_diagram"):
        svgs[name] = getattr(diagrams, name)(session, rendered)
    svgs["key_rate_diagram"] = diagrams.key_rate_diagram(session)
    for svg in svgs.values():
        assert ElementTree.fromstring(svg).tag.endswith("svg")
    problems = {
        name: found
        for name, svg in svgs.items()
        if (found := diagrams.layout_problems(svg))
    }
    assert not problems, problems


def test_the_layout_audit_catches_an_overflowing_label():
    tight = diagrams._svg(
        300,
        100,
        [
            '<rect x="10" y="10" width="60" height="40"/>',
            (
                '<text x="40" y="34" text-anchor="middle" font-size="14" '
                'font-weight="700">A label far wider than its box</text>'
            ),
        ],
        "t",
    )
    assert any("crosses a border" in p for p in diagrams.layout_problems(tight))
    fitted = diagrams._svg(
        300,
        100,
        [diagrams._box((10, 10, 90, 44), ("A label far wider than its box",))],
        "t",
    )
    assert diagrams.layout_problems(fitted) == []


def test_diagrams_print_the_runtime_values_not_the_defaults(labelled_result):
    session = labelled_result.sessions[0]
    facts = diagrams.run_facts(session, labelled_result.config)
    assert facts["source"] == "this run"
    keep = {round(event.final_keep_threshold, 2) for event in session.mpc_events}
    assert facts["common_keep"] in {
        f"{min(keep):.2f}",
        f"{min(keep):.2f}–{max(keep):.2f}",
    }
    assert "values from this run" in diagrams.cir_pipeline_diagram(
        labelled_result.config, session
    )


def test_the_rate_diagram_follows_the_adaptation_mode():
    config = GeneratorConfig()
    assert "select_code_rate" in diagrams.adaptive_code_rate_diagram(
        config.as_dict()
    )
    config.adaptation.mode = "manual"
    assert "choose_code_rate" in diagrams.adaptive_code_rate_diagram(
        config.as_dict()
    )


def test_a_block_stores_the_exchange_that_reconciled_it(labelled_result):
    blocks = labelled_result.sessions[0].ldpc_blocks
    assert blocks
    for block in blocks:
        rows = ldpc_block_rows(block)
        if not np.asarray(block.helper_bits).size:
            continue
        # x̂_B = w ⊕ ĉ, and y = w ⊕ x_B is Bob's noisy view of Alice's c.
        assert np.array_equal(
            rows["x̂_B"], np.bitwise_xor(rows["w (public)"], rows["ĉ (decoded)"])
        )
        codeword = np.bitwise_xor(rows["w (public)"], rows["x_A"])
        assert np.array_equal(
            rows["y = w ⊕ x_B"] != codeword, rows["x_A"] != rows["x_B"]
        )
        summary = ldpc_block_summary(block)
        assert summary["fixed"] - summary["broken"] == (
            summary["raw_errors"] - summary["residual"]
        )
        assert summary["confirmed"] == (
            summary["alice_tag"] == summary["bob_tag"] and summary["residual"] == 0
        )
        figure = ldpc_block_figure(block, 0, 64, include_eve=True)
        labels = cast(Iterable[str], cast(tuple[go.Heatmap, ...], figure.data)[0].y)
        assert list(labels)[:2] == ["x_A", "x_B"]


def test_frame_content_is_read_back_from_the_bytes_sent():
    published = [
        PublishedCandidate(3, 0, 0.9, 3685, True),
        PublishedCandidate(7, 1, 0.5, 2048, True),
    ]
    payload = encode_publication(published, 12, rss_dbm=-71.0)
    text = describe_payload("MPC candidate publication", payload)
    assert "RSS -71 dBm" in text and "#3 q=0.90" in text and "#7 q=0.50" in text
    mask = b"EM1" + (5).to_bytes(4, "big") + (3).to_bytes(2, "big") + bytes(
        [0b01000000]
    )
    assert "010" in describe_payload("guard-band erasure mask", mask)
    helper = b"LD1" + (16).to_bytes(2, "big") + bytes([0xF0, 0x0F])
    assert "1111000000001111" in describe_payload("LDPC helper 4", helper)
    assert describe_payload("LDPC block confirmation 4", b"\x54") == (
        "8-bit hash: 54"
    )


def test_mask_frames_line_up_by_profile():
    event = ErasureMaskEvent(
        session_id="s",
        time_idx=9,
        profile_indices=(0, 2),
        alice_flags=(True, False),
        bob_flags=(False, False),
        payload_bytes=10,
        delivered=True,
        leakage_bits=0,
    )
    rows = erasure_mask_frames(event)
    assert rows[0]["Δτ1"] == 1 and rows[1]["Δτ1"] == 0
    assert rows[2] == {"Flags": "Union — both drop", "Δτ1": 1, "Δτ3": 0}


def test_the_audit_splits_the_ceiling_by_the_labels(labelled_result):
    bit_yield = labelled_result.aggregate["bit_yield"]
    assert bit_yield["oracle_component_sessions"] == 1
    # Five visible components, all common: four intervals per step. Only
    # four were detected at both ends: three intervals.
    width = bit_yield["mean_potential_symbol_bits"]
    snapshots = len(labelled_result.sessions[0].session.snapshots)
    assert bit_yield["oracle_resolvable_bits"] == round(4 * snapshots * width)
    assert bit_yield["oracle_detected_both_bits"] == round(3 * snapshots * width)
    # One false alarm per step on Alice's side, one component only Bob has.
    assert bit_yield["oracle_false_alarm_candidates"] == snapshots
    assert bit_yield["oracle_one_sided_components"] == snapshots
    assert (
        bit_yield["oracle_agreed_true_pairs"] <= bit_yield["oracle_agreed_pairs"]
    )
    stages = [row["Stage"] for row in yield_funnel_rows(bit_yield)]
    assert stages[:3] == [
        "Detection ceiling",
        "Resolvable at both ends",
        "Detected at both ends",
    ]
    assert yield_funnel_figure(bit_yield).data


def test_without_component_truth_the_resolvable_stage_is_absent():
    result = run_experiment(
        [_labelled_session(length=24, components=False)], _ideal_config()
    )
    bit_yield = result.aggregate["bit_yield"]
    assert bit_yield["oracle_component_sessions"] == 0
    stages = [row["Stage"] for row in yield_funnel_rows(bit_yield)]
    assert "Resolvable at both ends" not in stages
    assert "Detected at both ends" in stages


def test_visible_components_come_from_detections_and_misses_above_the_cut():
    frame = pl.LazyFrame(
        {
            "row_idx": [0] * 5,
            "time_idx": [4] * 5,
            "side_idx": [0, 0, 0, 1, 1],
            "label": [2, 2, 1, 2, 0],
            "matched_true_index": [5, 6, 7, 5, None],
            "component_margin_db": [3.0, -2.0, 9.0, 1.0, None],
        }
    )
    missed = _missed_components(frame, pl.lit(True), margin_cut=0.0)
    assert missed == {(0, 4, 0): (5,), (0, 4, 1): (5,)}
    detected = [
        PeakCandidate(0, 1e-9, 1.0, 0.9, oracle_label=1, oracle_index=7,
                      oracle_margin_db=9.0),
        PeakCandidate(1, 2e-9, 1.0, 0.9, oracle_label=1, oracle_index=8,
                      oracle_margin_db=-1.0),
        PeakCandidate(2, 3e-9, 1.0, 0.9, oracle_label=0),
    ]
    assert _visible_components(detected, missed[(0, 4, 0)], 0.0) == (5, 7)


def test_the_margin_cut_follows_the_sidebar_truth_cut():
    from pages.filter_specs import TruthCut

    assert component_margin_cut(None) == 0.0
    cut = TruthCut(column="component_margin_db", threshold=6.0)
    assert component_margin_cut({"recognisability": cut}) == 6.0
    rays = TruthCut(column="recognisability", threshold=0.5)
    assert component_margin_cut({"recognisability": rays}) == 0.0


def _frame(time_idx, purpose, direction, retries, crc_ok, mcs="BPSK 1/2"):
    from pages.offline_keygen.domain import TransmissionResult

    symbols = np.asarray([1, -1, 1, -1], dtype=np.complex64)
    return TransmissionResult(
        direction=direction,
        time_idx=time_idx,
        purpose=purpose,
        modulation="BPSK",
        channel_mode="realistic",
        snr_db=3.0,
        payload_bits=80,
        frame_bits=400,
        decoded_payload=None,
        crc_ok=crc_ok,
        ber=0.1,
        bler=0.0 if crc_ok else 1.0,
        tx_symbols=symbols,
        rx_symbols=symbols * 0.6,
        equalized_symbols=symbols * 1.1,
        erroneous_symbol_mask=cast(BoolArray, np.asarray([False, True, False, False])),
        retries=retries,
        mcs=mcs,
    )


def test_retries_are_one_message_and_each_attempt_gets_a_constellation():
    frames = [
        _frame(4, "MPC candidate publication", "Alice → Bob", 0, False),
        _frame(4, "MPC candidate publication", "Alice → Bob", 1, True, "DSSS x4"),
        _frame(4, "MPC candidate publication", "Bob → Alice", 0, True),
        _frame(4, "guard-band erasure mask", "Alice → Bob", 0, True),
    ]
    groups = frame_groups(frames)
    assert [len(group) for group in groups] == [2, 1, 1]
    label = frame_group_label(groups[0])
    assert label.startswith("✓") and "BPSK 1/2 → DSSS x4" in label
    assert "2 attempts" in label
    figure = frame_attempts_figure(groups[0])
    titles = [item.text for item in figure.layout.annotations]
    assert "attempt 1" in titles[0] and "FAIL" in titles[0]
    assert "attempt 2" in titles[1] and "DSSS x4" in titles[1]
    # One error point in each attempt, drawn in its own trace.
    errors = [
        t for t in cast(tuple[go.Scattergl, ...], figure.data)
        if t.name == "Equalized, bit error"
    ]
    assert [len(cast(Sized, t.x)) for t in errors] == [1, 1]


def test_a_mask_frame_names_the_profile_of_every_flag():
    event = ErasureMaskEvent(
        session_id="s",
        time_idx=5,
        profile_indices=(0, 1, 3),
        alice_flags=(False, True, False),
        bob_flags=(False, False, False),
        payload_bytes=10,
        delivered=True,
        leakage_bits=0,
        guard_fractions=(0.06, 0.04, 0.02),
    )
    payload = b"EM1" + (5).to_bytes(4, "big") + (3).to_bytes(2, "big") + bytes(
        [0b01000000]
    )
    text = describe_payload("guard-band erasure mask", payload, event)
    assert "Δτ1=0 (g 0.06)" in text and "Δτ2=1 (g 0.04)" in text
    assert "Δτ4=0" in text


def test_the_symbol_animation_keeps_one_trace_layout_for_every_frame(
    labelled_result,
):
    from pages.offline_keygen import viz

    session = labelled_result.sessions[0]
    figure = viz.party_symbol_animation(session, 0.06, include_eve=True)
    assert figure.frames
    assert {len(frame.data) for frame in figure.frames} == {
        len(cast(tuple[BaseTraceType, ...], figure.data))
    }


def test_a_step_is_split_into_one_event_per_attempt():
    from types import SimpleNamespace

    from pages.offline_keygen.explain import phy_events

    frames = [
        _frame(4, "MPC candidate publication", "Alice → Bob", 0, False),
        _frame(4, "MPC candidate publication", "Alice → Bob", 1, True),
        _frame(4, "MPC candidate publication", "Bob → Alice", 0, True),
        _frame(4, "guard-band erasure mask", "Alice → Bob", 0, True),
        _frame(5, "MPC candidate publication", "Alice → Bob", 0, True, "DSSS x4"),
        _frame(5, "MPC candidate publication", "Bob → Alice", 0, True),
    ]
    events = phy_events(cast(SessionResult, SimpleNamespace(transmissions=frames)))
    assert [event["frame"] for event in events] == frames
    first = [event for event in events if event["step"] == 4]
    xs = [event["x"] for event in first]
    # Air order inside the step, and the step keeps its own unit of axis.
    assert xs == sorted(xs) and 3.5 < xs[0] and xs[-1] < 4.5
    assert [event["group"] for event in first] == [0, 0, 1, 2]
    assert [event["attempt"] for event in first] == [1, 2, 1, 1]
    assert [event["final"] for event in first] == [False, True, True, True]
    assert first[0]["attempts"] == 2
    # A rung change is recorded against the previous message of the same
    # direction, not against whatever was on the air just before.
    switch = next(
        event
        for event in events
        if event["step"] == 5 and event["frame"].direction == "Alice → Bob"
    )
    assert switch["rung_before"] == "BPSK 1/2"
    assert all(
        event["rung_before"] is None
        for event in events
        if event["frame"].direction == "Bob → Alice"
    )


def test_the_timeline_draws_every_attempt_or_only_each_final_one(labelled_result):
    from pages.offline_keygen.explain import KIND_ORDER, phy_timeline_figure

    session = labelled_result.sessions[0]
    frames = session.transmissions
    assert frames
    steps = sorted({frame.time_idx for frame in frames})
    messages = sum(
        len(frame_groups([f for f in frames if f.time_idx == step]))
        for step in steps
    )

    def kind_points(figure):
        traces = [t for t in figure.data if t.name in KIND_ORDER]
        return [point for trace in traces for point in trace.customdata]

    events = phy_timeline_figure(session, axis="events", focus_step=steps[len(steps) // 2])
    assert len(kind_points(events)) == len(frames)
    # It opens on a window around the step being inspected.
    low, high = events.layout.xaxis.range
    assert high - low <= 13
    finals = phy_timeline_figure(session, axis="steps")
    assert len(kind_points(finals)) == messages
    # What a click selects: the step and the message index of the picker.
    for step, group, _ in kind_points(finals):
        assert step in steps
        assert 0 <= group < len(frame_groups([f for f in frames if f.time_idx == step]))


def test_the_bit_flow_conserves_bits_at_every_stage(labelled_result):
    from collections import defaultdict

    from pages.offline_keygen.explain import (
        bit_flow_sankey,
        offered_symbol_bits,
    )

    bit_yield = labelled_result.aggregate["bit_yield"]
    spec = bit_flow_sankey(bit_yield)
    assert spec is not None
    links = spec["series"][0]["links"]
    out: dict[str, int] = defaultdict(int)
    into: dict[str, int] = defaultdict(int)
    for link in links:
        assert link["value"] > 0
        out[link["source"]] += link["value"]
        into[link["target"]] += link["value"]
    assert out["Symbol bits offered"] == offered_symbol_bits(bit_yield)
    # Every intermediate stage passes on exactly what it received.
    for stage in ("Raw bits", "Reconciled"):
        assert into[stage] == out[stage], stage
    assert into["Secret key"] == int(bit_yield["final_bits"])
    assert bit_flow_sankey({"raw_bits": 0}) is None


def test_the_protocol_map_is_one_connected_canvas(labelled_result):
    import re

    from pages.offline_keygen.process_atlas import (
        _links,
        _map_facts,
        _math,
        protocol_map,
        standalone,
    )

    session = labelled_result.sessions[0]
    no_eve = GeneratorConfig().as_dict()
    no_eve["eve"]["enabled"] = False
    maps = {
        "run": protocol_map(labelled_result.config, session),
        "configured": protocol_map(GeneratorConfig().as_dict()),
        "no eve": protocol_map(no_eve),
    }
    for name, svg in maps.items():
        assert ElementTree.fromstring(svg).tag.endswith("svg"), name
        assert not diagrams.layout_problems(svg), (name, diagrams.layout_problems(svg))
    svg = maps["run"]
    labels = re.findall(
        r'font-size="1[23]\.0" font-weight="700">([CE]?\d+)</text>', svg
    )
    main = [int(label) for label in labels if label.isdigit()]
    assert main == list(range(1, len(main) + 1)) and len(main) == 24
    assert sorted(label for label in labels if label[0] == "C") == [f"C{i}" for i in range(1, 8)]
    assert sorted(label for label in labels if label[0] == "E") == [f"E{i}" for i in range(1, 6)]
    # Every arrow the map declares is drawn, each with its tooltip.
    links = _links(_map_facts(labelled_result.config, session))
    assert svg.count('<path d="M') >= len(links)
    for link in links:
        assert _math(link.label, 10.5) in svg, link.label
    # Indices are set as indices, not typed out.
    assert "m_R" not in re.sub(r"<title>.*?</title>", "", svg)
    # Arrows of one family are told apart by shade and dash.
    purple = [link for link in links if link.style == "param"]
    shades = set(re.findall(r'stroke="(#[0-9a-f]{6})" stroke-width="1.6" stroke-linejoin', svg))
    assert len(shades) >= min(len(purple), 6)
    # What the old overview printed is still on the map.
    for text in (
        f"{sum(e.delivered for e in session.mpc_events)}/{len(session.mpc_events)} steps",
        "agreed capacity",
        "blocks confirmed",
        "key bits from",
        "next step t+1",
        "ACK: ok + correction rate",
        "this Δτ joins its CDF",
    ):
        assert text in svg, text
    assert "Eve is disabled" in maps["no eve"] and "Eve is disabled" not in svg
    assert "background:#fff" in standalone(svg)


def test_the_frame_layout_rebuilds_the_coded_length_the_transmitter_stored(
    labelled_result,
):
    from pages.offline_keygen.explain import frame_layout, payload_fields

    phy = labelled_result.config["public_channel"]
    frames = labelled_result.sessions[0].transmissions
    assert frames
    for frame in frames:
        layout = frame_layout(frame, phy)
        assert layout["consistent"], frame.purpose
        assert (layout["coded"] + layout["mod_pad"]) == layout["data"] * layout["bps"]
        if layout["blocks"]:
            assert layout["info"] + layout["fill"] == layout["blocks"] * layout["k"]
        rows = payload_fields(frame.purpose, frame.sent_payload)
        assert rows
        assert not any("unparsed" in row["Field"] for row in rows), frame.purpose


def test_every_payload_field_is_read_off_its_own_bytes():
    from pages.offline_keygen.explain import payload_fields

    published = [
        PublishedCandidate(3, 0, 0.5, 7, True),
        PublishedCandidate(200, 1, 0.9, 15, True),
    ]
    rows = payload_fields(
        "MPC candidate publication", encode_publication(published, 4, -71.0)
    )
    by_field = {row["Field"]: row for row in rows}
    assert by_field["candidate count"]["Value"] == "2"
    assert by_field["sender RSS"]["Value"] == "-71 dBm"
    # 3 is one LEB128 byte, the delta 196 is two.
    assert by_field["peak indices i"]["Bytes"] == "5–7"
    assert by_field["peak indices i"]["Value"] == "3, 200"
    ack = b"AF1" + (5).to_bytes(4, "big") + b"\x01" + b"\x2a"
    fields = {row["Field"]: row["Value"] for row in payload_fields("causal adaptation ACK 5", ack)}
    assert fields["block id"] == "5"
    assert fields["correction-rate code"] == "42"


def test_the_timeline_can_show_the_whole_run_and_real_time(labelled_result):
    import copy

    from pages.offline_keygen.explain import phy_timeline_figure, step_clock

    session = copy.deepcopy(labelled_result.sessions[0])
    steps = sorted({frame.time_idx for frame in session.transmissions})
    focus = steps[len(steps) // 2]
    whole = phy_timeline_figure(session, axis="events", focus_step=focus, window=None)
    assert whole.layout.xaxis.range is None
    # An uneven clock: every step twice as long as the one before it.
    for snapshot in session.session.snapshots:
        snapshot.elapsed_s = float(2 ** snapshot.time_idx - 1) * 1e-3
    clock = step_clock(session)
    assert clock is not None
    seconds = phy_timeline_figure(
        session, axis="events", focus_step=focus, time_axis="seconds"
    )
    low, high = seconds.layout.xaxis.range
    assert low == pytest.approx(float(clock(max(steps[0] - 0.5, focus - 6.5))))
    assert high == pytest.approx(float(clock(min(steps[-1] + 0.5, focus + 6.5))))
    focus_band = seconds.layout.shapes[-1]
    assert focus_band.x0 == pytest.approx(float(clock(focus - 0.5)))
    # A run whose clock does not advance stays on steps.
    for snapshot in session.session.snapshots:
        snapshot.elapsed_s = 0.0
    assert step_clock(session) is None
    flat = phy_timeline_figure(session, axis="events", focus_step=focus, time_axis="seconds")
    assert flat.layout.xaxis3.title.text.startswith("Time step")


def test_the_record_table_spells_out_what_each_payload_item_is():
    from types import SimpleNamespace

    from pages.offline_keygen.explain import (
        frame_build_figure,
        frame_layout,
        payload_fields,
        payload_records,
    )

    published = [
        PublishedCandidate(3, 0, 0.5, 7, True),
        PublishedCandidate(200, 1, 0.9, 15, True),
    ]
    payload = encode_publication(published, 4, -71.0)
    records = payload_records("MPC candidate publication", payload)
    assert [row["Peak i"] for row in records] == [3, 200]
    # The first index goes as is, the next as the gap minus one: 196 needs
    # two LEB128 bytes.
    assert [row["Skipped before it"] for row in records] == [3, 196]
    assert records[1]["Sent as (hex)"] == "c4 01"
    assert records[1]["Confidence code"] == "1111"

    mask = ErasureMaskEvent(
        session_id="s",
        time_idx=7,
        profile_indices=(2, 0),
        alice_flags=(True, False),
        bob_flags=(False, False),
        payload_bytes=10,
        delivered=True,
        leakage_bits=2,
        guard_fractions=(0.1, 0.2),
    )
    em1 = b"EM1" + (7).to_bytes(4, "big") + (2).to_bytes(2, "big") + bytes([0b10000000])
    rows = payload_records("guard-band erasure mask", em1, mask)
    assert [(row["Symbol"], row["Flag"]) for row in rows] == [("Δτ3", 1), ("Δτ1", 0)]

    # The diagram's payload level is cut at the byte ranges of the fields.
    fields = payload_fields("MPC candidate publication", payload)
    frame = SimpleNamespace(
        payload_bits=8 * len(payload),
        modulation="BPSK",
        channel_source="realistic",
        code_rate=0.5,
        frame_bits=512,
        mcs="DSSS x4",
        purpose="MPC candidate publication",
    )
    phy = GeneratorConfig().as_dict()["public_channel"]
    layout = frame_layout(cast(TransmissionResult, frame), phy)
    assert layout["spreading"] == 4
    assert layout["chips"] == 4 * layout["symbols"]
    assert layout["pilots"] > 0
    frame_build_figure(layout, fields)


def test_the_spreading_view_multiplies_each_symbol_by_the_rung_code():
    from types import SimpleNamespace

    from pages.offline_keygen.explain import spreading_code, spreading_figure

    frame = SimpleNamespace(tx_symbols=np.array([1, -1, -1, 1], dtype=complex))
    code = np.asarray(spreading_code(4))
    assert code.size == 4 and set(np.abs(code)) == {1.0}
    figure = spreading_figure(cast(TransmissionResult, frame), 4)
    held, codes, chips = (
        np.asarray(trace.y)[:-1] for trace in cast(tuple[go.Scatter, ...], figure.data)
    )
    assert held.size == 16
    assert np.array_equal(codes, np.tile(code, 4))
    assert np.array_equal(chips, held * codes)
    # A plain BPSK rung: the chips are the symbols.
    plain = spreading_figure(cast(TransmissionResult, frame), 1)
    held, codes, chips = (
        np.asarray(trace.y)[:-1] for trace in cast(tuple[go.Scatter, ...], plain.data)
    )
    assert np.array_equal(chips, held) and np.all(codes == 1)


def _variant_configs() -> dict[str, dict]:
    """The config branches the schemes print differently."""
    base = GeneratorConfig().as_dict()
    manual = GeneratorConfig()
    manual.adaptation.mode = "manual"
    hard = GeneratorConfig()
    hard.ldpc.soft_decoding = False
    rss = GeneratorConfig()
    rss.public_channel.link_policy = "rss"
    sparse = GeneratorConfig()
    sparse.adaptation.profile_pooling = "pooled"
    no_eve = GeneratorConfig().as_dict()
    no_eve["eve"]["enabled"] = False
    return {
        "default": base,
        "manual": manual.as_dict(),
        "hard decoding": hard.as_dict(),
        "rss": rss.as_dict(),
        "pooled cdf": sparse.as_dict(),
        "no eve": no_eve,
    }


def test_every_tab_scheme_keeps_its_text_inside_its_boxes(labelled_result):
    from pages.offline_keygen import tab_schemes
    from pages.offline_keygen.process_atlas import protocol_map

    session = labelled_result.sessions[0]
    schemes = (
        tab_schemes.bit_making_scheme,
        tab_schemes.public_channel_scheme,
        tab_schemes.ldpc_scheme,
        tab_schemes.eve_attack_scheme,
        tab_schemes.adaptation_scheme,
        tab_schemes.key_budget_scheme,
    )
    problems = {}
    for label, config in {"run": labelled_result.config, **_variant_configs()}.items():
        for scheme in schemes:
            for with_session in (True, False):
                svg = scheme(config, session if with_session else None)
                assert ElementTree.fromstring(svg).tag.endswith("svg")
                found = diagrams.layout_problems(svg)
                if found:
                    problems[(scheme.__name__, label, with_session)] = found[:3]
        found = diagrams.layout_problems(protocol_map(config))
        if found:
            problems[("protocol_map", label, False)] = found[:3]
    assert not problems, problems


def test_the_schemes_describe_the_algorithm_that_ran(labelled_result):
    """Soft decoding, the shared CDF and ARQ are what the text now says."""
    from pages.offline_keygen import tab_schemes
    from pages.offline_keygen.process_atlas import protocol_map

    session = labelled_result.sessions[0]
    config = GeneratorConfig().as_dict()
    bits = tab_schemes.bit_making_scheme(config, session)
    assert "i-gap" in bits and "q-code" in bits
    assert "soft decoding replaced the guard band" in bits
    assert "one CDF per party per Δτ" in bits
    phy = tab_schemes.public_channel_scheme(config, session)
    assert "CRC24A" in phy and "Still BPSK" in phy and "ARQ" in phy
    ldpc = tab_schemes.ldpc_scheme(config, session)
    assert "BLAKE2s" in ldpc and "helper frame" in ldpc and "ACK / NACK" in ldpc
    eve = tab_schemes.eve_attack_scheme(config, session)
    assert "Lowest Gray-bit error per chunk" in eve and "Own consistency" in eve
    atlas = protocol_map(config)
    assert "per profile (sorted insert)" not in atlas
    assert "Exchange the guard masks" not in atlas and "novelty flag" in atlas
    assert "PHY link margin" not in atlas and "first-try" in atlas
    rss = GeneratorConfig()
    rss.public_channel.link_policy = "rss"
    assert "PHY link margin" in protocol_map(rss.as_dict())
