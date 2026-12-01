import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from asyncua import ua

from core.opcua_worker import (
    ERROR_NODE,
    HOMED_NODE,
    HOMING_STEP_NODE,
    PLC_STATE_NODE,
    POSE_VALID_NODE,
    POSE_X_NODE,
    POSE_Y_NODE,
    STATE_TEXT_NODE,
    TRACKING_NODE,
    VISION_SEQ_NODE,
    WRITE_INTERVAL_S,
    OpcUaWorker,
    limit_velocity,
)


class _Node:
    def __init__(self, value=None, on_read=None, read_error=None) -> None:
        self.value = value
        self.on_read = on_read
        self.read_error = read_error
        self.writes = []
        self.write_value = AsyncMock(side_effect=self._write)

    async def _write(self, data_value) -> None:
        self.writes.append(data_value)

    async def read_value(self):
        if self.on_read is not None:
            self.on_read()
        if self.read_error is not None:
            raise self.read_error
        return self.value


class _Client:
    def __init__(
        self,
        worker: OpcUaWorker,
        *,
        plc_state: int = 40,
        state_read_error: Exception | None = None,
        homed: bool = True,
        tracking: bool = False,
        has_error: bool = False,
        stop_after_pose_reads: int = 3,
        disable_after_pose_reads: int | None = None,
    ) -> None:
        self.pose_read_count = 0
        self.write_batches = []
        self.read_batches = []

        def stop_after_second_pose_read() -> None:
            self.pose_read_count += 1
            if self.pose_read_count == disable_after_pose_reads:
                worker.set_motion_enabled(False)
            if self.pose_read_count >= stop_after_pose_reads:
                worker.stop()

        self.nodes = {
            worker.pose_x_node_id: _Node(12.5),
            worker.pose_y_node_id: _Node(98.25),
            POSE_VALID_NODE: _Node(True),
            HOMED_NODE: _Node(homed),
            TRACKING_NODE: _Node(tracking),
            ERROR_NODE: _Node(has_error),
            STATE_TEXT_NODE: _Node("Ready"),
            PLC_STATE_NODE: _Node(plc_state, read_error=state_read_error),
            HOMING_STEP_NODE: _Node(0),
        }
        self.nodes["vx"] = _Node()
        self.nodes["vy"] = _Node()
        self.nodes["seq"] = _Node()
        self.nodes[worker.pose_x_node_id].on_read = stop_after_second_pose_read

    def get_node(self, node_id: str) -> _Node:
        if node_id.endswith("rTargetVx"):
            return self.nodes["vx"]
        if node_id.endswith("rTargetVy"):
            return self.nodes["vy"]
        if node_id.endswith("nVisionSeqRx"):
            return self.nodes["seq"]
        return self.nodes[node_id]

    async def write_values(self, nodes, values):
        self.write_batches.append((nodes, values))
        for node, value in zip(nodes, values, strict=True):
            node.writes.append(ua.DataValue(value))

    async def read_values(self, nodes):
        self.read_batches.append(nodes)
        return [await node.read_value() for node in nodes]


def test_gvl_node_ids_match_codesys_structure() -> None:
    assert VISION_SEQ_NODE == (
        "ns=4;s=|var|CODESYS Control for Linux SL.Application.GVL.nVisionSeqRx"
    )
    assert POSE_X_NODE == (
        "ns=4;s=|var|CODESYS Control for Linux SL.Application.GVL_Machine.pose.rX"
    )
    assert POSE_Y_NODE == (
        "ns=4;s=|var|CODESYS Control for Linux SL.Application.GVL_Machine.pose.rY"
    )
    assert POSE_VALID_NODE.endswith("GVL_Machine.pose.bValid")
    assert HOMED_NODE.endswith("GVL_Machine.bHomed")
    assert TRACKING_NODE.endswith("GVL_Machine.bTracking")
    assert ERROR_NODE.endswith("GVL_Machine.bError")
    assert STATE_TEXT_NODE.endswith("GVL_Machine.sStateText")
    assert PLC_STATE_NODE.endswith("GVL_Machine.nState")
    assert HOMING_STEP_NODE.endswith("GVL_Machine.nHomingStep")


def test_limit_velocity_allows_forward_limit() -> None:
    vx, vy = limit_velocity(0.0, 2400.0)

    assert (vx, vy) == pytest.approx((0.0, 1800.0))


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ((2000.0, 0.0), (1500.0, 0.0)),
        ((0.0, -2000.0), (0.0, -1500.0)),
    ],
)
def test_limit_velocity_caps_lateral_and_reverse_axes(requested, expected) -> None:
    assert limit_velocity(*requested) == pytest.approx(expected)


def test_limit_velocity_respects_motor_axis_limit() -> None:
    vx, vy = limit_velocity(1500.0, -1500.0)

    assert max(abs(vx - vy), abs(vx + vy)) == pytest.approx(2400.0)
    assert vx > 0.0
    assert vy < 0.0
    assert (vx, vy) == pytest.approx((1200.0, -1200.0))


def test_opcua_write_interval_is_100_hz() -> None:
    assert WRITE_INTERVAL_S == pytest.approx(1.0 / 100.0)


@pytest.mark.parametrize("plc_state", [30, 40])
def test_opcua_write_loop_writes_float_setpoints_and_sequence(
    plc_state: int,
) -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, -50.0)
    client = _Client(worker, plc_state=plc_state)
    statuses = []
    validities = []
    worker.plc_status_updated.connect(
        lambda homed, tracking, has_error, state_text, numeric_state: statuses.append(
            (homed, tracking, has_error, state_text, numeric_state)
        )
    )
    worker.plc_pose_validity_updated.connect(validities.append)

    asyncio.run(worker._write_loop(client))

    initial_x = client.nodes["vx"].writes[0].Value
    initial_y = client.nodes["vy"].writes[0].Value
    first_x = client.nodes["vx"].writes[1].Value
    first_y = client.nodes["vy"].writes[1].Value
    assert initial_x.Value == 0.0
    assert initial_y.Value == 0.0
    assert first_x.VariantType == ua.VariantType.Float
    assert first_y.VariantType == ua.VariantType.Float
    assert first_x.Value == 150.0
    assert first_y.Value == -50.0
    assert client.nodes["vx"].writes[-1].Value.Value == 0.0
    assert client.nodes["vy"].writes[-1].Value.Value == 0.0
    assert [item.Value.Value for item in client.nodes["seq"].writes] == [1, 2, 3]
    assert all(
        item.Value.VariantType == ua.VariantType.UInt32
        for item in client.nodes["seq"].writes
    )
    assert statuses == [(True, False, False, "Ready", plc_state)] * 3
    assert validities == [True, True, True]
    assert len(client.write_batches) == 3
    assert len(client.read_batches) == 4
    assert worker.roundtrip_ms_avg >= 0.0
    assert worker.loop_hz > 0.0


@pytest.mark.parametrize("plc_state", [0, 10, 20, 25, 50, 60, 90])
def test_write_loop_blocks_all_target_and_sequence_writes_in_unsafe_states(
    plc_state: int,
) -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, 200.0)
    client = _Client(worker, plc_state=plc_state, stop_after_pose_reads=2)

    asyncio.run(worker._write_loop(client))

    assert client.write_batches == []
    assert client.nodes["vx"].writes == []
    assert client.nodes["vy"].writes == []
    assert client.nodes["seq"].writes == []
    assert worker._seq == 0


def test_motion_writes_are_disabled_until_explicitly_enabled() -> None:
    worker = OpcUaWorker()
    worker.set_target_velocity(150.0, 200.0)
    client = _Client(worker, stop_after_pose_reads=2)

    asyncio.run(worker._write_loop(client))

    assert client.write_batches == []
    assert worker._seq == 0


def test_enabled_motion_keeps_sequence_advancing_with_zero_target() -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    client = _Client(worker, stop_after_pose_reads=3)

    asyncio.run(worker._write_loop(client))

    assert [item.Value.Value for item in client.nodes["seq"].writes] == [1, 2, 3]
    assert all(item.Value.Value == 0.0 for item in client.nodes["vx"].writes)
    assert all(item.Value.Value == 0.0 for item in client.nodes["vy"].writes)


def test_disabling_motion_sends_one_zero_and_stops_sequence_increments() -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, 200.0)
    client = _Client(
        worker,
        stop_after_pose_reads=5,
        disable_after_pose_reads=3,
    )

    asyncio.run(worker._write_loop(client))

    assert len(client.write_batches) == 3
    assert [item.Value.Value for item in client.nodes["seq"].writes] == [1, 2, 3]
    assert client.nodes["vx"].writes[1].Value.Value == 150.0
    assert client.nodes["vy"].writes[1].Value.Value == 200.0
    assert client.nodes["vx"].writes[-1].Value.Value == 0.0
    assert client.nodes["vy"].writes[-1].Value.Value == 0.0


def test_worker_stop_preserves_pending_disable_zero() -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, 200.0)
    client = _Client(
        worker,
        stop_after_pose_reads=3,
        disable_after_pose_reads=3,
    )

    asyncio.run(worker._write_loop(client))

    assert len(client.write_batches) == 3
    assert [item.Value.Value for item in client.nodes["seq"].writes] == [1, 2, 3]
    assert client.nodes["vx"].writes[-1].Value.Value == 0.0
    assert client.nodes["vy"].writes[-1].Value.Value == 0.0


def test_missing_numeric_state_allows_homed_fault_free_write_without_tracking() -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, 200.0)
    errors = []
    worker.error_occurred.connect(errors.append)
    client = _Client(
        worker,
        state_read_error=RuntimeError("nState is not published"),
        homed=True,
        tracking=False,
        stop_after_pose_reads=3,
    )

    asyncio.run(worker._write_loop(client))

    assert len(client.write_batches) == 3
    assert client.nodes["vx"].writes[1].Value.Value == 150.0
    assert client.nodes["vy"].writes[1].Value.Value == 200.0
    assert any("bHomed/bError gate" in message for message in errors)


@pytest.mark.parametrize(("homed", "has_error"), [(False, False), (True, True)])
def test_missing_numeric_state_blocks_unhomed_or_faulted_plc(
    homed: bool, has_error: bool
) -> None:
    worker = OpcUaWorker()
    worker.set_motion_enabled(True)
    worker.set_target_velocity(150.0, 200.0)
    client = _Client(
        worker,
        state_read_error=RuntimeError("nState is not published"),
        homed=homed,
        tracking=True,
        has_error=has_error,
        stop_after_pose_reads=2,
    )

    asyncio.run(worker._write_loop(client))

    assert client.write_batches == []
    assert worker._seq == 0
