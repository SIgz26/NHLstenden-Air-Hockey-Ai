import asyncio
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

import tools.diagnose_homing as diagnostic


class _StopAfterSample(Exception):
    pass


class _ReadOnlyNode:
    def __init__(self, value):
        self.value = value
        self.read_count = 0

    async def read_value(self):
        self.read_count += 1
        return self.value


class _ReadOnlyClient:
    def __init__(self, *, url: str, timeout: float):
        assert url == diagnostic.PLC_URL
        assert timeout == 1.0
        self.nodes = {
            diagnostic.PLC_STATE_NODE: _ReadOnlyNode(20),
            diagnostic.HOMING_STEP_NODE: _ReadOnlyNode(4),
            diagnostic.POSE_X_NODE: _ReadOnlyNode(12.5),
            diagnostic.POSE_Y_NODE: _ReadOnlyNode(-20.0),
            f"ns=4;s={diagnostic.NODE_PREFIX}rActualVx": _ReadOnlyNode(-20.0),
            f"ns=4;s={diagnostic.NODE_PREFIX}rActualVy": _ReadOnlyNode(12.5),
        }

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return None

    def get_node(self, node_id: str) -> _ReadOnlyNode:
        return self.nodes[node_id]


def test_homing_logger_writes_read_only_sample_with_explicit_raw_velocity_tags(
    tmp_path: Path, monkeypatch
) -> None:
    output_path = tmp_path / "homing.csv"
    client = _ReadOnlyClient(url=diagnostic.PLC_URL, timeout=1.0)
    monkeypatch.setattr(diagnostic, "Client", lambda **kwargs: client)

    async def stop_after_sample(_delay: float) -> None:
        raise _StopAfterSample

    monkeypatch.setattr(diagnostic.asyncio, "sleep", stop_after_sample)

    with pytest.raises(_StopAfterSample):
        asyncio.run(diagnostic.log_homing(output_path))

    with output_path.open(newline="", encoding="utf-8") as logfile:
        header, row = list(csv.reader(logfile))

    assert header == [
        "timestamp_utc",
        "state",
        "homingStep",
        "actPosX_mm",
        "actPosY_mm",
        "actVelX_tag_raw",
        "actVelY_tag_raw",
    ]
    assert row[1:] == ["20", "4", "12.5", "-20.0", "-20.0", "12.5"]
    assert all(node.read_count == 1 for node in client.nodes.values())
