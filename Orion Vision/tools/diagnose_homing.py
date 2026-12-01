"""Read-only 10 Hz PLC homing and actuator-tag logger.

The PLC currently mirrors ctrl.pose.rX/rY into GVL.rActualVx/rActualVy;
those two columns are therefore raw tag values, not verified velocities.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

from asyncua import Client

from Python_OPCUA import NODE_PREFIX, PLC_URL
from core.opcua_worker import (
    HOMING_STEP_NODE,
    PLC_STATE_NODE,
    POSE_X_NODE,
    POSE_Y_NODE,
)

SAMPLE_INTERVAL_S = 0.1


def _diagnostic_nodes(client: Client):
    return (
        ("state", client.get_node(PLC_STATE_NODE)),
        ("homingStep", client.get_node(HOMING_STEP_NODE)),
        ("actPosX_mm", client.get_node(POSE_X_NODE)),
        ("actPosY_mm", client.get_node(POSE_Y_NODE)),
        (
            "actVelX_tag_raw",
            client.get_node(f"ns=4;s={NODE_PREFIX}rActualVx"),
        ),
        (
            "actVelY_tag_raw",
            client.get_node(f"ns=4;s={NODE_PREFIX}rActualVy"),
        ),
    )


async def log_homing(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reported_read_errors: set[str] = set()

    with output_path.open("x", newline="", encoding="utf-8") as logfile:
        writer = csv.writer(logfile)
        async with Client(url=PLC_URL, timeout=1.0) as client:
            nodes = _diagnostic_nodes(client)
            writer.writerow(
                ["timestamp_utc", *(column for column, _node in nodes)]
            )
            logfile.flush()
            logging.info(
                "Connected to PLC; writing read-only samples to %s", output_path
            )
            logging.warning(
                "GVL.rActualVx/rActualVy currently mirror pose.rX/rY; "
                "their raw values must not be interpreted as velocities."
            )

            loop = asyncio.get_running_loop()
            while True:
                cycle_start = loop.time()
                values = await asyncio.gather(
                    *(node.read_value() for _column, node in nodes),
                    return_exceptions=True,
                )
                row: list[object] = [
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                ]
                for (column, _node), value in zip(nodes, values, strict=True):
                    if isinstance(value, Exception):
                        row.append("")
                        if column not in reported_read_errors:
                            logging.error("Cannot read %s: %s", column, value)
                            reported_read_errors.add(column)
                    else:
                        row.append(value)
                writer.writerow(row)
                logfile.flush()

                remaining = SAMPLE_INTERVAL_S - (loop.time() - cycle_start)
                if remaining > 0.0:
                    await asyncio.sleep(remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_name = (
        f"homing_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(default_name),
        help="new CSV path (existing files are not overwritten)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        asyncio.run(log_homing(args.output))
    except KeyboardInterrupt:
        logging.info("Homing diagnosis stopped")


if __name__ == "__main__":
    main()
