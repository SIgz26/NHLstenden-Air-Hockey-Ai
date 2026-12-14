"""Start the air-hockey field viewer without loading the full Orion app."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QApplication

from ui.widgets.digital_twin_widget import DigitalTwinWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Orion Virtual Twin")

    stylesheet = Path(__file__).parent / "assets" / "styles" / "main.qss"
    if stylesheet.is_file():
        app.setStyleSheet(stylesheet.read_text(encoding="utf-8"))

    window = DigitalTwinWindow()
    window.setWindowTitle("Orion Virtual Twin | Standalone veldkaart")

    # Example layout only: robot on the left, opponent on the right, puck centered.
    observation = np.zeros(12, dtype=np.float32)
    observation[5] = 0.75
    observation[7] = -0.75
    window.twin_widget.update_observation_vector(observation)

    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
