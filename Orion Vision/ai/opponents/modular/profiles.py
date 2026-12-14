"""Single-behavior profiles for isolated tuning in Live Camera Stream."""

from __future__ import annotations

from .controller import ModularOpponent
from .states import ModularState


class DefendOpponent(ModularOpponent):
    def __init__(self) -> None:
        super().__init__(forced_state=ModularState.DEFEND)


class ReceiveOpponent(ModularOpponent):
    def __init__(self) -> None:
        super().__init__(forced_state=ModularState.RECEIVE)


class CornerClearOpponent(ModularOpponent):
    def __init__(self) -> None:
        super().__init__(forced_state=ModularState.CORNER_CLEAR)


class StrikeOpponent(ModularOpponent):
    def __init__(self) -> None:
        super().__init__(forced_state=ModularState.STRIKE)

