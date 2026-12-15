"""Composable BaseOpponent scripts selected by a table-state router."""

from .controller import StateScriptOpponent
from .live_adapter import LiveStateScriptOpponent

__all__ = ["LiveStateScriptOpponent", "StateScriptOpponent"]
