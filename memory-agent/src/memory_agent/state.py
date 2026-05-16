"""Define the shared values — advanced state with summary & metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state for the advanced memory agent."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The full conversation message history."""

    conversation_summary: Optional[str] = field(default=None)
    """Rolling summary of older conversation turns (auto-generated when history grows long)."""

    turn_count: int = field(default=0)
    """Number of completed conversation turns — used to trigger periodic reflection."""

    memory_count: int = field(default=0)
    """Total memories stored in this session — tracked for diagnostics."""

    mood: str = field(default="neutral")
    """The current detected emotional state of the user."""


__all__ = ["State"]
