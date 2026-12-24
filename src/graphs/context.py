"""What a graph run needs from its session, passed through LangGraph's runtime context."""

import threading
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel

from src.events.snapshots import SnapshotStore


class RunCancelled(Exception):
    """Raised inside a node to stop at a safe point after the user cancels."""


@dataclass(frozen=True)
class RunContext:
    run_id: str
    session_id: str
    model: BaseChatModel
    model_name: str
    is_demo_model: bool
    snapshots: SnapshotStore
    cancelled: threading.Event

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise RunCancelled
