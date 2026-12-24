"""Everything that belongs to one browser session, and to no other."""

from dataclasses import dataclass, field
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from src.config.settings import Settings
from src.events.log import EventLog
from src.events.redaction import Redactor
from src.events.snapshots import SnapshotStore
from src.graphs.demo import build_demo_graph
from src.graphs.runner import RunManager


@dataclass
class SessionContext:
    session_id: str
    redactor: Redactor
    events: EventLog
    snapshots: SnapshotStore
    checkpointer: InMemorySaver
    runs: RunManager
    conversation_id: str = field(default_factory=lambda: uuid4().hex[:8])

    @classmethod
    def create(cls, settings: Settings) -> "SessionContext":
        session_id = f"ses_{uuid4().hex}"
        redactor = Redactor(settings.secret_values(), redact_pii=settings.redact_pii)
        events = EventLog(redactor, settings.max_events)
        snapshots = SnapshotStore(redactor, settings.max_snapshots)
        checkpointer = InMemorySaver()
        return cls(
            session_id=session_id,
            redactor=redactor,
            events=events,
            snapshots=snapshots,
            checkpointer=checkpointer,
            runs=RunManager(
                session_id=session_id,
                graph=build_demo_graph(checkpointer),
                events=events,
                snapshots=snapshots,
            ),
        )

    def new_conversation(self) -> None:
        self.conversation_id = uuid4().hex[:8]
