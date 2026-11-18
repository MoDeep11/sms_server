"""Disabled conversation context implementation without Redis dependencies."""

from app.interfaces import ConversationTurn


class NullContextStore:
    def load(self, session_id: str) -> tuple[ConversationTurn, ...]:
        return ()

    def append(self, session_id: str, turn: ConversationTurn) -> None:
        return None

    def clear(self, session_id: str) -> None:
        return None
