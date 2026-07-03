from __future__ import annotations

import asyncio

from context.manager import ContextManager
from session.checkpoint import CheckpointManager
from session.manager import SessionManager
from session.types import Session, SessionCheckpoint


class SessionRestorer:
    def __init__(
        self,
        session_manager: SessionManager,
        checkpoints: CheckpointManager,
    ) -> None:
        self.session_manager = session_manager
        self.checkpoints = checkpoints

    def resume(self, session_id: str) -> Session:
        session = self._require_resumable(session_id)
        checkpoint = self.checkpoints.get_latest(session_id)
        if checkpoint is not None:
            self._restore_checkpoint(session, checkpoint)

        session["status"] = "processing"
        session["abort_controller"] = asyncio.Event()
        self.session_manager.save(session)
        return session

    def rewind_to(self, session_id: str, checkpoint_id: str) -> Session:
        checkpoint = self.checkpoints.rewind(session_id, checkpoint_id)
        if checkpoint is None:
            raise ValueError("Checkpoint not found")

        session = self.session_manager.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        self._restore_checkpoint(session, checkpoint)
        session["status"] = "processing"
        session["abort_controller"] = asyncio.Event()
        self.session_manager.save(session)
        return session

    def _require_resumable(self, session_id: str) -> Session:
        session = self.session_manager.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        if session["status"] == "completed":
            raise ValueError("Session already completed")
        return session

    @staticmethod
    def _restore_checkpoint(
        session: Session,
        checkpoint: SessionCheckpoint,
    ) -> None:
        session["progress"] = checkpoint["progress"].copy()
        session["state"] = checkpoint["state"].copy()
        context_manager = ContextManager()
        for message in checkpoint["messages"]:
            context_manager.add_message(message)
        session["context_manager"] = context_manager
