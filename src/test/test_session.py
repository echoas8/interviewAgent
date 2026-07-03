from __future__ import annotations

import pytest

from core.messages import Message
from session import CheckpointManager, SessionManager, SessionRestorer


def test_session_round_trip_persists_state_and_context(tmp_path) -> None:
    db_path = tmp_path / "sessions.sqlite3"
    manager = SessionManager(db_path)
    session = manager.create(
        {"type": "transcript", "content": "Interview transcript"},
        {"temperature": 0.25, "max_budget": 2.5},
    )
    session["state"]["custom"] = {"score": 90}  # type: ignore[typeddict-unknown-key]
    session["context_manager"].add_message(
        Message(role="user", content="Please diagnose this answer")
    )
    manager.save(session)
    session_id = session["id"]
    manager.close()

    reloaded_manager = SessionManager(db_path)
    reloaded = reloaded_manager.get(session_id)

    assert reloaded is not None
    assert reloaded["config"]["temperature"] == 0.25
    assert reloaded["config"]["max_budget"] == 2.5
    assert reloaded["state"]["custom"] == {"score": 90}  # type: ignore[typeddict-unknown-key]
    assert reloaded["context_manager"].all_messages[0].content == (
        "Please diagnose this answer"
    )
    reloaded_manager.close()


def test_session_updates_lists_and_deletes(tmp_path) -> None:
    manager = SessionManager(tmp_path / "sessions.sqlite3")
    session = manager.create({"type": "audio", "content": "answer.wav"})

    manager.update_status(session["id"], "processing")
    manager.update_progress(session["id"], done=2, total=5, phase="内容诊断")
    manager.update_state(session["id"], {"mode": "diagnose"})

    summaries = manager.list(status="processing", limit=1)
    assert len(summaries) == 1
    assert summaries[0]["progress"] == {
        "done": 2,
        "total": 5,
        "current": 3,
        "phase": "内容诊断",
    }
    assert manager.get(session["id"])["state"]["mode"] == "diagnose"  # type: ignore[index]

    manager.delete(session["id"])
    assert manager.get(session["id"]) is None
    manager.close()


def test_session_resolves_and_validates_audio_config(tmp_path) -> None:
    manager = SessionManager(tmp_path / "sessions.sqlite3")
    session = manager.create(
        {"type": "audio", "content": "answer.wav"},
        {
            "audio": {
                "language": "en",
                "speaker_detection": "heuristic",
                "filler_words": ["um", "uh", "um"],
                "long_pause_threshold_ms": 1500,
                "ideal_wpm": {"min": 120, "max": 170},
            }
        },
    )

    assert session["config"]["audio"] == {
        "language": "en",
        "denoise": False,
        "speaker_detection": "heuristic",
        "filler_words": ["um", "uh"],
        "long_pause_threshold_ms": 1500,
        "ideal_wpm": {"min": 120, "max": 170},
    }

    with pytest.raises(ValueError, match="min < max"):
        manager.create(
            {"type": "audio", "content": "invalid.wav"},
            {"audio": {"ideal_wpm": {"min": 200, "max": 100}}},
        )
    manager.close()


def test_checkpoint_resume_and_rewind(tmp_path) -> None:
    manager = SessionManager(tmp_path / "sessions.sqlite3")
    checkpoints = CheckpointManager(manager, interval=1)
    restorer = SessionRestorer(manager, checkpoints)
    session = manager.create({"type": "transcript", "content": "Transcript"})

    manager.update_progress(session["id"], done=1, total=2, phase="第一题")
    session["state"]["mode"] = "diagnose"
    session["context_manager"].add_message(Message(role="user", content="first"))
    first_id = checkpoints.create(
        session,
        session["context_manager"].all_messages,
    )

    manager.update_progress(session["id"], done=2, total=2, phase="第二题")
    session["context_manager"].add_message(Message(role="user", content="second"))
    checkpoints.create(session, session["context_manager"].all_messages)

    rewound = restorer.rewind_to(session["id"], first_id)
    assert rewound["status"] == "processing"
    assert rewound["progress"]["done"] == 1
    assert [message.content for message in rewound["context_manager"].all_messages] == [
        "first"
    ]
    assert len(checkpoints.list(session["id"])) == 1

    manager.update_status(session["id"], "paused")
    resumed = restorer.resume(session["id"])
    assert resumed["status"] == "processing"
    assert resumed["progress"]["done"] == 1

    manager.update_status(session["id"], "completed")
    with pytest.raises(ValueError, match="already completed"):
        restorer.resume(session["id"])
    manager.close()
