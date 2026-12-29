import numpy as np

from emulsifier.library import add_mix, next_version, read_notes, write_overview

SOUND = np.zeros((2, 4410), np.float32)


def test_each_combination_gets_its_own_folder(tmp_path):
    first = add_mix(tmp_path, "A x B", SOUND, "echo out", "2:40", "details")
    second = add_mix(tmp_path, "A x B", SOUND, "drum bridge", "2:50", "details")
    other = add_mix(tmp_path, "B x A", SOUND, "echo out", "2:30", "details")
    assert first == tmp_path / "A x B" / "A x B - V1.flac"
    assert second.name == "A x B - V2.flac" and other.parent.name == "B x A"
    overview = (tmp_path / "Overview.txt").read_text(encoding="utf-8")
    assert "A x B\n   V1  echo out" in overview and "To review" in overview


def test_hand_written_feedback_survives(tmp_path):
    add_mix(tmp_path, "A x B", SOUND, "echo out", "2:40", "details")
    notes = tmp_path / "A x B" / "Notes.txt"
    edited = notes.read_text(encoding="utf-8").replace("Score:", "Score: 9/10").replace("Feedback:", "Feedback: great")
    notes.write_text(edited, encoding="utf-8")
    add_mix(tmp_path, "A x B", SOUND, "drum bridge", "2:50", "details")
    assert "Feedback: great" in notes.read_text(encoding="utf-8")
    assert read_notes(tmp_path / "A x B")["1"]["Score"] == "9/10"
    write_overview(tmp_path)
    assert "9/10" in (tmp_path / "Overview.txt").read_text(encoding="utf-8")


def test_numbers_are_never_reused(tmp_path):
    older = tmp_path / "A x B" / "Older"
    older.mkdir(parents=True)
    (older / "A x B - V4 (first try).flac").touch()
    assert next_version(tmp_path / "A x B", "A x B") == 5
