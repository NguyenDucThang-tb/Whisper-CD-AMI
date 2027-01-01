import ast
import json
from pathlib import Path

import pytest

import evaluate_buckeye as task


def test_corpus_wer_uses_total_errors_and_includes_empty_references():
    rows = [
        {"speaker": "s1", "duration_seconds": 2, "baseline": {"hits": 8, "substitutions": 1, "deletions": 1, "insertions": 0, "seconds": 1}, "cd": {"hits": 9, "substitutions": 0, "deletions": 1, "insertions": 0, "seconds": 2}},
        {"speaker": "s2", "duration_seconds": 1, "baseline": {"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 2, "seconds": 1}, "cd": {"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 1, "seconds": 2}},
    ]
    result = task.summarize(rows, {}, 2)
    assert result["status"] == "complete"
    assert result["methods"]["baseline"]["wer"] == pytest.approx(0.4)
    assert result["methods"]["cd"]["wer"] == pytest.approx(0.2)
    assert result["speakers_scored"] == 2


def test_resume_validates_config_and_manifest_prefix(tmp_path):
    p = tmp_path / "run.jsonl"
    config = {"alpha": 1.0}
    selected = [{"id": "a"}, {"id": "b"}]
    assert task.read_checkpoint(p, config, selected) == []
    with p.open("a") as f:
        f.write(json.dumps({"type": "result", "row": {"id": "a"}}) + "\n")
    assert task.read_checkpoint(p, config, selected) == [{"id": "a"}]
    with pytest.raises(ValueError, match="config differs"):
        task.read_checkpoint(p, {"alpha": 2.0}, selected)
    with pytest.raises(ValueError, match="manifest prefix"):
        task.read_checkpoint(p, config, [{"id": "different"}])


def test_interrupted_final_line_is_backed_up_and_recovered(tmp_path):
    p = tmp_path / "run.jsonl"
    header = json.dumps({"type": "config", "config": {}}) + "\n"
    row = json.dumps({"type": "result", "row": {"id": "a"}}) + "\n"
    original = (header + row + '{"type":"result","row":').encode()
    p.write_bytes(original)
    assert task.read_checkpoint(p, {}, [{"id": "a"}, {"id": "b"}]) == [{"id": "a"}]
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert p.read_text() == header + row


def test_notebook_embeds_current_evaluator():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "Whisper_CD_Buckeye_Kaggle.ipynb").read_text())
    cell = ast.parse("".join(notebook["cells"][5]["source"]))
    assignment = next(n for n in cell.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "source" for t in n.targets))
    assert ast.literal_eval(assignment.value) == (root / "evaluate_buckeye.py").read_text()


def test_skipped_and_previous_mismatch_are_excluded_but_auditable(tmp_path):
    c = {"duration_tolerance_seconds": 0.5}
    scores = {"hits": 8, "substitutions": 1, "deletions": 1, "insertions": 0, "seconds": 1}
    valid = {"id": "valid", "speaker": "s1", "duration_seconds": 4, "manifest_duration_seconds": 4.2, "baseline": scores, "cd": scores}
    mismatch = {"id": "truncated", "speaker": "s1", "duration_seconds": 11, "manifest_duration_seconds": 24, "baseline": scores, "cd": scores}
    skipped = {"id": "empty", "speaker": "s1", "duration_seconds": 0, "manifest_duration_seconds": 17, "reason": "empty_wav_zero_samples", "_checkpoint_type": "skipped"}
    result = task.summarize([valid, mismatch, skipped], c, 3)
    assert result["status"] == "complete"
    assert (result["processed_samples"], result["scored_samples"], result["valid_scored_samples"], result["skipped_samples"]) == (3, 2, 1, 1)
    assert result["excluded_duration_mismatch_ids"] == ["truncated"]
    assert result["methods"]["baseline"]["reference_words"] == 10
    assert result["methods_all_scored"]["baseline"]["reference_words"] == 20
    p = tmp_path / "run.jsonl"
    p.write_text(json.dumps({"type": "config", "config": c}) + "\n" + json.dumps({"type": "skipped", "row": {k:v for k,v in skipped.items() if k != "_checkpoint_type"}}) + "\n")
    assert task.read_checkpoint(p, c, [{"id": "empty"}])[0]["_checkpoint_type"] == "skipped"
