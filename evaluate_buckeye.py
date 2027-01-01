#!/usr/bin/env python3
"""Paired Whisper baseline vs Whisper-CD on pinned Buckeye utterances."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

import jiwer
import numpy as np
import soundfile as sf
import torch
import whisper
import whisper_cd
from whisper_cd.evaluation import normalize

DATASET = "alexwengg/buckeye"
REVISION = "81e7fc944f495d5badd226b3fc7cd2697b654ece"
MANIFEST_SHA256 = "e2658e591f6dda8678eedda046a6e901d43b8eae5e556e54df47e4ba67d040f3"
WHISPER_CD_COMMIT = "1e8a85fb271fb975cdb5019fce2e727df3ce0b6e"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
EXPECTED_SAMPLES = 2478


def download(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "whisper-cd-buckeye/1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (OSError, urllib.error.HTTPError) as exc:
            if attempt == attempts - 1 or (isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404)):
                raise
            delay = min(2 ** attempt, 8)
            print(f"Tải thất bại ({type(exc).__name__}); thử lại sau {delay}s", flush=True)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def file_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> list[dict]:
    raw = download(BASE_URL + "manifest.json")
    if file_sha(raw) != MANIFEST_SHA256:
        raise ValueError("Manifest checksum mismatch; stop rather than silently change the dataset")
    manifest = json.loads(raw)
    samples = manifest["samples"]
    if len(samples) != EXPECTED_SAMPLES or len({s["id"] for s in samples}) != EXPECTED_SAMPLES:
        raise ValueError("Manifest does not contain the expected 2478 unique samples")
    for sample in samples:
        path = sample["audio"]
        if path != f"audio/{sample['id']}.wav" or not sample["transcript"].strip():
            raise ValueError(f"Invalid audio path or transcript for {sample['id']}")
    return samples


def check_repository(repo: Path) -> str:
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if commit != WHISPER_CD_COMMIT or dirty:
        raise RuntimeError("Use the clean official Whisper-CD checkout at the pinned commit")
    if not Path(whisper_cd.__file__).resolve().is_relative_to((repo / "src").resolve()):
        raise RuntimeError("Imported whisper_cd does not come from the pinned checkout")
    return commit


def write_summary(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp, path)


def read_checkpoint(path: Path, config: dict, selected: list[dict]) -> list[dict]:
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            f.write(json.dumps({"type": "config", "config": config}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return []
    # A kernel interruption can leave a partial final write. Preserve the original
    # bytes and remove only an incomplete last line; earlier corruption is fatal.
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        boundary = raw.rfind(b"\n")
        if boundary < 0:
            raise ValueError("Checkpoint header is incomplete")
        tail = raw[boundary + 1 :]
        try:
            json.loads(tail)
            repaired = raw + b"\n"
        except (json.JSONDecodeError, UnicodeDecodeError):
            backup = path.with_name(path.name + f".interrupted-{time.time_ns()}.bak")
            backup.write_bytes(raw)
            repaired = raw[: boundary + 1]
            print(f"Đã lưu checkpoint bị gián đoạn vào {backup}; bỏ dòng cuối chưa hoàn tất.", flush=True)
        temp = path.with_name(path.name + ".repair.tmp")
        temp.write_bytes(repaired)
        os.replace(temp, path)
    with path.open("r", encoding="utf-8") as f:
        try:
            header = json.loads(next(f))
        except (StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Checkpoint header is invalid") from exc
        if header != {"type": "config", "config": config}:
            raise ValueError("Checkpoint config differs; choose a new output prefix")
        rows = []
        for line_number, line in enumerate(f, start=2):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid checkpoint line {line_number}; preserve it for inspection") from exc
            kind = value.get("type")
            if kind not in ("result", "skipped"):
                raise ValueError(f"Unexpected checkpoint line {line_number}")
            row = value["row"]
            if kind == "skipped":
                row = {**row, "_checkpoint_type": "skipped"}
            rows.append(row)
    if len(rows) > len(selected) or any(row["id"] != sample["id"] for row, sample in zip(rows, selected)):
        raise ValueError("Checkpoint rows do not match the selected manifest prefix")
    return rows


def duration_mismatch(row: dict, tolerance: float) -> bool:
    return ("manifest_duration_seconds" in row and
            abs(row["duration_seconds"] - row["manifest_duration_seconds"]) > tolerance)


def metric_totals(rows: list[dict]) -> dict:
    result = {}
    for method in ("baseline", "cd"):
        counts = {key: sum(row[method][key] for row in rows) for key in ("substitutions", "deletions", "insertions", "hits")}
        words = counts["hits"] + counts["substitutions"] + counts["deletions"]
        errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
        result[method] = {
            **counts,
            "reference_words": words,
            "wer": errors / words if words else None,
            "total_inference_seconds": sum(row[method]["seconds"] for row in rows),
        }
    return result


def summarize(rows: list[dict], config: dict, expected: int) -> dict:
    tolerance = config.get("duration_tolerance_seconds", 0.5)
    scored = [row for row in rows if row.get("_checkpoint_type") != "skipped"]
    skipped = [row for row in rows if row.get("_checkpoint_type") == "skipped"]
    suspect = [row for row in scored if duration_mismatch(row, tolerance)]
    valid = [row for row in scored if not duration_mismatch(row, tolerance)]
    durations = [row["duration_seconds"] for row in valid]
    return {
        "status": "complete" if len(rows) == expected else "partial",
        "scope": "presegmented Buckeye utterances, decoded independently; not long-form",
        "config": config,
        "expected_samples": expected,
        "processed_samples": len(rows),
        "scored_samples": len(scored),
        "valid_scored_samples": len(valid),
        "skipped_samples": len(skipped),
        "excluded_duration_mismatch_samples": len(suspect),
        "excluded_duration_mismatch_ids": [row["id"] for row in suspect],
        "skipped": [{"id": row["id"], "reason": row["reason"]} for row in skipped],
        "speakers_scored": len({row["speaker"] for row in valid}),
        "audio_seconds": sum(durations),
        "mean_duration_seconds": sum(durations) / len(valid) if valid else None,
        "methods": metric_totals(valid),
        "methods_all_scored": metric_totals(scored),
        "metric_definition": "methods excludes scored audio with |WAV duration - manifest duration| > tolerance; methods_all_scored includes them. Skipped samples are excluded from both.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 means all remaining samples")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent / "Whisper-CD")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 0 or args.threads < 1:
        parser.error("offset/limit must be non-negative and threads must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    commit = check_repository(args.repo.resolve())
    samples = load_manifest()
    selected = samples[args.offset : args.offset + args.limit if args.limit else None]
    if not selected:
        raise ValueError("Selected range is empty")
    config = {
        "dataset": DATASET, "dataset_revision": REVISION, "manifest_sha256": MANIFEST_SHA256,
        "dataset_split": "none provided; manifest order", "offset": args.offset, "limit": args.limit,
        "model": args.model, "device": args.device, "gpu_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
        "torch_version": str(torch.__version__), "whisper_version": whisper.__version__, "whisper_cd_commit": commit,
        "language": "en", "temperature": 0.0, "beam_size": None, "decoder": "GreedyDecoder", "condition_on_previous_text": True,
        "alpha": 1.0, "tau": 1.0, "snr_db": 10.0, "shift_seconds": 7.0, "seed": 42,
        "threads": args.threads, "normalizer": "whisper_cd.evaluation.normalize",
        "duration_tolerance_seconds": 0.5,
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_prefix.with_suffix(".jsonl")
    summary_file = args.output_prefix.with_suffix(".summary.json")
    rows = read_checkpoint(checkpoint, config, selected)
    write_summary(summary_file, summarize(rows, config, len(selected)))
    if len(rows) == len(selected):
        print(f"Đã hoàn tất {len(rows)}/{len(selected)} mẫu; không chạy lại.", flush=True)
        return
    model = whisper.load_model(args.model, device=args.device)
    common = {"language": "en", "temperature": 0.0, "condition_on_previous_text": True, "fp16": args.device.startswith("cuda")}
    for i in range(len(rows), len(selected)):
        sample = selected[i]
        raw = download(BASE_URL + urllib.parse.quote(sample["audio"], safe="/"))
        audio, sample_rate = sf.read(io.BytesIO(raw), dtype="float32")
        if sample_rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError(f"Invalid mono 16kHz waveform: {sample['id']}")
        duration = len(audio) / sample_rate
        row = {"index": args.offset + i, "id": sample["id"], "speaker": sample["speaker"], "audio_path": sample["audio"], "audio_sha256": file_sha(raw), "duration_seconds": duration, "manifest_duration_seconds": float(sample["duration_s"]), "reference": sample["transcript"]}
        reason = None
        if len(audio) == 0:
            reason = "empty_wav_zero_samples"
        elif not math.isclose(duration, float(sample["duration_s"]), abs_tol=config["duration_tolerance_seconds"]):
            reason = "duration_mismatch_over_tolerance"
        if reason:
            row["reason"] = reason
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "skipped", "row": row}, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            rows.append({**row, "_checkpoint_type": "skipped"})
            write_summary(summary_file, summarize(rows, config, len(selected)))
            print(f"[{len(rows)}/{len(selected)}] BỎ QUA {sample['id']}: {reason}", flush=True)
            continue
        for name, fn in (("baseline", whisper.transcribe), ("cd", whisper_cd.transcribe)):
            torch.manual_seed(42)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            started = time.perf_counter()
            kwargs = {"alpha": 1.0, "tau": 1.0, "snr_db": 10.0, "shift_seconds": 7.0, "seed": 42} if name == "cd" else {}
            prediction = fn(model, audio, **common, **kwargs)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            elapsed = time.perf_counter() - started
            measures = jiwer.process_words(normalize(sample["transcript"]), normalize(prediction["text"]))
            row[name] = {"text": prediction["text"], "seconds": elapsed, "substitutions": measures.substitutions, "deletions": measures.deletions, "insertions": measures.insertions, "hits": measures.hits}
        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "result", "row": row}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
        write_summary(summary_file, summarize(rows, config, len(selected)))
        print(f"[{len(rows)}/{len(selected)}] {sample['id']} baseline={row['baseline']['seconds']:.2f}s cd={row['cd']['seconds']:.2f}s", flush=True)
    print(f"Đã lưu {checkpoint} và {summary_file}", flush=True)


if __name__ == "__main__":
    main()
