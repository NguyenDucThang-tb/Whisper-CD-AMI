#!/usr/bin/env python3
"""Paired long-form Earnings-22 evaluation: baseline/CD × context on/off."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import jiwer
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import whisper
import whisper_cd
from whisper_cd.evaluation import normalize

DATASET = "distil-whisper/earnings22"
REVISION = "0a034f9ed86d33a3859d9025d3e621cf243773ab"
MANIFEST_SHA256 = "0e012d92f9db59db14e379b6e78ae81944dbd847686e8cc28bfbe1a715be265a"
WHISPER_CD_COMMIT = "1e8a85fb271fb975cdb5019fce2e727df3ce0b6e"
CONDITIONS = (("baseline_context", False, True), ("cd_context", True, True),
              ("baseline_no_context", False, False), ("cd_no_context", True, False))
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict:
    if file_sha(path) != MANIFEST_SHA256:
        raise ValueError("Manifest SHA-256 mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = manifest["rows"]
    if manifest["dataset"] != DATASET or manifest["revision"] != REVISION or len(rows) != 125 or len({r["file_id"] for r in rows}) != 125:
        raise ValueError("Unexpected Earnings-22 dataset manifest")
    if set(manifest["shards"]) != {r["shard"] for r in rows}:
        raise ValueError("Dataset manifest has inconsistent shards")
    return manifest


def select_samples(rows: list[dict], subset: str) -> list[dict]:
    ordered = sorted(rows, key=lambda r: (float(r["file_length"]), r["file_id"]))
    if subset == "pilot1":
        return ordered[:1]  # shortest recording: real long-form pipeline smoke
    if subset == "quantile13":
        return [ordered[(i * (len(ordered) - 1)) // 12] for i in range(13)]
    if subset == "all125":
        return ordered
    raise ValueError(f"Unknown subset: {subset}")


def check_repo(repo: Path) -> str:
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if commit != WHISPER_CD_COMMIT or dirty:
        raise RuntimeError("Use the clean official Whisper-CD checkout at the pinned commit")
    if not Path(whisper_cd.__file__).resolve().is_relative_to((repo / "src").resolve()):
        raise RuntimeError("Imported whisper_cd is not from the pinned checkout")
    return commit


def ensure_shard(shard: str, info: dict, cache: Path) -> Path:
    """Download atomically, verify SHA-256; partial files never count as cached."""
    if not shard.startswith("full/") or ".." in Path(shard).parts:
        raise ValueError("Invalid shard path")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / Path(shard).name
    if target.exists():
        if target.stat().st_size == info["size"] and file_sha(target) == info["sha256"]:
            return target
        raise ValueError(f"Cached shard failed checksum; inspect or remove {target}")
    partial = target.with_suffix(target.suffix + ".partial")
    url = BASE + shard
    for attempt in range(4):
        try:
            print(f"Đang tải {shard} ({info['size'] / 1e6:.0f} MB)...", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "whisper-cd-earnings22/1"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if partial.stat().st_size != info["size"] or file_sha(partial) != info["sha256"]:
                raise ValueError("Downloaded shard size or SHA-256 mismatch")
            os.replace(partial, target)
            return target
        except (OSError, urllib.error.HTTPError) as exc:
            if attempt == 3 or (isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404)):
                raise
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("unreachable")


def read_recording(sample: dict, shard_file: Path) -> tuple[bytes, str]:
    # Parquet full config contains one audio object and full transcript per recording.
    table = pq.read_table(shard_file, columns=["audio", "file_id", "transcription"])
    if sample["row"] >= table.num_rows:
        raise ValueError("Manifest row exceeds shard")
    item = table.slice(sample["row"], 1).to_pylist()[0]
    if item["file_id"] != sample["file_id"]:
        raise ValueError("File ID does not match pinned manifest")
    encoded = item["audio"]["bytes"]
    reference = item["transcription"]
    if not encoded or not reference or not normalize(reference):
        raise ValueError(f"Missing audio or reference for {sample['file_id']}")
    return encoded, reference


def find_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("Install ffmpeg or imageio-ffmpeg") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(encoded: bytes, ffmpeg: str, cache: Path) -> np.ndarray:
    """Decode full source file to mono 16 kHz using Whisper's FFmpeg settings."""
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", dir=cache) as audio_file:
        audio_file.write(encoded)
        audio_file.flush()
        command = [ffmpeg, "-nostdin", "-threads", "0", "-i", audio_file.name, "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000", "-"]
        result = subprocess.run(command, capture_output=True, check=True)
    audio = np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Decoded audio is empty or non-finite")
    return audio


def metric_counts(reference: str, hypothesis: str) -> dict:
    metric = jiwer.process_words(normalize(reference), normalize(hypothesis))
    return {"substitutions": metric.substitutions, "deletions": metric.deletions,
            "insertions": metric.insertions, "hits": metric.hits}


def stats(events: list[dict]) -> dict:
    counts = {k: sum(event[k] for event in events) for k in ("substitutions", "deletions", "insertions", "hits")}
    nwords = counts["hits"] + counts["substitutions"] + counts["deletions"]
    errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    elapsed = sum(event["inference_seconds"] for event in events)
    duration = sum(event["duration_seconds"] for event in events)
    return {**counts, "reference_words": nwords, "wer": errors / nwords if nwords else None,
            "inference_seconds": elapsed, "audio_seconds": duration,
            "rtf": elapsed / duration if duration else None, "recordings": len(events)}


def summarize(config: dict, events: list[dict]) -> dict:
    ids = config["selected_ids"]
    event_map = {(e["file_id"], e["condition"]): e for e in events}
    fully_scored = [fid for fid in ids if all((fid, cond[0]) in event_map for cond in CONDITIONS)]
    per_condition = {cond[0]: stats([e for e in events if e["condition"] == cond[0]]) for cond in CONDITIONS}
    paired = {cond[0]: stats([event_map[(fid, cond[0])] for fid in fully_scored]) for cond in CONDITIONS}
    wer = {key: value["wer"] for key, value in paired.items()}
    comparisons = {}
    for label, left, right in (("cd_minus_baseline_context_pp", "cd_context", "baseline_context"),
                                ("cd_minus_baseline_no_context_pp", "cd_no_context", "baseline_no_context"),
                                ("baseline_context_minus_no_context_pp", "baseline_context", "baseline_no_context"),
                                ("cd_context_minus_no_context_pp", "cd_context", "cd_no_context")):
        comparisons[label] = 100 * (wer[left] - wer[right]) if wer[left] is not None and wer[right] is not None else None
    return {"status": "complete" if len(fully_scored) == len(ids) else "partial",
            "scope": "full original recordings; 2x2 paired context ablation",
            "config": config, "selected_recordings": len(ids), "complete_recordings": len(fully_scored),
            "completed_conditions": len(events), "fully_scored_ids": fully_scored,
            "paired_conditions": paired, "per_condition_completed": per_condition,
            "comparisons_on_matched_recordings": comparisons}


def atomic_json(path: Path, content: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_events(path: Path, config: dict) -> list[dict]:
    if not path.exists():
        append_event(path, {"type": "config", "config": config}, create=True)
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n")
        if cut < 0:
            raise ValueError("Incomplete checkpoint header")
        try:
            json.loads(raw[cut + 1:])
            repaired = raw + b"\n"
        except (json.JSONDecodeError, UnicodeDecodeError):
            backup = path.with_name(path.name + f".interrupted-{time.time_ns()}.bak")
            backup.write_bytes(raw)
            print(f"Lưu checkpoint trước khôi phục: {backup}", flush=True)
            repaired = raw[:cut + 1]
        tmp = path.with_name(path.name + ".repair.tmp")
        tmp.write_bytes(repaired)
        os.replace(tmp, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or json.loads(lines[0]) != {"type": "config", "config": config}:
        raise ValueError("Checkpoint config differs; choose a new output prefix")
    events = []
    for line in lines[1:]:
        entry = json.loads(line)
        if entry.get("type") != "result":
            raise ValueError("Invalid checkpoint entry")
        events.append(entry["event"])
    expected = [(fid, cond[0]) for fid in config["selected_ids"] for cond in CONDITIONS]
    actual = [(event["file_id"], event["condition"]) for event in events]
    if actual != expected[:len(actual)]:
        raise ValueError("Checkpoint does not match the selected file/condition order")
    for fid in config["selected_ids"]:
        group = [x for x in events if x["file_id"] == fid]
        if len({(x["audio_sha256"], x["reference_sha256"]) for x in group}) > 1:
            raise ValueError(f"Checkpoint contains inconsistent audio/reference for {fid}")
    return events


def append_event(path: Path, entry: dict, create: bool = False) -> None:
    with path.open("x" if create else "a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output-prefix", type=Path, required=True)
    p.add_argument("--subset", choices=("pilot1", "quantile13", "all125"), default="quantile13")
    p.add_argument("--model", default="turbo")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--alpha", type=float, default=1.0)
    args = p.parse_args()
    if args.threads < 1 or not np.isfinite(args.alpha) or args.alpha < 0:
        p.error("Invalid threads or alpha")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    manifest = load_manifest(args.manifest)
    samples = select_samples(manifest["rows"], args.subset)
    commit = check_repo(args.repo.resolve())
    ffmpeg = find_ffmpeg()
    ffmpeg_version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    config = {"evaluator_sha256": file_sha(Path(__file__).resolve()), "dataset": DATASET, "revision": REVISION, "config": "full", "split": "test", "manifest_sha256": MANIFEST_SHA256,
              "subset": args.subset, "selection": "pilot1=shortest; quantile13=duration-ranked floor(i*124/12); all125=duration order",
              "selected_ids": [x["file_id"] for x in samples], "model": args.model, "device": args.device,
              "gpu_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None,
              "torch_version": str(torch.__version__), "whisper_version": whisper.__version__, "pyarrow_version": pa.__version__, "ffmpeg_version": ffmpeg_version,
              "whisper_cd_commit": commit, "language": "en", "temperature": 0.0, "beam_size": None, "decoder": "GreedyDecoder",
              "conditions": [x[0] for x in CONDITIONS], "alpha": args.alpha, "tau": 1.0, "snr_db": 10.0, "shift_seconds": 7.0, "seed": 42,
              "threads": args.threads, "normalizer": "whisper_cd.evaluation.normalize", "audio": "full file decoded with ffmpeg mono 16kHz"}
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(str(args.output_prefix) + ".jsonl")
    summary_path = Path(str(args.output_prefix) + ".summary.json")
    events = read_events(checkpoint, config)
    atomic_json(summary_path, summarize(config, events))
    if len(events) == len(samples) * len(CONDITIONS):
        print("Đã hoàn tất; không chạy lại.", flush=True)
        return
    print("Số bản ghi:", len(samples), "| tổng số điều kiện:", len(samples) * len(CONDITIONS), "| đã hoàn thành:", len(events), flush=True)
    model = whisper.load_model(args.model, device=args.device)
    for file_index, sample in enumerate(samples):
        completed = [e for e in events if e["file_id"] == sample["file_id"]]
        if len(completed) == len(CONDITIONS):
            continue
        shard = ensure_shard(sample["shard"], manifest["shards"][sample["shard"]], args.cache_dir)
        encoded, reference = read_recording(sample, shard)
        audio_hash = hashlib.sha256(encoded).hexdigest()
        reference_hash = hashlib.sha256(reference.encode("utf-8")).hexdigest()
        if completed and any(e["audio_sha256"] != audio_hash or e["reference_sha256"] != reference_hash for e in completed):
            raise ValueError("Audio or reference changed on resume")
        audio = decode_audio(encoded, ffmpeg, args.cache_dir)
        duration = len(audio) / 16000
        print(f"[{file_index + 1}/{len(samples)}] {sample['file_id']} | {duration / 60:.1f} phút", flush=True)
        for name, is_cd, context in CONDITIONS[len(completed):]:
            common = {"language": "en", "temperature": 0.0, "condition_on_previous_text": context, "fp16": args.device.startswith("cuda"), "verbose": False}
            cd_options = {"alpha": args.alpha, "tau": 1.0, "snr_db": 10.0, "shift_seconds": 7.0, "seed": 42} if is_cd else {}
            torch.manual_seed(42)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            start = time.perf_counter()
            prediction = (whisper_cd.transcribe if is_cd else whisper.transcribe)(model, audio, **common, **cd_options)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(torch.device(args.device))
            seconds = time.perf_counter() - start
            counts = metric_counts(reference, prediction["text"])
            event = {"file_id": sample["file_id"], "condition": name, "duration_seconds": duration,
                     "manifest_duration_seconds": float(sample["file_length"]), "audio_sha256": audio_hash,
                     "reference_sha256": reference_hash, "reference": reference, "hypothesis": prediction["text"],
                     "inference_seconds": seconds, "segments": len(prediction["segments"]), **counts}
            append_event(checkpoint, {"type": "result", "event": event})
            events.append(event)
            atomic_json(summary_path, summarize(config, events))
            print(f"  {name}: {seconds:.1f}s, segments={event['segments']}", flush=True)
        del audio, encoded
    print("Đã hoàn tất:", summary_path, flush=True)


if __name__ == "__main__":
    main()
