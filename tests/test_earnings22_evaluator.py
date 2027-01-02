import hashlib
import io
import json
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import evaluate_earnings22 as e


def event(file_id, condition, errors=0):
    return dict(file_id=file_id, condition=condition, hits=10-errors, substitutions=errors,
                deletions=0, insertions=0, inference_seconds=2, duration_seconds=20,
                audio_sha256='audio', reference_sha256='reference')


def test_selection_is_fixed_and_spans_125_recordings():
    root = Path(__file__).resolve().parents[1]
    manifest = e.load_manifest(root / 'manifests/earnings22_full_metadata.json')
    assert len(e.select_samples(manifest['rows'], 'all125')) == 125
    selected = e.select_samples(manifest['rows'], 'quantile13')
    assert len(selected) == len({s['file_id'] for s in selected}) == 13
    assert selected[0]['file_id'] == '4474955'
    assert selected[-1]['file_id'] == '4469669'
    assert e.select_samples(manifest['rows'], 'pilot1')[0] == selected[0]


def test_summary_only_compares_complete_matched_recordings():
    config = {'selected_ids':['a','b']}
    events = [event('a', c[0], 1 if c[0]=='cd_context' else 2) for c in e.CONDITIONS]
    events.append(event('b','baseline_context',9))
    summary = e.summarize(config, events)
    assert summary['status'] == 'partial' and summary['complete_recordings'] == 1
    assert summary['per_condition_completed']['baseline_context']['recordings'] == 2
    assert summary['paired_conditions']['baseline_context']['wer'] == pytest.approx(0.2)
    assert summary['paired_conditions']['cd_context']['wer'] == pytest.approx(0.1)
    assert summary['comparisons_on_matched_recordings']['cd_minus_baseline_context_pp'] == pytest.approx(-10)


def test_resume_requires_same_order_and_audio_identity(tmp_path):
    path = tmp_path / 'checkpoint.jsonl'
    cfg = {'selected_ids':['a']}
    assert e.read_events(path,cfg) == []
    a=event('a','baseline_context');e.append_event(path,{'type':'result','event':a})
    assert len(e.read_events(path,cfg))==1
    with pytest.raises(ValueError,match='config differs'):
        e.read_events(path,{'selected_ids':['other']})
    b=event('a','cd_context');b['audio_sha256']='other';e.append_event(path,{'type':'result','event':b})
    with pytest.raises(ValueError,match='inconsistent audio'):
        e.read_events(path,cfg)


def test_interrupted_last_line_is_backed_up(tmp_path):
    path=tmp_path/'checkpoint.jsonl';cfg={'selected_ids':['a']}
    e.read_events(path,cfg)
    with path.open('a') as f:f.write('{"type":"res')
    original=path.read_bytes()
    assert e.read_events(path,cfg)==[]
    backups=list(tmp_path.glob('*.bak'))
    assert len(backups)==1 and backups[0].read_bytes()==original


def test_parquet_reads_one_complete_file_and_validates_id(tmp_path):
    table=pa.table({'audio':pa.array([{'bytes':b'audio_bytes','path':'a.mp3'}]),'file_id':['a'],'transcription':['hello world']})
    path=tmp_path/'sample.parquet';pq.write_table(table,path)
    data,ref=e.read_recording({'row':0,'file_id':'a'},path)
    assert data==b'audio_bytes' and ref=='hello world'
    with pytest.raises(ValueError,match='File ID'):
        e.read_recording({'row':0,'file_id':'b'},path)


def test_ffmpeg_decodes_entire_audio_and_resamples(tmp_path):
    audio=np.zeros(40*8000,dtype=np.int16)
    bio=io.BytesIO()
    with wave.open(bio,'wb') as out:
        out.setnchannels(1);out.setsampwidth(2);out.setframerate(8000);out.writeframes(audio.tobytes())
    decoded=e.decode_audio(bio.getvalue(),e.find_ffmpeg(),tmp_path)
    assert decoded.dtype==np.float32 and len(decoded)==40*16000


def test_notebook_embeds_current_source_and_manifest():
    import ast
    root=Path(__file__).resolve().parents[1]
    n=json.loads((root/'Whisper_CD_Earnings22_Kaggle.ipynb').read_text())
    source=''.join(n['cells'][5]['source']);tree=ast.parse(source)
    assignments={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('script_source','manifest_source')}
    assert assignments['script_source']==(root/'evaluate_earnings22.py').read_text()
    assert assignments['manifest_source']==(root/'manifests/earnings22_full_metadata.json').read_text()
