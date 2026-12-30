#!/usr/bin/env python3
"""Paired smoke test on individual AMI utterances, not a long-form evaluation."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
import urllib.parse
import urllib.request
import numpy as np
import soundfile as sf
import torch
import whisper
import whisper_cd
from whisper_cd.evaluation import corpus_wer, normalize

DATASET = 'edinburghcstr/ami'
REVISION = '46f28f2503e2ec48f8867a84eef356c70476beab'
BASE = 'https://datasets-server.huggingface.co/rows'

def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'whisper-cd-ami-eval/1'}), timeout=90) as f:
        return json.load(f)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='tiny', help='use turbo for the paper backbone')
    p.add_argument('--device', default='cpu')
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--output', type=Path, default=Path('results/smoke_tiny.json'))
    a = p.parse_args()
    if a.count < 1 or a.count > 100:
        p.error('--count must be in 1..100')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    metadata = get_json('https://huggingface.co/api/datasets/edinburghcstr/ami')
    if metadata['sha'] != REVISION:
        raise RuntimeError('dataset revision changed; pin a new manifest before running')
    query = urllib.parse.urlencode(dict(dataset=DATASET, config='ihm', split='test', offset=0, length=100))
    data = get_json(BASE+'?'+query)
    selected = [x for x in data['rows'] if 7 <= x['row']['end_time'] - x['row']['begin_time'] <= 20 and x['row']['text'].strip()][:a.count]
    if len(selected) != a.count:
        raise RuntimeError(f'found only {len(selected)} suitable samples')
    model = whisper.load_model(a.model, device=a.device)
    rows=[]
    for entry in selected:
        row=entry['row']
        url=row['audio'][0]['src']
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'whisper-cd-ami-eval/1'}),timeout=90) as f: raw=f.read()
        audio,sr=sf.read(io.BytesIO(raw),dtype='float32')
        if sr != 16000 or audio.ndim != 1: raise ValueError(f'expected mono 16kHz: {sr} {audio.shape}')
        common=dict(language='en',temperature=0.0,beam_size=1,condition_on_previous_text=True,fp16=a.device!='cpu')
        result={}
        for method,fun in [('baseline',whisper.transcribe),('cd',whisper_cd.transcribe)]:
            torch.manual_seed(42)
            start=time.perf_counter()
            out=fun(model,audio,**common)
            result[method]={'text':out['text'],'seconds':time.perf_counter()-start}
        rows.append(dict(row_idx=entry['row_idx'],audio_id=row['audio_id'],meeting_id=row['meeting_id'],speaker_id=row['speaker_id'],duration=len(audio)/sr,reference=row['text'],audio_sha256=hashlib.sha256(raw).hexdigest(),**result))
        print(f"[{len(rows)}/{len(selected)}] {row['audio_id']} baseline={result['baseline']['seconds']:.1f}s cd={result['cd']['seconds']:.1f}s",flush=True)
        save(a,rows,complete=False)
    save(a,rows,complete=True)

def save(args, rows, complete):
    refs=[r['reference'] for r in rows]
    summary={k:{'wer':corpus_wer(refs,[r[k]['text'] for r in rows],normalize),'total_seconds':sum(r[k]['seconds'] for r in rows)} for k in ('baseline','cd')}
    output=dict(status='complete' if complete else 'partial',scope='utterance-level smoke; not long-form or representative',dataset=DATASET,revision=REVISION,config='ihm',split='test',selection='first 100 dataset-server rows, first N with 7–20 seconds, nonempty text',model=args.model,device=args.device,samples=len(rows),audio_seconds=sum(r['duration'] for r in rows),normalizer='whisper_cd.evaluation.normalize',options={'language':'en','temperature':0.0,'beam_size':1,'context':True,'alpha':1.0,'tau':1.0,'snr_db':10,'shift_seconds':7,'seed':42},summary=summary,rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(output,indent=2,ensure_ascii=False));tmp.replace(args.output)
if __name__=='__main__': main()
