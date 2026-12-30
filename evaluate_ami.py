#!/usr/bin/env python3
"""Paired utterance-level AMI IHM/test evaluation via Hugging Face dataset viewer."""
import argparse, hashlib, io, json, os, subprocess, time, urllib.parse, urllib.request
from pathlib import Path
import soundfile as sf
import torch
import whisper
import whisper_cd
from whisper_cd.evaluation import normalize
import jiwer

REV='46f28f2503e2ec48f8867a84eef356c70476beab'
DATASET='edinburghcstr/ami'

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'whisper-cd-ami-eval/1'}), timeout=120) as f:
        return f.read()

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='turbo'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--offset',type=int,default=0); p.add_argument('--limit',type=int,default=0,help='0 = all remaining test rows')
    p.add_argument('--output',type=Path,required=True); p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.offset<0 or a.limit<0 or a.threads<1: p.error('offset/limit must be non-negative; threads must be positive')
    torch.set_num_threads(a.threads)
    sha=json.loads(get('https://huggingface.co/api/datasets/edinburghcstr/ami'))['sha']
    if sha!=REV: raise RuntimeError(f'dataset changed: {sha}; fix a new revision and manifest')
    commit=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parent.parent/'Whisper-CD'),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parent.parent/'Whisper-CD'),'status','--porcelain'],text=True).strip()
    if dirty: raise RuntimeError('Whisper-CD checkout has local changes; use a clean pinned checkout')
    if commit != '1e8a85fb271fb975cdb5019fce2e727df3ce0b6e': raise RuntimeError(f'unexpected Whisper-CD commit: {commit}')
    config=dict(torch_version=torch.__version__,whisper_version=whisper.__version__,gpu_name=torch.cuda.get_device_name(0) if a.device.startswith('cuda') else None,dataset=DATASET,revision=REV,subset='ihm',split='test',selection='dataset viewer row order; retain empty-normalized references',offset=a.offset,limit=a.limit,model=a.model,device=a.device,whisper_cd_commit=commit,normalizer='whisper_cd.evaluation.normalize',language='en',temperature=0.0,beam_size=1,condition_on_previous_text=True,alpha=1.0,tau=1.0,snr_db=10.0,shift_seconds=7.0,seed=42,threads=a.threads)
    data=dict(status='running',scope='individual presegmented utterances; not long-form',config=config,rows=[],skipped=[])
    if a.output.exists():
        data=json.loads(a.output.read_text())
        if data['config']!=config: raise RuntimeError('existing result config differs; choose another output')
    model=whisper.load_model(a.model,device=a.device)
    completed={r['row_idx'] for r in data['rows']} | {r['row_idx'] for r in data['skipped']}
    start=a.offset; stop=a.offset+a.limit if a.limit else None
    while stop is None or start<stop:
        length=min(100,stop-start) if stop is not None else 100
        q=urllib.parse.urlencode(dict(dataset=DATASET,config='ihm',split='test',offset=start,length=length))
        page=json.loads(get('https://datasets-server.huggingface.co/rows?'+q))
        if start>=page['num_rows_total']: break
        if not page['rows']: raise RuntimeError('empty page before end of split')
        for entry in page['rows']:
            idx=entry['row_idx']; row=entry['row']
            if idx in completed: continue
            audio_url=row['audio'][0]['src']
            if f'/{REV}/' not in audio_url: raise RuntimeError('viewer audio revision does not match pinned dataset')
            raw=get(audio_url); audio,sr=sf.read(io.BytesIO(raw),dtype='float32')
            if sr!=16000 or audio.ndim!=1: raise ValueError(f'{row["audio_id"]}: unexpected audio shape or sample rate')
            common=dict(language='en',temperature=0.0,beam_size=1,condition_on_previous_text=True,fp16=a.device!='cpu')
            rec=dict(row_idx=idx,audio_id=row['audio_id'],meeting_id=row['meeting_id'],speaker_id=row['speaker_id'],duration=len(audio)/sr,reference=row['text'],audio_sha256=hashlib.sha256(raw).hexdigest())
            for name,fn in [('baseline',whisper.transcribe),('cd',whisper_cd.transcribe)]:
                torch.manual_seed(42)
                if a.device.startswith('cuda'): torch.cuda.synchronize()
                t=time.perf_counter(); out=fn(model,audio,**common)
                if a.device.startswith('cuda'): torch.cuda.synchronize()
                elapsed=time.perf_counter()-t
                m=jiwer.process_words(normalize(row['text']),normalize(out['text']))
                rec[name]=dict(text=out['text'],seconds=elapsed,substitutions=m.substitutions,deletions=m.deletions,insertions=m.insertions,hits=m.hits)
            data['rows'].append(rec); completed.add(idx)
            summarize(data);save(a.output,data)
            print(f"{len(data['rows'])} row={idx} audio={row['audio_id']}",flush=True)
        start+=len(page['rows'])
    data['status']='complete'; summarize(data);save(a.output,data)

def summarize(data):
    rows=data['rows']; result={}
    for method in ('baseline','cd'):
        sums={k:sum(x[method][k] for x in rows) for k in ('substitutions','deletions','insertions','hits')}
        denom=sums['hits']+sums['substitutions']+sums['deletions']
        result[method]={**sums,'wer':(sums['substitutions']+sums['deletions']+sums['insertions'])/denom if denom else None,'total_seconds':sum(x[method]['seconds'] for x in rows)}
    data['summary']={'scored':len(rows),'skipped':len(data['skipped']),'audio_seconds':sum(r['duration'] for r in rows),**result}

if __name__=='__main__': main()
