#!/usr/bin/env python3
"""Phase IV multi-round / overload runner: one temporary server, N tasks, C rounds, optional follow-ups."""
import argparse, json, subprocess, time, statistics, hashlib, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

ap=argparse.ArgumentParser()
ap.add_argument('--pack',type=Path,required=True)
ap.add_argument('--flags',default='')
ap.add_argument('--workload',type=Path,required=True)
ap.add_argument('--family',required=True)
ap.add_argument('--label',required=True)
ap.add_argument('--tasks',type=int,default=0)
ap.add_argument('--tasks-per-family',type=int,default=8)
ap.add_argument('--concurrency',default='8',help='client HTTP threads per wave (comma-separated for single-round sweep)')
ap.add_argument('--conc-counts',default='',help='single-round per-concurrency task counts, e.g. 1=2,8=8')
ap.add_argument('--rounds',type=int,default=1)
ap.add_argument('--max-tokens',type=int,default=None)
ap.add_argument('--temperature',type=float,default=1.0)
ap.add_argument('--top-p',type=float,default=None)
ap.add_argument('--top-k',type=int,default=None)
ap.add_argument('--seed',type=int,default=None)
ap.add_argument('--thinking',choices=['off','on','default'],default='off')
ap.add_argument('--reasoning-effort',default=None)
ap.add_argument('--reasoning-budget',type=int,default=None)
ap.add_argument('--followup',action='store_true',help='append previous assistant content + fixed user follow-up for later rounds')
ap.add_argument('--clear-before',action='store_true')
ap.add_argument('--port',type=int,default=8082)
ap.add_argument('--out',type=Path,default=Path(r'D:\basalt\p2\results'))
ap.add_argument('--model',default=None)
ap.add_argument('--timeout',type=float,default=1800)
ap.add_argument('--wait-free-gb',type=float,default=0.0)
a=ap.parse_args()
CONCS=[int(x) for x in str(a.concurrency).split(',') if x]
CONC_COUNTS={}
for part in str(a.conc_counts).split(','):
    if '=' in part:
        k,v=part.split('=',1); CONC_COUNTS[int(k)]=int(v)
ROOT=Path(r'D:\basalt')
opener=build_opener(ProxyHandler({}))
def req(path,body=None,timeout=120):
    data=json.dumps(body).encode() if body is not None else None
    r=Request(f'http://127.0.0.1:{a.port}{path}',data,{'Content-Type':'application/json'})
    with opener.open(r,timeout=timeout) as resp:
        return json.load(resp)
def chat(messages,max_tokens,session,task_id,fam):
    body={'messages':messages,'max_tokens':max_tokens,'temperature':a.temperature}
    if a.thinking=='on': body['enable_thinking']=True
    elif a.thinking=='off': body['enable_thinking']=False
    if a.reasoning_effort is not None: body['reasoning_effort']=a.reasoning_effort
    if a.reasoning_budget is not None: body['reasoning_budget_tokens']=a.reasoning_budget
    if a.top_p is not None: body['top_p']=a.top_p
    if a.top_k is not None: body['top_k']=a.top_k
    if a.seed is not None: body['seed']=a.seed
    if a.model: body['model']=a.model
    if session: body['session_id']=session
    t0=time.monotonic()
    try:
        r=req('/v1/chat/completions',body,timeout=a.timeout)
        wall=time.monotonic()-t0
        t=r.get('timings') or {}; u=r.get('usage') or {}
        ch=r['choices'][0]; msg=ch.get('message') or {}
        return {'ok':True,'id':task_id,'family':fam,'wall':wall,'prompt_n':t.get('prompt_n',u.get('prompt_tokens',0)),
                'cached_n':t.get('cache_n',0),'prompt_ms':t.get('prompt_ms',0.0),
                'decode_ms':t.get('predicted_ms',t.get('decode_ms',0.0)),
                'decode_tps':t.get('predicted_per_second',0.0),'gen_n':t.get('predicted_n',u.get('completion_tokens',0)),
                'reasoning_n':int((u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0),
                'draft_n':int(t.get('draft_n') or 0),'draft_accepted':int(t.get('draft_n_accepted') or 0),
                'finish':ch.get('finish_reason'),'content':(msg.get('content') or ''),
                'reasoning_chars':len(msg.get('reasoning_content') or ''),'tool_calls':len(msg.get('tool_calls') or [])}
    except Exception as e:
        wall=time.monotonic()-t0
        detail=''
        if isinstance(e,HTTPError):
            detail=e.read(1000).decode(errors='replace')
        return {'ok':False,'id':task_id,'family':fam,'wall':wall,'error':str(e),'detail':detail}
def med(rows,k):
    v=sorted(float(x.get(k) or 0) for x in rows if x.get('ok'))
    return statistics.median(v) if v else 0.0
def summarize(rows,wall,metrics):
    ok=[x for x in rows if x.get('ok')]; err=[x for x in rows if not x.get('ok')]
    gen=sum(x['gen_n'] for x in ok); offered=sum(x['draft_n'] for x in ok); acc=sum(x['draft_accepted'] for x in ok)
    return {'ok':len(ok),'errors':len(err),'wall':wall,'agg_gen_tps':gen/wall if wall else 0,'gen_tokens':gen,
            'reasoning_tokens':sum(x['reasoning_n'] for x in ok),'answer_tokens':sum(x['gen_n']-x['reasoning_n'] for x in ok),
            'prompt_tokens':sum(x['prompt_n'] for x in ok),'cached_tokens':sum(x['cached_n'] for x in ok),
            'cache_hit_rate':sum(x['cached_n'] for x in ok)/max(1,sum(x['prompt_n'] for x in ok)+sum(x['cached_n'] for x in ok)),
            'ttft_med_ms':med(ok,'prompt_ms'),'decode_tps_med':med(ok,'decode_tps'),
            'client_wall_med':med(ok,'wall'),'client_wall_p95':sorted(x['wall'] for x in ok)[int(0.95*(len(ok)-1))] if ok else 0,
            'queue_wait_med_ms':statistics.median([max(0.0,x['wall']-(x['prompt_ms']+(x.get('decode_ms') or 0))/1000.0) for x in ok]) if ok else 0,
            'drafts_offered':offered,'drafts_accepted':acc,'accept_rate':acc/offered if offered else None,
            'tool_calls':sum(x['tool_calls'] for x in ok),
            'conversation':(metrics or {}).get('conversation'),
            'error_samples':[{'id':x['id'],'error':x.get('error'),'detail':x.get('detail','')[:300]} for x in err[:5]],
            'rows':[{k:v for k,v in x.items() if k not in ('content',)} for x in rows]}
outdir=a.out/a.label; outdir.mkdir(parents=True,exist_ok=True); log_path=outdir/'server.log'
wl=json.loads(a.workload.read_text(encoding='utf-8'))
ts=[t for t in wl['tasks'] if t.get('family')==a.family]
if a.tasks: ts=ts[:a.tasks]
else: ts=ts[:a.tasks_per_family]
if not ts: raise SystemExit('no tasks')
flags=a.flags.split()+['--host','127.0.0.1','--port',str(a.port)]
res={'label':a.label,'pack':str(a.pack),'flags':flags,'workload':str(a.workload),
     'workload_sha256':hashlib.sha256(a.workload.read_bytes()).hexdigest(),'family':a.family,'task_ids':[t['id'] for t in ts],
     'rounds':a.rounds,'concurrencies':CONCS,'conc_counts':CONC_COUNTS,'sampling':{'temperature':a.temperature,'top_p':a.top_p,'top_k':a.top_k,'seed':a.seed,'thinking':a.thinking,'reasoning_effort':a.reasoning_effort,'reasoning_budget':a.reasoning_budget},'waves':[]}
if a.wait_free_gb>0:
    t0=time.monotonic()
    while time.monotonic()-t0<300:
        try:
            m=req('/metrics',timeout=2)
        except Exception:
            pass
        time.sleep(2)
t_boot=time.monotonic()
with log_path.open('wb') as log:
    p=subprocess.Popen([str(ROOT/'bin'/'basalt.exe'),'serve',str(a.pack),'--python',str(ROOT/'runtime'/'python.exe'),*flags],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    try:
        deadline=time.monotonic()+1800
        while True:
            if p.poll() is not None: raise RuntimeError('server exited; see '+str(log_path))
            try:
                if req('/health',timeout=2).get('loaded'): break
            except Exception: pass
            if time.monotonic()>deadline: raise RuntimeError('boot timeout')
            time.sleep(2)
        res['boot_s']=time.monotonic()-t_boot
        res['status_after_load']=req('/v1/status',timeout=30)
        for i in range(3):
            chat([{'role':'user','content':f'Warm-up {i}. Reply with one short sentence.'}],16,None,f'warm{i}','warm')
        if a.clear_before:
            try: req('/v1/cache/clear',{},timeout=60)
            except Exception as e: print('cache clear failed',e,flush=True)
        histories={t['id']:[dict(m) for m in t['messages']] for t in ts}
        prior={}
        def run_wave(wave_tasks,conc,rnd):
            mb=req('/metrics',timeout=30)
            t0=time.monotonic()
            def one(t):
                msgs=[dict(m) for m in histories[t['id']]]
                if a.followup and rnd>0:
                    ans=(prior.get(t['id']) or '').strip() or 'OK.'
                    msgs.append({'role':'assistant','content':ans})
                    msgs.append({'role':'user','content':'Continue with the next step and state the final recommendation.'})
                mt=a.max_tokens or t.get('max_tokens',512)
                sess=f"{a.label}-{a.family}-{t.get('session_key') or t['id']}"
                row=chat(msgs,mt,sess,t['id'],a.family)
                if row.get('ok') and a.followup:
                    prior[t['id']]=row.get('content','')
                return row
            with ThreadPoolExecutor(max_workers=min(conc,len(wave_tasks))) as ex:
                rows=list(ex.map(one,wave_tasks))
            wall=time.monotonic()-t0
            ma=req('/metrics',timeout=30)
            sm=summarize(rows,wall,ma); sm['round']=rnd; sm['concurrency']=conc; sm['wave_index']=len(res['waves'])
            sm['task_ids']=[t['id'] for t in wave_tasks]
            res['waves'].append(sm)
            (outdir/'result.json').write_text(json.dumps(res,indent=1),encoding='utf-8')
            print(json.dumps({k:sm[k] for k in ['wave_index','round','concurrency','ok','errors','wall','agg_gen_tps','prompt_tokens','cached_tokens','cache_hit_rate','ttft_med_ms','decode_tps_med','reasoning_tokens','accept_rate','queue_wait_med_ms']}),flush=True)
        if a.rounds==1 and len(CONCS)>1:
            cursor=0
            for conc in CONCS:
                cnt=CONC_COUNTS.get(conc,a.tasks_per_family if not a.tasks else len(ts))
                wtasks=ts[cursor:cursor+cnt]; cursor+=cnt
                if wtasks: run_wave(wtasks,conc,0)
        elif a.rounds==1 and CONC_COUNTS:
            for conc in CONCS:
                cnt=CONC_COUNTS.get(conc,len(ts))
                wtasks=ts[:cnt]
                if wtasks: run_wave(wtasks,conc,0)
        else:
            conc=CONCS[0]
            for rnd in range(a.rounds):
                run_wave(ts,conc,rnd)
        res['final_health']=req('/health',timeout=10)
        res['final_metrics_conversation']=(req('/metrics',timeout=30) or {}).get('conversation')
    finally:
        try:
            if p.poll() is None:
                subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,timeout=30); p.wait(timeout=30)
        except Exception: pass
        lines=[]
        try: lines=[ln.strip() for ln in log_path.read_text(encoding='utf-8',errors='replace').splitlines() if ln.strip()]
        except OSError: pass
        res['startup_lines']=[x for x in lines if any(k in x for k in ['loaded','kv ','slots','expert','RAM floor','swap:','drafter','error'])][:80]
        res['cache_lines']=[x for x in lines if 'cache' in x.lower() or 'parking' in x.lower()][-120:]
        res['done_lines']=[x for x in lines if ' done ' in x][-200:]
        (outdir/'result.json').write_text(json.dumps(res,indent=1),encoding='utf-8')
        print('WROTE',outdir/'result.json',flush=True)
