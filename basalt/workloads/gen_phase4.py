#!/usr/bin/env python3
"""Generate Phase IV production/reasoning/cache/overload workloads deterministically."""
import argparse, json, random, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import gen_workloads_v2 as g2
import extract_l3 as e3

TOOLS = [
    {"type":"function","function":{"name":"search","description":"Search logs or repository text.","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}},
    {"type":"function","function":{"name":"read_file","description":"Read a file range.","parameters":{"type":"object","properties":{"path":{"type":"string"},"start":{"type":"integer"},"end":{"type":"integer"}},"required":["path"]}}},
    {"type":"function","function":{"name":"create_ticket","description":"Create an issue ticket.","parameters":{"type":"object","properties":{"title":{"type":"string"},"priority":{"type":"string"}},"required":["title"]}}},
    {"type":"function","function":{"name":"run_sql","description":"Run a read-only SQL statement.","parameters":{"type":"object","properties":{"statement":{"type":"string"}},"required":["statement"]}}},
]

def cap_messages(msgs, max_chars):
    total = sum(len(m['content']) for m in msgs)
    if total <= max_chars:
        return msgs
    keep=[]; budget=max_chars
    for m in reversed(msgs):
        if m['role']=='system': continue
        c=len(m['content'])
        if c>budget and keep: break
        keep.append(m); budget-=c
    keep.reverse()
    sysmsgs=[m for m in msgs if m['role']=='system']
    return sysmsgs+keep

def reason_l2(src, out):
    wl=json.loads(Path(src).read_text(encoding='utf-8'))
    tasks=[]
    fam_map={'code':'code_edit','tool':'tool_call','research':'doc_analysis','math':'math'}
    for fam, srcfam in fam_map.items():
        ts=[t for t in wl['tasks'] if t.get('family')==srcfam][:16]
        for i,t in enumerate(ts):
            sysmsg = "You are a careful production agent. Think through the problem before answering. Be concise but complete."
            if fam=='tool':
                sysmsg = "You are a careful production agent. Think through the request, then use the provided tools when one is useful."
                # replace prompt with tool-use wording while keeping nonce/request
                c=t['messages'][-1]['content']
                req=c.split('Request:',1)[-1].strip() if 'Request:' in c else c
                nonce=c.split('Workload nonce:',1)[-1].split('\n',1)[0].strip() if 'Workload nonce:' in c else t['id']
                content=f"Workload nonce: {nonce}\n\nUse the available tools to complete this request. Request: {req}"
                msgs=[{'role':'system','content':sysmsg},{'role':'user','content':content}]
                max_tok=768; tools=TOOLS
            else:
                msgs=[{'role':'system','content':sysmsg}]+[dict(m) for m in t['messages']]
                max_tok=1536; tools=None
            nt={'id':f'rl2_{fam}_{i}','level':'L2-reason','family':fam,'variant':i,
                'context_chars':sum(len(m['content']) for m in msgs),'max_tokens':max_tok,
                'messages':msgs}
            if tools: nt['tools']=tools
            tasks.append(nt)
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'L2-reason','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8')
    print('WROTE',out,len(tasks),hashlib.sha256(raw.encode()).hexdigest()[:16])

def l3prod(sessions, out, split, max_chars=50000):
    tasks=[]
    for si,sp in enumerate(sessions):
        msgs=e3.load_messages(sp)
        user_idx=[i for i,m in enumerate(msgs) if m['role']=='user' and not m['content'].startswith('[tool result]')]
        picks=user_idx[-8:] if len(user_idx)>8 else user_idx
        for j,idx in enumerate(picks):
            chosen=cap_messages(msgs[:idx+1], max_chars)
            tasks.append({'id':f'l3p_{split}_s{si}_t{j}','level':'L3-prod','family':'agent_replay',
                          'variant':idx,'context_chars':sum(len(m['content']) for m in chosen),
                          'max_tokens':1024,'messages':chosen})
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'L3-prod','split':split,'count':len(tasks),'tasks':tasks,
          'note':f'Real Pi session replay; histories capped at {max_chars} chars to stay under 32K tokens'}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8')
    print('WROTE',out,len(tasks),hashlib.sha256(raw.encode()).hexdigest()[:16])

def partial(l3file, out, n=4):
    wl=json.loads(Path(l3file).read_text(encoding='utf-8'))
    tasks=[]
    for t in wl['tasks'][:n]:
        base=dict(t); base['id']=t['id']+'_base'; base['family']='base'; base['session_key']=t['id']; base['max_tokens']=512
        tasks.append(base)
        br=dict(t)
        msgs=[dict(m) for m in t['messages']]
        # replace last user turn; shared prefix = everything before it
        if msgs and msgs[-1]['role']=='user':
            msgs[-1]['content']="Workload branch: ignore the previous final question. Focus on the single highest-risk issue in the history and propose the next concrete step."
        br['id']=t['id']+'_branch'; br['family']='branch'; br['session_key']=t['id']; br['max_tokens']=512; br['messages']=msgs
        tasks.append(br)
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'L3-partial','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8')
    print('WROTE',out,len(tasks))

def long_sessions(out, n, ctx_chars, prefix='ds', max_tokens=32):
    tasks=[]
    for i in range(n):
        pref=g2.filler(random.Random(2026121800+i), ctx_chars)
        text=(f"Workload nonce: {prefix}-{i}-20261218\n\nContext material:\n{pref}\n\n"
              f"Task: identify the highest-risk failure mode in the context above and state one concrete mitigation for case {i}.")
        tasks.append({'id':f'{prefix}_{i}','level':'L1-extreme','family':'long','variant':i,
                      'context_chars':len(pref),'max_tokens':max_tokens,
                      'messages':[{'role':'user','content':text}]})
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'extreme','count':len(tasks),'context_chars':ctx_chars,'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8')
    print('WROTE',out,n,len(raw),hashlib.sha256(raw.encode()).hexdigest()[:16])

def ds_compact(src, out):
    wl=json.loads(Path(src).read_text(encoding='utf-8'))
    by={}
    for t in wl['tasks']: by.setdefault(t['family'],[]).append(t)
    picks=[by['code'][0],by['research'][0],by['code'][1],by['tool'][0],by['research'][1],by['tool'][1],by['math'][0],by['math'][1],by['code'][2],by['research'][2]]
    tasks=[]
    for i,t in enumerate(picks):
        nt=dict(t); nt['id']=f'dsr_{i}_{t["id"]}'; nt['family']='reason'; nt['max_tokens']=1024 if i<2 else 512
        tasks.append(nt)
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'L2-reason-compact','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8'); print('WROTE',out,len(tasks))

def reason_long(src, out):
    wl=json.loads(Path(src).read_text(encoding='utf-8'))
    picks=[]
    for fam in ['code','research','math']:
        picks.extend([t for t in wl['tasks'] if t['family']==fam][:2])
    tasks=[]
    for i,t in enumerate(picks):
        nt=dict(t); nt['id']=f'longr_{i}_{t["id"]}'; nt['family']='long_reason'; nt['max_tokens']=4096
        tasks.append(nt)
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'reason-long','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8'); print('WROTE',out,len(tasks))

def effort_check(out, split='tune'):
    qs = [
      "Compute 17*23 and give the result.",
      "Write a Python function that reverses a string.",
      "Solve x^2 - 5x + 6 = 0.",
      "Explain in three bullets why 0.1 + 0.2 != 0.3 in IEEE-754.",
      "Write one SQL query returning the top 5 customers by revenue from orders(customer_id,total).",
      "Why is prefix caching useful in LLM serving? Answer briefly.",
      "Compare Redis and SQLite for a small session cache.",
      "Give a checklist for safely deploying a disk-backed cache.",
    ]
    tasks=[]
    for i,q in enumerate(qs):
        tasks.append({'id':f'eff_{split}_{i}','level':'effort-check','family':'effort','variant':i,
                      'context_chars':len(q),'max_tokens':4096,
                      'messages':[{'role':'system','content':'You are a helpful production assistant.'},{'role':'user','content':q}]})
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'effort-check','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8'); print('WROTE',out,len(tasks))

def prefill_probe(out):
    tasks=[]
    for i,chars in enumerate([16000,40000,80000,120000]):
        text=(f"Workload nonce: prefill-{i}-20261218\n\nContext material:\n"+g2.filler(random.Random(99000+i),chars)+
              "\n\nState the single highest-risk issue in one sentence.")
        tasks.append({'id':f'pref_{i}','level':'prefill-probe','family':'prefill','variant':i,
                      'context_chars':chars,'max_tokens':8,'messages':[{'role':'user','content':text}]})
    meta={'schema':1,'generator':'gen_phase4.py','version':'1','level':'prefill-probe','count':len(tasks),'tasks':tasks}
    raw=json.dumps(meta,ensure_ascii=False,separators=(',',':'))
    Path(out).write_text(raw,encoding='utf-8'); print('WROTE',out,len(tasks))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--srcdir',type=Path,required=True); ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--sessions-tune',action='append',default=[]); ap.add_argument('--sessions-holdout',action='append',default=[])
    a=ap.parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    reason_l2(a.srcdir/'l2_v2_tune16.json', a.outdir/'reason_l2_tune.json')
    reason_l2(a.srcdir/'l2_v2_holdout16.json', a.outdir/'reason_l2_holdout.json')
    l3prod(a.sessions_tune, a.outdir/'l3prod_tune.json', 'tune')
    l3prod(a.sessions_holdout, a.outdir/'l3prod_holdout.json', 'holdout')
    partial(a.outdir/'l3prod_tune.json', a.outdir/'reason_partial.json')
    long_sessions(a.outdir/'ds_long9k_16.json', 16, 39000, 'ds')
    long_sessions(a.outdir/'ds_long9k_32.json', 32, 39000, 'ds')
    long_sessions(a.outdir/'ds_long9k_100.json', 100, 39000, 'ds')
    reason_long(a.outdir/'reason_l2_tune.json', a.outdir/'reason_long.json')
    effort_check(a.outdir/'reason_effort_check.json')
    prefill_probe(a.outdir/'prefill_probe.json')
    ds_compact(a.outdir/'reason_l2_tune.json', a.outdir/'reason_ds_compact.json')
    long_sessions(a.outdir/'ds_short6k_16.json', 16, 27000, 'ds6k')
    long_sessions(a.outdir/'long1000.json', 1000, 36000, 'x1000', max_tokens=32)
    # DeepSeek smoke workload of 8 independent ~8.7K-token prompts with unique IDs (reuse long_sessions)
    long_sessions(a.outdir/'ds_long9k_8.json', 8, 39000, 'ds')
if __name__=='__main__': main()
