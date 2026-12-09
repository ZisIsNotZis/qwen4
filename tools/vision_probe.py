#!/usr/bin/env python3
"""Serial vision probe: distinct fresh images, then exact-byte replay in new chats."""
import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument('port', type=int)
p.add_argument('count', type=int)
p.add_argument('output', type=Path)
p.add_argument('--model', default='default')
p.add_argument('--offset', type=int, default=0)
p.add_argument('--agent', action='store_true', help='three turns: long history + image, reuse, then append fresh image')
a = p.parse_args()
if a.agent:
    history = json.loads((Path(__file__).resolve().parents[1] / 'ninfer-all/prompts.json').read_text())['prompts']
    conversations = [[] for _ in range(a.count)]
else:
    conversations = None
base = f'http://127.0.0.1:{a.port}'

def image_content(i):
    image = Image.new('RGB', (768, 768), ((23*i+130)%256, (113*i+10)%256, (83*i+70)%256))
    ImageDraw.Draw(image).rectangle((100, 100, 390, 520), fill='white')
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    raw = buf.getvalue()
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+base64.b64encode(raw).decode()}}, hashlib.sha256(raw).hexdigest()


def request(k):
    image, digest = image_content(a.offset+k+(a.count if phase == 'append_image' else 0))
    question = {'type': 'text', 'text': 'Describe the rectangle and background colors in one short sentence.'}
    messages = conversations[k] if a.agent else []
    if phase == 'seed':
        content = [{'type': 'text', 'text': history[k]['text']}, image, question]
    elif phase == 'reuse':
        content = 'Repeat your previous description in one short sentence. Do not use tools.'
    else:
        content = [image, question]
    messages.append({'role': 'user', 'content': content})
    body = {'model': a.model, 'temperature': 0, 'max_tokens': 64, 'messages': messages}
    start = time.monotonic()
    try:
        req = urllib.request.Request(base+'/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json', **({'x-session-id': f'vision-agent-{k}'} if a.agent else {})})
        with urllib.request.urlopen(req, timeout=180) as r:
            result = json.load(r)
    except Exception as exc:
        result = {'error': str(exc), 'body': exc.read().decode(errors='replace') if hasattr(exc, 'read') else ''}
    if a.agent and 'choices' in result:
        messages.append({'role': 'assistant', 'content': result['choices'][0]['message']['content'] or ''})
    return {'new_image_sha256': None if phase == 'reuse' else digest, 'elapsed': time.monotonic()-start, 'result': result}

rows = []
with concurrent.futures.ThreadPoolExecutor(a.count) as pool:
    for phase in (('seed', 'reuse', 'append_image') if a.agent else ('distinct', 'replay')):
        start = time.monotonic()
        reqs = list(pool.map(request, range(a.count)))
        rows.append({'phase': phase, 'wall': time.monotonic()-start, 'requests': reqs})
        a.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+'\n')
        if any('error' in r['result'] for r in reqs):
            raise SystemExit(1)
