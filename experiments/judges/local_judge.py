"""Blind hairstyle comparisons through a loopback-only llama.cpp vision server."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import random
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

from PIL import Image, ImageOps

RUBRIC = ("Compare only the visible hairstyle in the reference photo with the avatar hairstyles. "
          "Consider length on top and sides, outline, hairline, part, direction, curl, and braids. "
          "Ignore hair color, facial features, skin tone, clothing, drawing style and background. ")
PREFERENCE = RUBRIC + ("Which option better matches the hairstyle? Answer A or B. "
                       "Answer T if equally good or you cannot tell. Return JSON with a single choice field.")
MATCHING = RUBRIC + "Which option best matches the hairstyle? Return JSON with choice A, B, C or D."


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def picture(path):
    with Image.open(path) as image:
        rgba = ImageOps.exif_transpose(image).convert('RGBA')
        bg = Image.new('RGBA', rgba.size, 'white')
        thumb = ImageOps.pad(Image.alpha_composite(bg, rgba).convert('RGB'), (256, 256), color='white')
    data = io.BytesIO()
    thumb.save(data, format='PNG')
    url = 'data:image/png;base64,' + base64.b64encode(data.getvalue()).decode()
    return {'type': 'image_url', 'image_url': {'url': url}}


def ask(port, model, photo, options):
    pair = len(options) == 2
    allowed = 'ABT' if pair else 'ABCD'
    content = [{'type': 'text', 'text': 'Reference photo'}, photo]
    for name, image in zip(allowed, options):
        content.extend([{'type': 'text', 'text': 'Option ' + name}, image])
    content.append({'type': 'text', 'text': PREFERENCE if pair else MATCHING})
    schema = dict(type='object', properties={'choice': dict(type='string', enum=list(allowed))},
                  required=['choice'], additionalProperties=False)
    body = dict(model=model, messages=[dict(role='user', content=content)], temperature=0,
                seed=42, max_tokens=48, response_format=dict(
                    type='json_schema', json_schema=dict(name='vote', strict=True, schema=schema)))
    request = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=180) as response:
        result = json.load(response)
    answer = json.loads(result['choices'][0]['message']['content'])['choice']
    if result['model'] != model or len(answer) != 1 or answer not in allowed:
        raise ValueError('Unexpected model or invalid answer')
    return answer


def preference(forward, reverse):
    choice = {'A': 'tag', 'B': 'direct', 'T': 'tie'}[forward]
    swapped = {'B': 'tag', 'A': 'direct', 'T': 'tie'}[reverse]
    return choice if choice == swapped else 'inconsistent'


def trial(index, row, assets, args):
    tag, direct = row['tag'], row['direct']
    photo = picture(row['image'])
    a, b = picture(assets[tag]), picture(assets[direct])
    def vote(*images):
        return ask(args.port, args.model, photo, images)
    record = dict(index=index, preference='identical')
    if tag != direct:
        f, r = vote(a, b), vote(b, a)
        record.update(forward=f, reverse=r, preference=preference(f, r))
    # Share the target position and three distractors between the two methods.
    rng = random.Random(42 + index)
    pool = sorted(set(assets) - {tag, direct})
    others = [picture(assets[k]) for k in rng.sample(pool, 3)]
    position = index % 4
    def match(image):
        return vote(*others[:position], image, *others[position:])
    first = match(a)
    record.update(target='ABCD'[position], tag=first, direct=first if tag == direct else match(b))
    return record


def aggregate(records):
    out = dict(n=len(records), preference=dict(Counter(r['preference'] for r in records)))
    for name in ('tag', 'direct'):
        out[name + '_correct'] = sum(r[name] == r['target'] for r in records)
        out[name + '_positions'] = dict(Counter(r[name] for r in records))
    out['paired_matching'] = dict(Counter(
        ('both' if r['direct'] == r['target'] else 'tag_only') if r['tag'] == r['target']
        else ('direct_only' if r['direct'] == r['target'] else 'neither') for r in records))
    out['order_counts'] = dict(Counter(r['forward'] + r['reverse'] for r in records
                                       if r['preference'] != 'identical'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs', type=Path)
    p.add_argument('gallery', type=Path)
    p.add_argument('--port', type=int, default=39251)
    p.add_argument('--model', default='muse-glimmer-1.5-30b')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--start', type=int, default=0, help='Skip this many rows after shuffling')
    p.add_argument('--limit', type=int, help='Number of rows to process from the start offset')
    args = p.parse_args()
    with args.pairs.open() as f:
        rows = list(csv.DictReader(f))
    random.Random(42).shuffle(rows)
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        p.error('Expected a nonnegative start and positive limit')
    rows = rows[args.start:][:args.limit]
    assets = {}
    for path in args.gallery.glob('*/*'):
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            key = path.parent.name + '/' + path.stem
            if key in assets:
                raise ValueError(f'Duplicate key {key}')
            assets[key] = path
    if not rows or len(assets) < 5 or any(r[k] not in assets for r in rows for k in ('tag','direct')):
        raise ValueError('Check pairs and gallery coverage')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    records = []
    with args.out.open('x') as f, ThreadPoolExecutor(args.workers) as pool:
        for result in pool.map(lambda item: trial(*item, assets, args), enumerate(rows, start=args.start)):
            records.append(result)
            print(json.dumps(result), file=f, flush=True)
            if len(records) % 20 == 0:
                print(len(records), flush=True)
    print(json.dumps(aggregate(records)))


if __name__ == '__main__':
    main()
