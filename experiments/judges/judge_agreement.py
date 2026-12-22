"""Compare paired local judge logs without exposing image paths or item IDs."""
import argparse
import json
from pathlib import Path

from experiments.judges.local_judge import aggregate, preference


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or [r['index'] for r in rows] != list(range(len(rows))):
        raise ValueError('Expected consecutive indices starting at zero')
    for i, r in enumerate(rows):
        if r['target'] != 'ABCD'[i % 4] or any(r[k] not in list('ABCD') for k in ('tag', 'direct')):
            raise ValueError(f'Invalid matching trial at {i}')
        if r['preference'] == 'identical':
            if r['tag'] != r['direct'] or 'forward' in r or 'reverse' in r:
                raise ValueError(f'Invalid shared trial at {i}')
        elif preference(r['forward'], r['reverse']) != r['preference']:
            raise ValueError(f'Bad preference at {i}')
    return rows


def agreement(left, right):
    if len(left) != len(right):
        raise ValueError('Judge runs have different lengths')
    both_stable = same = opposite = 0
    for a, b in zip(left, right):
        x, y = a['preference'], b['preference']
        if a['index'] != b['index'] or a['target'] != b['target'] or (x == 'identical') != (y == 'identical'):
            raise ValueError('Mismatched trial order or predictions')
        if x in ('tag', 'direct') and y in ('tag', 'direct'):
            both_stable += 1
            same += int(x == y)
            opposite += int(x != y)
    return dict(both_decisive=both_stable, same_winner=same, opposite_winner=opposite,
                both_tag=sum(a['preference'] == b['preference'] == 'tag' for a, b in zip(left, right)),
                both_direct=sum(a['preference'] == b['preference'] == 'direct' for a, b in zip(left, right)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    a, b = read(args.first), read(args.second)
    print(json.dumps(dict(first=aggregate(a), second=aggregate(b), paired=agreement(a, b)), indent=2))
