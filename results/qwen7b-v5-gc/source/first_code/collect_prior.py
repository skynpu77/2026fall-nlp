"""Collect previously used items and their member hashes from the pilot releases."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from core import dump, write_jsonl


def records(item):
    if isinstance(item, list):
        for row in item:
            yield from records(row)
    elif isinstance(item, dict):
        if 'question' in item and 'qid' in item:
            yield {key: item[key] for key in ('qid', 'question', 'source') if key in item}
        elif 'groups' in item:
            yield from records(item['groups'])


def collect(outputs, inputs):
    rows, hashes = {}, {}
    for path in sorted(outputs.glob('b6-*.zip')):
        if path.name in {'b6-code.zip', 'b6-svamp-1h.zip'}:
            continue
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith('/reserve.jsonl') or not name.endswith(('.json', '.jsonl')):
                    continue
                raw = archive.read(name)
                payload = ([json.loads(line) for line in raw.splitlines() if line.strip()]
                           if name.endswith('.jsonl') else json.loads(raw))
                for row in records(payload):
                    rows[row['qid'], row['question']] = row
                    hashes[f'{path.name}/{name}'] = hashlib.sha256(raw).hexdigest()
    with ZipFile(outputs/'b6-two-seed-results.zip') as archive:
        dev = archive.read('runs/cdtrial-replication/benchmark/dev.jsonl')
    assert len(dev.splitlines()) == 96
    (inputs/'dev.jsonl').write_bytes(dev)
    write_jsonl(inputs/'prior.jsonl', list(rows.values()))
    dump(inputs/'prior_members.json', hashes)
    print(f'Found {len(rows)} prior items from {len(hashes)} archive members')


if __name__ == '__main__':
    import sys
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
