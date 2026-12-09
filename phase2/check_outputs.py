#!/usr/bin/env python3
"""Inspect a few saved model responses without exposing API credentials."""
import json
import sys
from pathlib import Path

files=sys.argv[1:] or ['a_phase2.jsonl','b_phase2.jsonl']
for filename in files:
    path=Path(filename)
    if not path.exists():
        print(f'{filename}: file not found')
        continue
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    invalid=sum(bool(r.get('validation_errors')) for r in rows)
    print(f'\n{filename}: {len(rows)} saved, {invalid} format issues')
    for r in rows[:5]:
        obj=r.get('response',{})
        print(r.get('id'), '|',obj.get('action'), '| product:',obj.get('selected_product'),
              '| format:',','.join(r.get('validation_errors',[])) or 'valid')
