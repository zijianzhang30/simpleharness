"""Read local receipt counts, including incomplete and failed attempts."""
import json
from pathlib import Path

for folder in sorted(Path(__file__).resolve().parent.glob('L?-??_*')):
    result = folder/'result.json'
    if result.is_file():
        r = json.loads(result.read_bytes())
        print(folder.name, r['evaluation_validity'], r['success'], r['decisions'], r['termination_reason'])
        continue
    items = [json.loads(line) for line in (folder/'turns.jsonl').read_text().splitlines() if line.endswith('}')]
    if not items:
        print(folder.name, 'no observations')
        continue
    cards = [item['observation'] for item in items if 'observation' in item]
    last = cards[-1]
    print(folder.name, 'latest observation', len(cards), 'decisions', last['state']['decisions'],
          'seconds left', last['seconds_left'], 'tracebacks', sum('Traceback' in c['output'] for c in cards))
