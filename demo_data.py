"""Synthetic plumbing fixtures only; not evidence of real-world performance."""
import csv
from pathlib import Path
p=Path('data/demo'); p.mkdir(parents=True,exist_ok=True)
for kind in ('email','url'):
    with (p/f'{kind}.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['text','label'])
        for i in range(100):
            if kind=='email':
                w.writerow([f'Subject: Team notes {i}\n\nMeeting agenda and project minutes for review.',0]); w.writerow([f'Subject: Security simulation {i}\n\nUrgent account suspension notice requesting password verification. Training example.',1])
            else:
                w.writerow([f'https://example.org/docs/{i}',0]); w.writerow([f'http://192.0.2.{i+1}/verify-account?simulation={i}',1])
