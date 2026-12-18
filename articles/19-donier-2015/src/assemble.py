"""Collect indexed runs for handoff, rebuilding figures only if missing."""
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with open('index.csv', encoding='utf-8', newline='') as f:
    rows=list(csv.DictReader(f))
with tempfile.TemporaryDirectory(dir='.') as tmp:
    out=Path(tmp)/'handoff'
    out.mkdir()
    tables={'comparison':[], 'experiment':[]}
    for row in rows:
        if row['status'] not in {'self_checked','accepted'}:
            continue
        folder=Path(row['path'])
        if row['owner']=='3' and any(not (folder/f'{name}.{ext}').exists()
             for name in ['figure2','stationary'] for ext in ['png','pdf']):
            subprocess.run([sys.executable,'src/plot.py',str(folder)],check=True)
        shutil.copytree(folder,out/row['run_id'])
        for name,records in tables.items():
            src=folder/f'{name}.csv'
            if src.is_file():
                with src.open(encoding='utf-8', newline='') as f:
                    records.extend(dict(item,run_id=row['run_id'],status=row['status']) for item in csv.DictReader(f))
    for name,records in tables.items():
        fields=list(dict.fromkeys(k for record in records for k in record))
        if not fields:
            fields=['scenario','factor','metric','delta','robustness','run_id','status']
        with (out/f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    shutil.copy('index.csv',out)
    for name in ('rate_sweep.csv', 'curvature.csv'):
        shutil.copy(Path('report') / name, out)
    dst=Path('build/handoff')
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(out,dst)
print(dst)
