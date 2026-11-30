"""Verify the published baseline and optionally the private frozen server data."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def verify(server_data=False,snapshot=None):
    manifest=json.loads((HERE/'MANIFEST.json').read_text())
    for rel,record in manifest['files'].items():
        path=HERE/rel
        if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:
            raise ValueError('Published file changed: '+rel)
    split=json.loads((HERE/'data/SPLIT80.json').read_text())
    groups={k:set(split[k]) for k in ('train','val','test')}
    assert [len(groups[k]) for k in ('train','val','test')]==[80,8,8]
    assert not (groups['train']&groups['val'] or groups['train']&groups['test'] or groups['val']&groups['test'])
    with gzip.open(HERE/'data/FULL_SPLIT.json.gz','rt') as f:rows=json.load(f)['splits']
    assert all({r['subject'] for r in rows[k]}==groups[k] for k in groups)
    if server_data:
        cfg=json.loads((HERE/'data/TASK103.json').read_text())
        snapshot=Path(snapshot or cfg['snapshot'])
        for relative,key in [('prepared/paired/dataset.json','snapshot_dataset_sha256'),
                             ('prepared/paired/windows.npy','source_windows_sha256')]:
            assert sha(snapshot/relative)==cfg[key],relative
        # Paths and filesystem identities are part of the frozen cache binding.
        # Test metadata is checked above; its waveform files are never opened.
        for role in ('train','val'):
            for row in rows[role]:
                for key,binding in row['stat_bindings'].items():
                    s=Path(row[key]).stat()
                    assert [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]==binding,row[key]
    return dict(status='PASS',files=len(manifest['files']),people={k:len(v) for k,v in groups.items()},
                server_data_checked=server_data,Test_waveform_reads=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server-data',action='store_true')
    p.add_argument('--snapshot',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.server_data,a.snapshot)))
