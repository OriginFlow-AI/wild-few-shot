"""Explicit Task103 paired labels: native clocks, masks, no label LUT or filtering."""
from collections import OrderedDict, defaultdict
from pathlib import Path
import hashlib, json
import numpy as np

NATIVE_OFFSETS = 470 + 40 * np.arange(89, dtype=np.int64)
DENSE_OFFSETS = np.arange(428, 4000, dtype=np.int64)

def offsets(grid):
    if grid == 'native89': return NATIVE_OFFSETS
    if grid == 'dense3572': return DENSE_OFFSETS
    raise ValueError('Unknown target grid: ' + grid)

def interpolate(t, values, valid, query, max_gap_ns=40_000_000):
    t = np.asarray(t, np.int64); query = np.asarray(query, np.int64)
    if len(t) < 2 or np.any(np.diff(t) <= 0): raise ValueError('Invalid native force clock')
    h = np.searchsorted(t, query).clip(0, len(t)-1)
    l = np.where(t[h] == query, h, np.maximum(0, h-1))
    gap = t[h] - t[l]
    use = valid[l] & valid[h] & ((query >= t[0]) & (query <= t[-1]) & (gap <= max_gap_ns))[:, None]
    safe = np.where(valid & np.isfinite(values), values, 0)
    a = np.divide(query-t[l], gap, out=np.zeros(len(query), np.float64), where=gap > 0)
    y = safe[l]*(1-a[:, None]) + safe[h]*a[:, None]
    use &= np.isfinite(y)
    return np.where(use, y, 0).astype(np.float32), use

class Reader:
    def __init__(self, arm, grid='native89', max_bytes=512 << 20, allow_test=False, max_records=8):
        if arm not in ('raw', 'calibrated'): raise ValueError('Explicit Task103 label arm required')
        self.arm, self.grid, self.max_bytes, self.allow_test = arm, grid, max_bytes, allow_test
        self.cache = OrderedDict(); self.bytes = 0
        if max_records<1:raise ValueError('Positive mapped-record limit required')
        self.max_records=max_records

    @staticmethod
    def release(data):
        for array in data[:2]:
            mapping=getattr(array,'_mmap',None)
            if mapping is not None:mapping.close()

    def close(self):
        for data in self.cache.values():self.release(data)
        self.cache.clear();self.bytes=0

    def __del__(self):
        try:self.close()
        except Exception:pass

    def window(self, row, start):
        if row['split'] == 'test' and not self.allow_test:
            raise PermissionError('Model Test waveforms closed')
        if row['split'] not in ('train', 'val', 'test'): raise ValueError('Unknown split')
        key = row['id']
        if key not in self.cache:
            for name, binding in row.get('stat_bindings', {}).items():
                s = Path(row[name]).stat()
                if [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns] != binding:
                    raise ValueError('Task103 source identity changed: ' + row[name])
            e = np.load(row['emg'], mmap_mode='r', allow_pickle=False)
            ev = np.load(row['emg_valid'], mmap_mode='r', allow_pickle=False)
            side = row['side']
            with np.load(row['labels'], allow_pickle=False) as z:
                t = z[side+'_t']; v = z[side+'_valid'].astype(bool)
                raw, cal = z[side+'_raw_N'], z[side+'_calibrated_N']
            if raw.shape != cal.shape or raw.shape != v.shape or raw.shape != (len(t), 5):
                raise ValueError('Paired label shape mismatch')
            if not np.isfinite(raw[v]).all() or not np.isfinite(cal[v]).all():
                raise ValueError('Nonfinite force at a declared valid paired point')
            f = raw if self.arm == 'raw' else cal
            data = (e, ev, t, f, v); nb = sum(a.nbytes for a in data)
            self.cache[key] = data; self.bytes += nb
            while (self.bytes > self.max_bytes or len(self.cache)>self.max_records) and len(self.cache) > 1:
                _, old = self.cache.popitem(last=False); self.bytes -= sum(a.nbytes for a in old);self.release(old)
        self.cache.move_to_end(key); e, ev, t, f, v = self.cache[key]
        if start < 0 or start+4000 > len(e) or not ev[start:start+4000].all():
            raise ValueError('Window crosses an EMG gap or filter warmup')
        x = np.array(e[start:start+4000], dtype=np.float32, copy=True)
        if x.shape != (4000, 16) or not np.isfinite(x).all(): raise ValueError('Invalid EMG window')
        q = int(row['start_ns']) + (int(start)+offsets(self.grid))*500_000
        y, valid = interpolate(t, f, v, q)
        if not valid.any(): raise ValueError('Window has no common valid force target')
        return x, y, valid

class Index:
    """Frozen cache starts; stage/person/hand-balanced replacement sampling."""
    def __init__(self, rows, starts):
        self.rows, self.starts = rows, starts
        self.segments = [[(int(s), int(s)+4000) for s in values] for values in starts]
        self.groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for i, row in enumerate(rows):
            if not len(starts[i]): raise ValueError('No eligible window for ' + row['id'])
            self.groups[row['stage']][row['subject']][row['side']].append(i)
        self.stages = sorted(self.groups)

    def sample(self, epoch, global_index, seed=42):
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, global_index//16, 0xE90C]))
        stage = self.stages[int(rng.integers(len(self.stages)))]; people = self.groups[stage]
        person = sorted(people)[int(rng.integers(len(people)))]; hands = people[person]
        hand = sorted(hands)[int(rng.integers(len(hands)))]; ids = hands[hand]
        weights = np.asarray([len(self.starts[i]) for i in ids], np.float64)
        i = int(rng.choice(ids, p=weights/weights.sum()))
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, global_index, 0xB47C]))
        return i, int(self.starts[i][int(rng.integers(len(self.starts[i])))])

    def fixed_windows(self):
        for i, starts in enumerate(self.starts):
            # The final cached tail may overlap the preceding fixed window.
            # Validation uses nonoverlapping windows to avoid duplicate weighting.
            end = -1
            for start in starts:
                if start >= end:
                    yield i, int(start); end = int(start)+4000

class Batcher:
    def __init__(self, root, role, norm, workers=8):
        from io_local import read
        if role not in ('train', 'val'): raise PermissionError('Test closed')
        self.root, self.role, self.norm = Path(root), role, norm
        self.config = read(self.root/'data/TASK103.json')
        self.rows = read(self.root/'data/FULL_SPLIT.json.gz')['splits'][role]
        starts = np.load(self.root/'data'/('starts_'+role+'.npz'), allow_pickle=False)
        self.index = Index(self.rows, [starts[str(i)] for i in range(len(self.rows))]); starts.close()
        from concurrent.futures import ThreadPoolExecutor
        import threading
        self.pool = ThreadPoolExecutor(max_workers=workers); self.local = threading.local()
        self.readers=[];self.reader_lock=threading.Lock()

    def _one(self, spec, epoch, augment):
        i, start, identity = spec; row = self.rows[i]
        if not hasattr(self.local, 'reader'):
            self.local.reader = Reader(self.config['arm'], self.config['target_grid'])
            with self.reader_lock:self.readers.append(self.local.reader)
        e, y, valid = self.local.reader.window(row, start)
        e = (e-self.norm['emg_mean'])/self.norm['emg_std']
        if augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], epoch, identity, 0xB47C]))
            e *= rng.uniform(.8, 1.25, (1, 16)).astype(np.float32)
            if rng.random() < .05: e[:, int(rng.integers(16))] = 0
            e += rng.normal(0, .02, e.shape).astype(np.float32)
        return e.T.copy(), y.T.copy(), valid.T.copy(), row, start

    def prepare(self, specs, epoch=0, augment=False):
        result = list(self.pool.map(lambda q: self._one(q, epoch, augment), specs))
        return dict(emg=np.stack([v[0] for v in result]), raw=np.stack([v[1] for v in result]), valid=np.stack([v[2] for v in result]),
                    subjects=[v[3]['subject'] for v in result], stages=[v[3]['stage'] for v in result], ids=[v[3]['id'] for v in result], starts=[v[4] for v in result])

    def train(self, epoch, first, n):
        return self.prepare([(*self.index.sample(epoch, k, self.config['seed']), k) for k in range(first, first+n)], epoch, True)

    def close(self):
        self.pool.shutdown(wait=True)
        for reader in self.readers:reader.close()
        self.readers.clear()
