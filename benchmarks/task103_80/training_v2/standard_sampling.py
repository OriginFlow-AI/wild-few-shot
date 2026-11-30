"""Shuffle every frozen Train window exactly once per epoch, with masked padding."""
import numpy as np
from task103_data import Batcher


class StandardEpochBatcher(Batcher):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        lengths = [len(values) for values in self.index.starts]
        self.ends = np.cumsum(lengths, dtype=np.int64)
        self.window_count = int(self.ends[-1])
        self.epoch = None
        self.order = None

    def identities(self, epoch, first, count):
        if self.epoch != epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.config['seed'], epoch, 0xE90C]))
            self.order = rng.permutation(self.window_count)
            self.epoch = epoch
        return self.order[first:min(first+count, self.window_count)]

    def train(self, epoch, first, n):
        if epoch == 0 or self.role != 'train':
            return super().train(epoch, first, n)
        selected = self.identities(epoch, first, n)
        ids = np.searchsorted(self.ends, selected, side='right')
        begin = np.r_[0, self.ends[:-1]]
        specs = [(int(i), int(self.index.starts[i][flat-begin[i]]), first+j)
                 for j, (i, flat) in enumerate(zip(ids, selected))]
        if specs:
            batch = self.prepare(specs, epoch, True)
        else:
            batch = dict(emg=np.empty((0,16,4000),np.float32),
                         raw=np.empty((0,5,89),np.float32),valid=np.empty((0,5,89),bool),
                         subjects=[],stages=[],ids=[],starts=[])
        missing = n-len(specs)
        for key in ('emg','raw','valid'):
            x = batch[key]
            batch[key] = np.concatenate((x,np.zeros((missing,*x.shape[1:]),dtype=x.dtype)))
        for key,value in (('subjects','__padding__'),('stages','__padding__'),
                          ('ids','__padding__'),('starts',-1)):
            batch[key] += [value]*missing
        batch['real_windows'] = len(specs)
        return batch


def evaluation_due(global_step, epoch_step, epoch_updates, last_evaluated, interval=50):
    return (epoch_step > 0 and global_step != last_evaluated
            and (global_step % interval == 0 or epoch_step == epoch_updates))
