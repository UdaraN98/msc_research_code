"""DeviceBatches must be a drop-in for the shuffling DataLoader (CUDA training)."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from m5_baselines.models import ssm_base as B
from m5_baselines.models.mlp_global import MLPGlobalModel


def _gen(seed=7):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize('n,bs', [(1000, 256), (512, 256), (5, 8), (257, 256)])
def test_same_batches_as_the_dataloader_over_epochs(n, bs):
    x, y = torch.randn(n, 3), torch.arange(n)
    a = DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=True, generator=_gen())
    b = B.DeviceBatches([x, y], bs, _gen(), torch.device('cpu'))
    assert len(a) == len(b)
    for _ in range(4):
        ea, eb = list(a), list(b)
        assert len(ea) == len(eb) == len(b)
        for p, q in zip(ea, eb):
            assert all(torch.equal(u, v) for u, v in zip(p, q))


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match='differ in length'):
        B.DeviceBatches([torch.zeros(3), torch.zeros(4)], 2, _gen(), torch.device('cpu'))


def test_fit_gives_identical_weights_and_forecasts(monkeypatch):
    """End to end: the whole training run is bit-identical on one device."""
    days = pd.date_range('2015-01-05', periods=300, freq='D')
    rng = np.random.default_rng(0)
    f = pd.concat([pd.DataFrame({'id': i, 'date': days,
                                 'sales': rng.poisson(3 + (days.dayofweek > 4) * 4)})
                   for i in ('a', 'b', 'c')], ignore_index=True)
    tr, te = f[f['date'] < days[272]], f[f['date'] >= days[272]]
    cfg = {'forecast': {'horizon': 28}, 'train': {'stride': 5},
           'future_covariates': {'enabled': True, 'builder': 'weekday'},
           'models': {'mlp_global': {'epochs': 3, 'batch_size': 16}}}

    def run(device_batches):
        B.set_seed(3)
        m = MLPGlobalModel(cfg)
        m.device = torch.device('cpu')
        if device_batches:
            monkeypatch.setattr(B, 'TensorDataset', lambda *t: t)
            monkeypatch.setattr(B, 'DataLoader', lambda ds, batch_size, shuffle, drop_last,
                                generator: B.DeviceBatches(ds, batch_size, generator, m.device))
        m.fit(tr)
        return m.predict(te)

    pd.testing.assert_frame_equal(run(False), run(True), check_exact=True)
