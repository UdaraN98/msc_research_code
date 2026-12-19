"""Optional series embedding (review of 19 Dec, concern 4)."""
import torch

from m5_baselines.models.lstm_global import LSTMNet
from m5_baselines.models.mlp_global import MLPNet


def test_off_by_default_keeps_weight_names():
    # Saved MLP / LSTM runs must still load: no new or renamed parameters.
    assert 'body.1.weight' in MLPNet(1, 8, 4, seq_len=6).state_dict()
    assert not any(k.startswith('emb') for k in MLPNet(1, 8, 4, seq_len=6).state_dict())
    assert not any(k.startswith('emb') for k in LSTMNet(1, 8, 1, 4).state_dict())


def test_identity_changes_the_forecast():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 1)
    for net in (MLPNet(1, 8, 4, seq_len=6, n_series=3, emb_dim=5),
                LSTMNet(1, 8, 1, 4, n_series=3, emb_dim=5)):
        a = net(x, series_idx=torch.tensor([0, 0]))
        b = net(x, series_idx=torch.tensor([1, 2]))
        assert a.shape == (2, 4)
        assert not torch.allclose(a, b)          # same context, different series
        assert net(x).shape == (2, 4)            # unknown series: zero vector


def test_model_builds_embedding_from_config():
    from m5_baselines.models.mlp_global import MLPGlobalModel
    cfg = {'models': {'mlp_global': {}}, 'conditioning': {'series_embedding': True, 'emb_dim': 4},
           'forecast': {'horizon': 4}}
    m = MLPGlobalModel(cfg)
    assert m.conditioning_enabled and m.cond_series_emb
    m.series_id_to_idx = {'a': 0, 'b': 1}
    net = m._build_network()
    assert net.emb.num_embeddings == 2 and net.emb.embedding_dim == 4
