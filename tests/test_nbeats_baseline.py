"""N-BEATS baseline config and output coverage (artifacts/audit/BASELINE_AUDIT.md).

The June 2026 run used neuralforecast's default MAE loss (a median forecaster:
~0 on intermittent M5 series, so every aggregate under-shot), read `epochs` as
max_steps, and left out series too short to fit (scored as zero forecasts).
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('neuralforecast')

from m5_baselines.models.nbeats import NBEATSModel, fallback_forecasts  # noqa: E402


def _cfg(**nb):
    return {'forecast': {'horizon': 7}, 'seed': 0, 'models': {'nbeats': nb}}


def test_legacy_epochs_key_is_max_steps_and_defaults_are_unchanged():
    m = NBEATSModel(_cfg(epochs=15))
    assert m.max_steps == 15
    assert (m.loss, m.scaler, m.patience) == ('mae', 'robust', -1)
    assert NBEATSModel(_cfg(epochs=15, max_steps=500)).max_steps == 500


def test_loss_choice_reaches_neuralforecast():
    from neuralforecast.losses.pytorch import MAE, MSE
    for name, cls in (('mae', MAE), ('mse', MSE)):
        m = NBEATSModel(_cfg(loss=name, max_steps=1, accelerator='cpu'))
        nf = m._build_model()
        assert isinstance(nf.models[0].loss, cls)
    with pytest.raises(ValueError):
        NBEATSModel(_cfg(loss='huber'))._build_model()


def test_fallback_forecasts_are_history_means_on_future_dates():
    df = pd.DataFrame({'unique_id': ['a', 'a', 'b'], 'ds': pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-02']),
                       'y': [1.0, 3.0, 4.0]})
    fut = pd.date_range('2020-01-03', periods=3, freq='D')
    out = fallback_forecasts(df, ['a', 'b'], fut)
    assert len(out) == 6
    assert out.groupby('unique_id')['fc'].mean().to_dict() == {'a': 2.0, 'b': 4.0}
    assert set(out['ds']) == set(fut)
    assert fallback_forecasts(df, [], fut).empty


def test_predict_covers_short_series_and_starts_after_val(tmp_path):
    """Tiny CPU fit: every input id gets h forecasts dated right after val."""
    rng = np.random.default_rng(0)
    ds = pd.date_range('2021-01-01', periods=120, freq='D')
    rows = [pd.DataFrame({'unique_id': f's{i}', 'ds': ds, 'y': rng.poisson(3 + i, len(ds)).astype(float)})
            for i in range(3)]
    rows.append(pd.DataFrame({'unique_id': 'new', 'ds': ds[-3:], 'y': [2.0, 0.0, 4.0]}))
    df = pd.concat(rows, ignore_index=True)
    train, val = df[df['ds'] < ds[-7]], df[df['ds'] >= ds[-7]]

    m = NBEATSModel(_cfg(max_steps=2, loss='mse', accelerator='cpu', progress_bar=False,
                         batch_size=4, windows_batch_size=16,
                         default_root_dir=str(tmp_path)))
    m.fit(train, val_df=val)
    pred = m.predict()
    assert set(pred['series_id']) == {'s0', 's1', 's2', 'new'}
    assert pred.groupby('series_id').size().eq(7).all()
    assert pred['date'].min() == ds[-1] + pd.Timedelta(days=1)
    np.testing.assert_allclose(pred.loc[pred['series_id'] == 'new', 'point_forecast'], 2.0)
