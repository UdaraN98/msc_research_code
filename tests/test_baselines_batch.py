"""Batch C: scripts/rerun_baseline.py as a single-model entry point, the
clustered LSTM's device / context options, and scripts/run_baselines_batch.sh."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from m5_baselines.evaluation.metrics import compute_wrmsse
from m5_baselines.evaluation.study_io import origin_frames
from m5_baselines.models.clustered_lstm import SEQ_LEN, ClusteredLSTMModel
from tests import study_fixtures as fx

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / 'scripts' / 'run_baselines_batch.sh'

spec = importlib.util.spec_from_file_location('rerun_baseline',
                                              ROOT / 'scripts' / 'rerun_baseline.py')
RB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RB)


# ── rerun_baseline.py ────────────────────────────────────────────────────────
def test_set_groups_flatten_in_order():
    assert RB._flatten_sets([['a=1', 'b=2'], ['a=3']]) == ['a=1', 'b=2', 'a=3']
    cfg = RB.apply_overrides({}, RB._flatten_sets([['m.x=1', 'm.y=two'], ['m.x=3']]))
    assert cfg == {'m': {'x': 3, 'y': 'two'}}


def test_repeated_set_flags_accumulate():
    """The runner passes per-model --set, then EXTRA may add another --set."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', nargs='*', action='append', default=[])
    a = ap.parse_args(['--set', 'a=1', 'b=2', '--set', 'c=3'])
    assert RB._flatten_sets(a.set) == ['a=1', 'b=2', 'c=3']


@pytest.fixture(scope='module')
def proc(tmp_path_factory):
    """Synthetic store (tests/study_fixtures) with the columns the models read."""
    tmp = tmp_path_factory.mktemp('rb')
    feats = fx.features()
    feats['dept_id'] = 'FOODS_1'
    p = fx.write_proc_dir(tmp / 'proc', feats)
    cfg = yaml.safe_load(open(ROOT / 'configs' / 'default.yaml'))
    cfg['data']['processed_dir'] = str(p)
    (tmp / 'cfg.yaml').write_text(yaml.safe_dump(cfg))
    return {'tmp': tmp, 'proc': p, 'cfg': tmp / 'cfg.yaml', 'feats': feats}


FAST = {
    'lightgbm': ['models.lightgbm.params.n_estimators=20',
                 'models.lightgbm.params.num_threads=1'],
    'clustered_lstm': ['models.clustered_lstm.epochs=1', 'models.clustered_lstm.hidden_size=8',
                       'models.clustered_lstm.num_layers=1'],
    'ets_mint': ['models.ets_mint.reconciliation=mint_wls', 'models.ets_mint.n_jobs=1'],
}


@pytest.mark.parametrize('model', sorted(FAST))
def test_entry_point_writes_scored_run(model, proc, tmp_path):
    out = tmp_path / model / 'O1' / 'seed_7'
    RB.main(['--model', model, '--config', str(proc['cfg']), '--origin', 'O1',
             '--seed', '7', '--out', str(out), '--set', *FAST[model]])
    s = json.loads((out / 'summary.json').read_text())
    for k in ('model', 'origin', 'seed', 'git_sha', 'wrmsse', 'mean_rmsse', 'per_level',
              'runtime_s', 'deterministic', 'test_days', 'overrides'):
        assert k in s, k
    assert (s['model'], s['origin'], s['seed']) == (model, 'O1', 7)
    assert s['deterministic'] is (model == 'ets_mint')
    assert s['overrides'] == FAST[model]
    fc = out / f'{model}_forecasts.csv'
    ps = out / f'{model}_per_series_rmsse.csv'
    for f in (fc, ps):
        m = json.loads((out / (f.name + '.manifest.json')).read_text())
        assert m['seed'] == 7 and m['origin'] == 'O1' and m['variant'] == model
    # summary.json is written last
    assert (out / 'summary.json').stat().st_mtime_ns >= max(
        (out / (f.name + '.manifest.json')).stat().st_mtime_ns for f in (fc, ps))
    # the score is the stride study's: train split (strictly before val) at O1
    fr = origin_frames(proc['feats'], fx.HORIZON, 'O1')
    pred = pd.read_csv(fc, parse_dates=['date'])
    assert set(pred['date']) == set(fr['test_bottom']['date'])
    S, order, levels = fx.hierarchy()
    r = compute_wrmsse(fr['train_bottom'], fr['test_bottom'], pred, S, order, levels)
    assert s['wrmsse'] == pytest.approx(r['wrmsse'], abs=1e-6)
    if model == 'lightgbm':        # feature importance lands in the run dir
        assert (out / 'lgbm_feature_importance.csv').exists()
        assert 'best_iteration' in s


def test_lightgbm_seed_reaches_the_booster(proc, tmp_path):
    outs = {}
    for seed in (1, 2):
        out = tmp_path / f's{seed}'
        RB.main(['--model', 'lightgbm', '--config', str(proc['cfg']), '--origin', 'O2',
                 '--seed', str(seed), '--out', str(out), '--set', *FAST['lightgbm']])
        outs[seed] = pd.read_csv(out / 'lightgbm_forecasts.csv')['point_forecast'].to_numpy()
    # bagging / feature_fraction draw with params['seed'] = config seed
    assert not np.allclose(outs[1], outs[2])


# ── clustered LSTM ───────────────────────────────────────────────────────────
class TestClusteredLSTM:
    def _cfg(self, **lstm):
        return {'forecast': {'horizon': fx.HORIZON},
                'models': {'clustered_lstm': {'epochs': 1, 'hidden_size': 4,
                                              'num_layers': 1, **lstm}}}

    def test_device_defaults_to_historical_choice(self):
        m = ClusteredLSTMModel(self._cfg())
        want = 'cuda' if torch.cuda.is_available() else 'cpu'
        assert m.device.type == want            # never MPS

    def test_device_can_be_forced_to_cpu(self):
        assert ClusteredLSTMModel(self._cfg(device='cpu')).device.type == 'cpu'

    def test_unknown_device_is_loud(self):
        with pytest.raises(ValueError, match='auto\\|cpu\\|cuda'):
            ClusteredLSTMModel(self._cfg(device='mps'))

    def test_context_df_sets_the_network_input(self):
        feats = fx.features()
        feats['dept_id'] = 'FOODS_1'
        from m5_baselines.data.splits import rolling_origin_split
        train, val, test, _ = rolling_origin_split(feats, fx.HORIZON, 'O1')
        m = ClusteredLSTMModel(self._cfg(device='cpu'))
        m.fit(train)
        seen = []

        class Spy(torch.nn.Module):
            def forward(self, x):
                seen.append(x.squeeze(-1).squeeze(0).numpy().copy())
                return torch.zeros(1, fx.HORIZON)

        m.models['FOODS_1'] = Spy()
        sid = fx.BOTTOM[2]
        scale = m.max_sales['FOODS_1'][sid]

        def last(df):
            return (df[df['id'] == sid].sort_values('date')['sales']
                    .to_numpy(np.float32)[-SEQ_LEN:] / scale)

        m.predict(test[test['id'] == sid])                     # default: train only
        np.testing.assert_allclose(seen[-1], last(train), rtol=1e-6)
        ctx = pd.concat([train, val])
        m.predict(test[test['id'] == sid], context_df=ctx)     # ends the day before test
        np.testing.assert_allclose(seen[-1], last(ctx), rtol=1e-6)
        assert not np.allclose(seen[0], seen[1])


# ── runner ───────────────────────────────────────────────────────────────────
STUB = '''
import argparse, json, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--model'); ap.add_argument('--origin'); ap.add_argument('--seed', type=int)
ap.add_argument('--out'); ap.add_argument('--dept')
ap.add_argument('--set', nargs='*', action='append', default=[])
a = ap.parse_args()
sets = [x for g in a.set for x in g]
out = Path(a.out)
sha = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
(out / 'args.json').write_text(json.dumps({'sets': sets, 'dept': a.dept, 'cwd': str(Path.cwd())}))
(out / 'summary.json').write_text(json.dumps({'model': a.model, 'origin': a.origin,
    'seed': a.seed, 'git_sha': sha, 'wrmsse': 0.5, 'runtime_s': 0.1}, indent=2))
'''


@pytest.fixture
def fake_repo(tmp_path):
    """A throwaway git repo holding the runner and a stub rerun_baseline.py."""
    repo = tmp_path / 'repo'
    (repo / 'scripts').mkdir(parents=True)
    (repo / 'data' / 'processed').mkdir(parents=True)
    shutil.copy(RUNNER, repo / 'scripts' / 'run_baselines_batch.sh')
    (repo / 'scripts' / 'rerun_baseline.py').write_text(STUB)
    (repo / 'data' / 'processed' / 'S_matrix.npz').write_text('tracked placeholder')
    (repo / '.gitignore').write_text('*.parquet\n.venv\n.worktrees/\nout/\n')
    (repo / 'data' / 'processed' / 'features.parquet').write_text('x')
    (repo / '.venv' / 'bin').mkdir(parents=True)
    os.symlink(sys.executable, repo / '.venv' / 'bin' / 'python')
    git = ['git', '-c', 'user.email=t@t', '-c', 'user.name=t']
    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    subprocess.run(['git', 'add', '.'], cwd=repo, check=True)
    subprocess.run([*git, 'commit', '-qm', 'init'], cwd=repo, check=True)
    sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True,
                         text=True, check=True).stdout.strip()
    yield repo, sha
    subprocess.run(['git', 'worktree', 'prune'], cwd=repo)


def _launch(repo, **env):
    e = {'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/tmp'),
         'ART': str(repo / 'out'), **env}
    return subprocess.run(['bash', str(repo / 'scripts' / 'run_baselines_batch.sh')],
                          env=e, capture_output=True, text=True, timeout=120)


def test_runner_parses():
    subprocess.run(['bash', '-n', str(RUNNER)], check=True)


def test_runner_grid_and_layout(fake_repo):
    repo, sha = fake_repo
    r = _launch(repo, SEEDS='42 1', ORIGINS='O1 O2')
    assert r.returncode == 0, r.stdout + r.stderr
    out = repo / 'out'
    runs = sorted(str(p.parent.relative_to(out)) for p in out.rglob('summary.json'))
    want = sorted([f'{m}/{o}/seed_{s}' for m in ('lightgbm', 'clustered_lstm', 'nbeats')
                   for o in ('O1', 'O2') for s in (42, 1)]
                  + ['ets_mint/O1/seed_42', 'ets_mint/O2/seed_42'])    # ETS once per origin
    assert runs == want
    s = json.loads((out / 'nbeats' / 'O1' / 'seed_1' / 'summary.json').read_text())
    assert s['git_sha'] == sha                       # clean, frozen SHA
    a = json.loads((out / 'nbeats' / 'O1' / 'seed_1' / 'args.json').read_text())
    assert 'models.nbeats.loss=mse' in a['sets']
    assert 'models.nbeats.early_stop_patience_steps=5' in a['sets']
    assert Path(a['cwd']).resolve() == (repo / '.worktrees' / sha[:12]).resolve()
    a = json.loads((out / 'ets_mint' / 'O2' / 'seed_42' / 'args.json').read_text())
    assert a['sets'] == ['models.ets_mint.reconciliation=mint_wls', 'models.ets_mint.n_jobs=6']
    a = json.loads((out / 'clustered_lstm' / 'O2' / 'seed_1' / 'args.json').read_text())
    assert a['sets'] == ['models.clustered_lstm.device=cpu']
    a = json.loads((out / 'lightgbm' / 'O2' / 'seed_1' / 'args.json').read_text())
    assert a['sets'] == []
    log = (out / 'baselines_batch.log').read_text()
    assert 'BASELINES BATCH COMPLETE  ok=14  failed=0  skipped=0' in log
    assert not (out / '.lock').exists()

    # RESUME skips runs made at this SHA and keeps the log
    r = _launch(repo, SEEDS='42 1', ORIGINS='O1 O2', RESUME='1', MODELS='ets_mint lightgbm',
                EXTRA='--dept HOBBIES_2')
    assert r.returncode == 0, r.stdout + r.stderr
    log = (out / 'baselines_batch.log').read_text()
    assert 'ok=14' in log and 'ok=0  failed=0  skipped=6' in log


def test_runner_extra_reaches_entry_point(fake_repo):
    repo, _ = fake_repo
    r = _launch(repo, SEEDS='7', ORIGINS='O1', MODELS='nbeats',
                EXTRA='--dept HOBBIES_2 --set models.nbeats.max_steps=5')
    assert r.returncode == 0, r.stdout + r.stderr
    a = json.loads((repo / 'out' / 'nbeats' / 'O1' / 'seed_7' / 'args.json').read_text())
    assert a['dept'] == 'HOBBIES_2'
    assert a['sets'][-1] == 'models.nbeats.max_steps=5'      # EXTRA's --set comes last


@pytest.mark.parametrize('env, msg', [
    ({'ORIGINS': 'O3'}, 'O3 is the sealed final origin'),
    ({'MODELS': 'mamba_global'}, 'unknown model'),
    ({'ORIGINS': 'O9'}, 'unknown origin'),
])
def test_runner_refusals(fake_repo, env, msg):
    repo, _ = fake_repo
    r = _launch(repo, **env)
    assert r.returncode == 1 and msg in r.stdout
    assert not list((repo / 'out').rglob('summary.json'))


def test_runner_unseals_o3_on_request(fake_repo):
    repo, _ = fake_repo
    r = _launch(repo, ORIGINS='O3', UNSEAL_O3='1', MODELS='ets_mint', SEEDS='1 7')
    assert r.returncode == 0, r.stdout + r.stderr
    assert [p.parent.name for p in (repo / 'out').rglob('summary.json')] == ['seed_1']


def test_runner_refuses_dirty_tree_and_held_lock(fake_repo):
    repo, _ = fake_repo
    (repo / 'scripts' / 'new.py').write_text('')
    r = _launch(repo)
    assert r.returncode == 1 and 'dirty' in r.stdout
    (repo / 'scripts' / 'new.py').unlink()
    (repo / 'out' / '.lock').mkdir(parents=True)
    (repo / 'out' / 'baselines_batch.log').write_text('a running batch\n')
    r = _launch(repo)
    assert r.returncode == 1 and '.lock exists' in r.stdout
    # a refused launch does not truncate the running batch's log
    assert (repo / 'out' / 'baselines_batch.log').read_text().startswith('a running batch')


def test_baselines_output_is_ignored():
    r = subprocess.run(['git', 'check-ignore', '-q', '--no-index',
                        'artifacts/baselines/lightgbm/O1/seed_42/summary.json'], cwd=ROOT)
    assert r.returncode == 0
