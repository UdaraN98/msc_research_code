"""scripts/confirmatory_check.py: the pre-specified test and its run loader."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import confirmatory_check as C  # noqa: E402


def test_sign_flip_is_exact():
    assert C.sign_flip_p([1, 2, 3, 4, 5]) == pytest.approx(1 / 32)
    assert C.sign_flip_p([-1, -2, -3]) == 1.0
    assert C.sign_flip_p([1, -1]) == pytest.approx(3 / 4)
    assert C.sign_flip_p(np.ones(10)) == pytest.approx(1 / 1024)


def test_holm():
    assert C.holm(np.array([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])


def _m5(root, model, cell, seed, w, shift=0, origin='O1', store=None):
    p = root / model / origin / cell / f'seed_{seed}'
    p.mkdir(parents=True)
    s = {'model': model, 'origin': origin, 'seed': seed, 'wrmsse': w, 'best_shift': shift}
    if store:
        s['store'] = store
    (p / 'stage1_summary.json').write_text(json.dumps(s))


def test_contrasts_pair_by_seed_and_count_duplicates_once(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    for k in (1, 2, 3):
        _m5(a, 'mlp_global', 's7_nocov', k, 1.2 + k / 100, shift=(-2 if k < 3 else 5))
        _m5(a, 'mlp_global', 's5_nocov', k, 0.7)
    _m5(b, 'mlp_global', 's5_nocov', 1, 99.0)            # duplicate: first root wins
    _m5(b, 'mlp_global', 's5_nocov', 4, 0.7)             # unpaired seed: dropped
    d = C.load([a, b])
    assert len(d) == 7
    r = C.contrasts(d)
    assert len(r) == 1 and r['n_seeds'][0] == 3 and r['n_as_predicted'][0] == 3
    assert r['diff'][0] == pytest.approx(0.52)
    assert C.rotation(d)['share_with_predicted_shift'][0] == 1.0    # -2 = +5 mod 7


def test_stores_are_kept_apart(tmp_path):
    _m5(tmp_path / 'stores' / 'TX_1', 'mlp_global', 's7_nocov', 1, 1.0, store='TX_1')
    _m5(tmp_path, 'mlp_global', 's7_nocov', 1, 2.0)
    d = C.load([tmp_path]).set_index('store')['err']
    assert d['TX_1'] == 1.0 and d['CA_1'] == 2.0


def test_mislabelled_run_is_loud(tmp_path):
    _m5(tmp_path, 'mlp_global', 's7_nocov', 1, 1.0)
    p = tmp_path / 'mlp_global/O1/s7_nocov/seed_1'
    p.rename(p.with_name('seed_2'))
    with pytest.raises(ValueError, match='disagree'):
        C.load([tmp_path])


def test_store_test_uses_one_unit_per_complete_store(tmp_path):
    for k, st in enumerate(('TX_1', 'WI_1', 'CA_2')):
        for o in ('O1', 'O2'):
            for sd in (1, 2, 3):
                if st == 'CA_2' and (o, sd) == ('O2', 3):
                    continue                                  # incomplete store
                r = tmp_path / 'stores' / st
                _m5(r, 'mlp_global', 's7_nocov', sd, 1.0 + k, origin=o, store=st)
                _m5(r, 'mlp_global', 's5_nocov', sd, 0.5, origin=o, store=st)
    t = C.store_contrasts(C.load([tmp_path]))
    assert len(t) == 1 and t['n_units'][0] == 2
    assert t['diff'][0] == pytest.approx(1.0) and t['p'][0] == pytest.approx(1 / 4)
