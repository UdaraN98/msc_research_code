"""scripts/fleet.py: the job list and the claims shared between machines."""
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import fleet as F  # noqa: E402

JOBS = F.build_jobs()


def test_jobs_are_unique_and_have_configs():
    assert len({j.id for j in JOBS}) == len({j.rel for j in JOBS}) == len(JOBS)
    for ds, cell in {(j.dataset, j.cell) for j in JOBS}:
        assert (ROOT / 'configs' / f'{F.ENTRY[ds][1]}{cell}.yaml').exists(), (ds, cell)


def test_jobs_match_the_prespecification():
    n = Counter((j.dataset, j.store != '-', j.mamba, j.origin) for j in JOBS)
    assert n['nn5', False, False, 'O3'] == 4 * 6 * 10                    # A
    assert n['electricity', False, False, 'O3'] == 4 * 10 * 10           # B
    assert n['m5', True, False, 'O1'] == n['m5', True, False, 'O2'] == 9 * 4 * 6 * 3  # H
    assert not any(j.dataset == 'm5' and j.origin == 'O3' for j in JOBS)
    assert {j.store for j in JOBS} - {'-'} == set(F.STORES) and len(F.STORES) == 9


def test_stores_never_share_a_directory_with_ca1():
    for j in JOBS:
        assert (j.rel.parts[0] == 'stores') == (j.store != '-')


def test_claims(tmp_path, monkeypatch):
    mac, pod = F.Board(tmp_path, 'mac'), F.Board(tmp_path, 'pod')
    j = JOBS[0]
    assert not mac.taken(j)
    pod.mark(j, 'running')
    assert not mac.taken(j)                 # no heartbeat: not a live claim
    pod.beat()
    assert mac.taken(j) and not pod.taken(j)
    now = time.time()
    monkeypatch.setattr(F.time, 'time', lambda: now + F.STALE_S + 5)
    assert not mac.taken(j)                 # the pod went away: take it over
    pod.mark(j, 'done')
    assert mac.taken(j)                     # a finished run never expires
    pod.mark(j, 'failed')
    assert not mac.taken(j)


@pytest.mark.parametrize('j', [JOBS[0], next(j for j in JOBS if j.store != '-')])
def test_command(j):
    c = F.command(j, 'python', Path('/x'))
    assert ('--store' in c) == (j.store != '-')
    assert (ROOT / c[2]).exists()
