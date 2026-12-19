"""
Run the reviewer-requested experiments on several machines from one job list.

Each job is one training run.  The Mac works through the list from the top and the
pod from the bottom; scripts/cloud/fleet_sync.sh (on the Mac) exchanges claims every
minute and brings the pod's results back, so a run is started on one machine only.
If a machine disappears, its unfinished claims expire and the other takes them over.

  python scripts/fleet.py init                          # once, on the Mac, clean tree
  python scripts/fleet.py work --host mac --workers 2
  python scripts/fleet.py work --host pod --workers 6 --mamba-workers 2
  python scripts/fleet.py status

Layout of artifacts/review_runs/ (git-ignored):
  CODE_SHA, jobs.tsv         the frozen commit and job list, shared by every machine
  state/<host>/<job>         one line: running | done | failed
  state/<host>/heartbeat     unix time, refreshed every 30 s
  runs/...                   finished runs only (moved here once complete), in the
                             layout of scripts/run_stride_study.sh
  _work/<host>/<job>/        a run in progress, or the last attempt of a failed one

Training runs from a worktree of CODE_SHA, so editing this tree while the fleet is
running cannot change the code (same reason as scripts/run_stride_study.sh).
`touch artifacts/review_runs/STOP_<host>` lets current runs finish, then exits.

If the two machines claim the same job inside one sync interval, both run it; the
analysis counts it once.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'artifacts' / 'review_runs'
STALE_S = 20 * 60
# pod2: a second worker on the pod, with its own claims (scripts/cloud/fleet_pod_solo.sh)
DEVICES = {'mac': 'mps', 'pod': 'cuda', 'pod2': 'cuda'}
ENTRY = {'m5': ('train_stage1.py', 'stride_'), 'nn5': ('train_nn5.py', 'nn5_stride_'),
         'electricity': ('train_electricity.py', 'elec_stride_')}
NEEDS = {'nn5': 'data/raw/nn5', 'electricity': 'data/raw/electricity'}

FAST3 = ('mlp_global', 'lstm_global', 's4_global')
P = ('patchtst_global',)
MAMBA = ('mamba_global',)
S10 = (42, 1, 7, 3, 11, 13, 17, 19, 23, 29)
S5, S3 = S10[:5], S10[:3]
STORES = ('TX_1', 'WI_1', 'CA_2', 'TX_2', 'WI_2', 'CA_3', 'TX_3', 'WI_3', 'CA_4')


def both(*strides):
    return tuple(f'{s}_{c}' for s in strides for c in ('nocov', 'cov'))


class Job(NamedTuple):
    dataset: str
    store: str          # '-' = the dataset's default (M5: CA_1)
    model: str
    origin: str
    cell: str
    seed: int

    @property
    def id(self):
        return '.'.join(map(str, self))

    @property
    def rel(self) -> Path:
        tail = Path(self.model, self.origin, self.cell, f'seed_{self.seed}')
        if self.store != '-':
            return Path('stores', self.store) / tail
        return tail if self.dataset == 'm5' else Path(self.dataset) / tail

    @property
    def mamba(self):
        return self.model in MAMBA


def build_jobs() -> list[Job]:
    """The run table of PRESPEC_REVIEW_EXPERIMENTS.md, most important first.

    Seeds vary slowest, so stopping early leaves whole replicates.
    """
    nn, m5 = both('s7', 's5', 's8'), both('s7', 's7a', 's5')
    el = both('s24', 's12', 's8', 's25', 's23')
    two = both('s7', 's5')
    blocks = [   # dataset, stores, models, origins, cells, seeds
        ('nn5', '-', FAST3 + P, ('O3',), nn, S10),                       # A
        ('electricity', '-', FAST3 + P, ('O3',), el, S10),               # B
        ('m5', '-', FAST3 + P, ('O1', 'O2'), ('s7_wd', 's5_wd'), S5),    # F
        ('m5', '-', P, ('O1', 'O2'), m5, S5),                            # E
        ('nn5', '-', P, ('O1', 'O2'), nn, S10),                          # E
        ('nn5', '-', FAST3 + P, ('O4', 'O5'), nn, S10),                  # C
        ('electricity', '-', P, ('O1', 'O2'), el, S10),                  # E
        ('m5', '-', FAST3 + P, ('O4', 'O5'), m5, S5),                    # G
        ('electricity', '-', FAST3, ('O1', 'O2'), el, S10[3:]),          # D
        ('m5', STORES, FAST3 + P, ('O1', 'O2'), m5, S3),                 # H
        ('m5', '-', MAMBA, ('O1', 'O2'), ('s7_wd', 's5_wd'), S3),        # I
        ('m5', STORES[:2], MAMBA, ('O1',), two, S3),                     # I
        ('electricity', '-', MAMBA, ('O1', 'O2'), both('s24', 's25'), S10[3:5]),  # I
        ('m5', '-', MAMBA, ('O4',), two, S3),                            # I
    ]
    out = []
    for ds, stores, models, origins, cells, seeds in blocks:
        stores = (stores,) if isinstance(stores, str) else stores
        for sd, st, m, o, c in itertools.product(seeds, stores, models, origins, cells):
            out.append(Job(ds, st, m, o, c, sd))
    if len(set(out)) != len(out):
        raise AssertionError('duplicate jobs')
    return out


def read_jobs(base=BASE) -> list[Job]:
    jobs = []
    for line in (base / 'jobs.tsv').read_text().splitlines():
        *a, seed = line.split('\t')
        jobs.append(Job(*a, int(seed)))
    return jobs


def command(job: Job, python: str, out: Path) -> list[str]:
    script, prefix = ENTRY[job.dataset]
    cmd = [python, '-u', f'scripts/{script}', '--model', job.model, '--config',
           f'configs/{prefix}{job.cell}.yaml', '--origin', job.origin,
           '--seed', str(job.seed), '--artifacts-dir', str(out)]
    return cmd + (['--store', job.store] if job.store != '-' else [])


class Board:
    """Claims of every host, as last synced."""

    def __init__(self, base: Path, host: str):
        self.base, self.host, self.mine = base, host, base / 'state' / host
        self.mine.mkdir(parents=True, exist_ok=True)

    def beat(self):
        self._write('heartbeat', str(int(time.time())))

    def _write(self, name, text):
        tmp = self.mine / f'.{name}.tmp'
        tmp.write_text(text + '\n')
        tmp.replace(self.mine / name)

    def mark(self, job: Job, state: str):
        self._write(job.id, state)

    def taken(self, job: Job) -> bool:
        """Finished anywhere, or being run by another live host."""
        if (self.base / 'runs' / job.rel / 'stage1_summary.json').exists():
            return True
        for d in (self.base / 'state').iterdir():
            if d.name == self.host or not (d / job.id).exists():
                continue
            state = (d / job.id).read_text().strip()
            if state == 'done' or (state == 'running' and self._alive(d)):
                return True
        return False

    @staticmethod
    def _alive(d: Path) -> bool:
        try:
            return time.time() - int((d / 'heartbeat').read_text()) < STALE_S
        except (OSError, ValueError):
            return False


def git(*a, cwd=ROOT) -> str:
    return subprocess.run(['git', *a], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def worktree(sha: str) -> Path:
    """A clean checkout of `sha` with the git-ignored data linked in."""
    wt = ROOT / '.worktrees' / sha[:12]
    if not wt.exists():
        git('worktree', 'add', '--detach', str(wt), sha)
    for rel in ('data/processed/features.parquet', 'data/processed/stores',
                'data/raw/electricity', 'data/raw/nn5'):
        link = wt / rel
        if not link.is_symlink() and not link.exists() and (ROOT / rel).exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(ROOT / rel)
    if git('rev-parse', 'HEAD', cwd=wt) != sha or git('status', '--porcelain', cwd=wt):
        raise SystemExit(f'{wt} is not a clean checkout of {sha}')
    return wt


def check_data(jobs):
    need = {ROOT / NEEDS[j.dataset] for j in jobs if j.dataset in NEEDS}
    need |= {ROOT / 'data/processed/features.parquet'}
    need |= {ROOT / 'data/processed/stores' / j.store / 'features.parquet'
             for j in jobs if j.store != '-'}
    missing = sorted(str(p.relative_to(ROOT)) for p in need if not p.exists())
    if missing:
        raise SystemExit('missing data (scripts/prepare_store.py builds stores): '
                         + ', '.join(missing))


def run_job(job: Job, board: Board, wt: Path, sha: str, env: dict) -> bool:
    work = board.base / '_work' / board.host / job.id
    final = board.base / 'runs' / job.rel
    for attempt in (1, 2):                       # one retry, for a crash only
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        with open(work / 'run.log', 'w') as log:
            rc = subprocess.run(command(job, str(ROOT / '.venv/bin/python'), work), cwd=wt,
                                env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        summ = work / 'stage1_summary.json'
        if rc == 0 and summ.exists():
            got = json.loads(summ.read_text())['git_sha']
            if got != sha:
                raise RuntimeError(f'{job.id}: run recorded {got}, expected {sha}')
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():                   # the other host delivered it meanwhile
                shutil.rmtree(work)
            else:
                work.rename(final)
            return True
    return False


def work(a):
    sha = (BASE / 'CODE_SHA').read_text().strip()
    jobs = read_jobs()
    if a.only:
        keys = a.only.split(',')
        jobs = [j for j in jobs if any(k in j.id for k in keys)]
    if not a.mamba_workers:
        jobs = [j for j in jobs if not j.mamba]
    check_data(jobs)
    wt, board = worktree(sha), Board(BASE, a.host)
    env = {**os.environ, 'M5_DEVICE': DEVICES[a.host], 'OMP_NUM_THREADS': str(a.threads),
           'MKL_NUM_THREADS': str(a.threads)}
    order = jobs if a.host == 'mac' else jobs[::-1]
    stop, lock, started = BASE / f'STOP_{a.host}', threading.Lock(), set()
    stop.unlink(missing_ok=True)
    n, t0 = Counter(), time.time()
    log = open(board.mine.parent.parent / f'fleet_{a.host}.log', 'a', buffering=1)

    def say(msg):
        line = f'{time.strftime("%F %T")}  {msg}'
        print(line, flush=True)
        log.write(line + '\n')

    def claim(mamba: bool):
        with lock:
            if stop.exists() or (a.limit and len(started) >= a.limit):
                return None
            for j in order:
                if j.mamba == mamba and j not in started and not board.taken(j):
                    started.add(j)
                    board.mark(j, 'running')
                    return j
        return None

    def loop(mamba: bool):
        while (j := claim(mamba)) is not None:
            t = time.time()
            try:
                ok = run_job(j, board, wt, sha, env)
            except Exception as e:               # keep the other workers going
                ok = False
                say(f'ERROR {j.id}: {type(e).__name__}: {e}')
            board.mark(j, 'done' if ok else 'failed')
            with lock:
                n['ok' if ok else 'failed'] += 1
                say(f'{"OK    " if ok else "FAILED"} {j.id}  {time.time() - t:.0f}s  '
                    f'[ok={n["ok"]} failed={n["failed"]}]')

    say(f'START host={a.host} sha={sha[:12]} jobs={len(jobs)} workers={a.workers}'
        f'+{a.mamba_workers} Mamba')
    board.beat()
    done = threading.Event()

    def heart():
        while not done.wait(30):
            board.beat()
    threading.Thread(target=heart, daemon=True).start()
    ts = [threading.Thread(target=loop, args=(m,)) for m in
          [True] * a.mamba_workers + [False] * a.workers]
    for t in ts:
        t.start()
        time.sleep(a.stagger)
    for t in ts:
        t.join()
    done.set()
    say(f'END host={a.host} ok={n["ok"]} failed={n["failed"]} '
        f'minutes={(time.time() - t0) / 60:.1f}')
    return 1 if n['failed'] else 0


def init(_):
    if git('status', '--porcelain'):
        raise SystemExit('REFUSING: commit first; runs are stamped with the commit')
    if (BASE / 'CODE_SHA').exists():
        raise SystemExit(f'REFUSING: {BASE} is already initialised')
    BASE.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    (BASE / 'jobs.tsv').write_text(''.join('\t'.join(map(str, j)) + '\n' for j in jobs))
    (BASE / 'CODE_SHA').write_text(git('rev-parse', 'HEAD') + '\n')
    print(f'{len(jobs)} jobs at {git("rev-parse", "--short", "HEAD")}')


def status(_):
    jobs, now = read_jobs(), time.time()
    finished = {j for j in jobs if (BASE / 'runs' / j.rel / 'stage1_summary.json').exists()}
    tot, ok = Counter(), Counter()
    for j in jobs:
        k = (j.dataset + ('' if j.store == '-' else ' other stores'),
             'Mamba' if j.mamba else 'fast', j.origin)
        tot[k] += 1
        ok[k] += j in finished
    for k in tot:
        print(f'{k[0]:18s} {k[1]:6s} {k[2]}  {ok[k]:5d} / {tot[k]}')
    print(f'TOTAL {len(finished)} / {len(jobs)}')
    for d in sorted((BASE / 'state').glob('*')):
        s = Counter(p.read_text().strip() for p in d.iterdir()
                    if p.name != 'heartbeat' and not p.name.startswith('.'))
        hb = d / 'heartbeat'
        age = f'{(now - int(hb.read_text())) / 60:.0f} min ago' if hb.exists() else 'never'
        print(f'{d.name}: {dict(s)}  last heartbeat {age}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('init').set_defaults(fn=init)
    sub.add_parser('status').set_defaults(fn=status)
    w = sub.add_parser('work')
    w.add_argument('--host', required=True, choices=sorted(DEVICES))
    w.add_argument('--workers', type=int, default=2)
    w.add_argument('--mamba-workers', type=int, default=0, help='0 = skip Mamba jobs')
    w.add_argument('--threads', type=int, default=2)
    w.add_argument('--stagger', type=float, default=5)
    w.add_argument('--limit', type=int, default=0, help='stop after starting this many')
    w.add_argument('--only', default='', help='jobs whose id contains any of these comma-separated strings')
    w.set_defaults(fn=work)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
