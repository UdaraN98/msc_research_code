"""
Anonymised supplement for the IJF submission: a zip of the repository snapshot
(working tree, tracked and untracked-but-not-ignored files) without data, the
thesis, reports, notes or anything that names the authors.

  .venv/bin/python scripts/make_supplement.py [--out supplement.zip]

Included: code (m5_baselines/, scripts/, tests/, configs/, main.py), the
environment (pyproject.toml, uv.lock), the pre-specification and summary results
of the stride study (artifacts/stride_study/, mechanism/, detection/,
synthetic/), and supplement/README.md as the archive's README.md. Nothing under
data/ is included (M5 must be downloaded from Kaggle). Every included text file
is checked for the identifying strings in make_anonymous.NAMES; a file that
contains one stops the build, unless it is listed in SCRUB with a fix.
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from make_anonymous import NAMES   # noqa: E402

INCLUDE_DIRS = ('m5_baselines/', 'scripts/', 'tests/', 'configs/',
                'artifacts/stride_study/', 'artifacts/mechanism/', 'artifacts/detection/',
                'artifacts/synthetic/')
INCLUDE_FILES = ('main.py', 'pyproject.toml', 'uv.lock', '.gitignore')
EXCLUDE = ('scripts/audit_nbeats_grid.sh',      # an old audit script with a home-directory path
           'scripts/cloud/',                    # machine-specific job-sync scripts
           'scripts/make_anonymous.py',         # submission tooling: lists the names it removes
           'scripts/make_supplement.py',
           )
# per-file text fixes applied in the archive only
SCRUB = {}
EXTRA = {'supplement/README.md': 'README.md'}
# saved result tables that .gitignore excludes (*.csv) but reviewers need
RESULT_GLOBS = ('artifacts/stride_study/*.csv', 'artifacts/stride_study/surgery/*.csv',
                'artifacts/mechanism/*.csv')
BINARY = ('.npz', '.parquet', '.pt', '.pdf', '.png', '.zip', '.pkl')


def files():
    out = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split('\n')
    keep = []
    for f in out:
        if not f or not (ROOT / f).is_file():
            continue
        if f.startswith(EXCLUDE) or '__pycache__' in f:
            continue
        if f in INCLUDE_FILES or f.startswith(INCLUDE_DIRS):
            keep.append(f)
    for g in RESULT_GLOBS:
        keep += [str(q.relative_to(ROOT)) for q in ROOT.glob(g)]
    return sorted(set(keep))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default=str(ROOT / 'report/v5_attachments/supplement_anon.zip'))
    a = ap.parse_args()
    fl = files()
    bad = []
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in fl + list(EXTRA):
            arc = EXTRA.get(f, f)
            raw = (ROOT / f).read_bytes()
            if not f.endswith(BINARY):
                text = raw.decode('utf-8', errors='replace')
                for old, new in SCRUB.get(f, []):
                    text = text.replace(old, new)
                text = text.replace(str(ROOT) + '/', '')     # absolute run paths -> relative
                bad += [(f, n) for n in NAMES if n.lower() in text.lower()]
                raw = text.encode()
            else:
                bad += [(f, n) for n in NAMES if n.encode() in raw]
            z.writestr('stride_aliasing_supplement/' + arc, raw)
    if bad:
        Path(a.out).unlink()
        raise SystemExit(f'identifying strings found, archive removed: {bad}')
    size = Path(a.out).stat().st_size / 1e6
    print(f'wrote {a.out}: {len(fl) + len(EXTRA)} files, {size:.1f} MB; no identifying strings')


if __name__ == '__main__':
    main()
