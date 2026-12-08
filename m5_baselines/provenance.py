"""
Provenance manifests for result artefacts.

Why this exists: the published ablation table merged forecast files written on
10 June with code first committed on 14 June. `run_mamba_ablation.py` skips any
variant whose cache exists, so those rows were never regenerated and were
carried forward into every later table. Two losses that are provably the same
function ended up reported 28% apart, and nothing in the pipeline noticed.

Every artefact now carries a manifest recording the git SHA, UTC timestamp,
resolved-config hash, library versions and seed that produced it. The results
loader refuses to merge rows whose SHA differs from the current HEAD unless
mixing is explicitly requested.
"""

import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

MANIFEST_SUFFIX = '.manifest.json'


def git_sha(short: bool = False) -> str:
    """Current HEAD, suffixed '-dirty' when the working tree has changes.

    A dirty tree means the SHA does not fully identify the code that ran, so
    the suffix is part of the identity rather than a cosmetic note.
    """
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=10)
        if rev.returncode != 0:
            return 'unknown'
        sha = rev.stdout.strip()
        if short:
            sha = sha[:12]
        dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True,
                               text=True, timeout=10)
        if dirty.returncode == 0 and dirty.stdout.strip():
            sha += '-dirty'
        return sha
    except Exception:
        return 'unknown'


def config_hash(config: dict) -> str:
    """Stable hash of a resolved config (sorted keys, so ordering is irrelevant)."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def library_versions() -> dict:
    out = {}
    for mod in ('torch', 'numpy', 'pandas', 'scipy', 'lightgbm'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = 'absent'
    try:
        import torch
        from .device import forced_device
        out['torch_backend'] = forced_device() or ('cuda' if torch.cuda.is_available()
                                else 'mps' if torch.backends.mps.is_available()
                                else 'cpu')
    except Exception:
        out['torch_backend'] = 'unknown'
    return out


def write_manifest(artefact: Path, seed: int, config: dict, **extra) -> Path:
    """Write `<artefact><MANIFEST_SUFFIX>` next to the artefact."""
    artefact = Path(artefact)
    m = {
        'artefact': artefact.name,
        'git_sha': git_sha(),
        'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'config_hash': config_hash(config),
        'seed': seed,
        'libraries': library_versions(),
    }
    m.update(extra)
    path = artefact.with_name(artefact.name + MANIFEST_SUFFIX)
    path.write_text(json.dumps(m, indent=2))
    return path


def read_manifest(artefact: Path) -> dict | None:
    path = Path(artefact).with_name(Path(artefact).name + MANIFEST_SUFFIX)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def check_provenance(artefacts, allow_mixed: bool = False,
                     expected_sha: str | None = None) -> dict:
    """Verify artefacts were produced by the current code.

    Returns a summary dict. Raises RuntimeError when provenance is mixed or
    unknown and `allow_mixed` is False.

    Artefacts with no manifest count as unknown provenance: they predate this
    mechanism, which is precisely the situation that caused the original
    problem, so they are not quietly trusted.
    """
    expected = expected_sha or git_sha()
    groups: dict[str, list[str]] = {}
    for a in artefacts:
        m = read_manifest(a)
        sha = m.get('git_sha', 'unknown') if m else 'no-manifest'
        groups.setdefault(sha, []).append(Path(a).name)

    ok = set(groups) <= {expected}
    summary = {'expected_sha': expected, 'groups': groups, 'consistent': ok}

    if ok:
        logger.info(f'Provenance OK — all {len(artefacts)} artefact(s) at {expected[:12]}')
        return summary

    lines = [f'  {sha[:20]:22s} {len(f)} artefact(s): {", ".join(f[:3])}'
             + (' …' if len(f) > 3 else '') for sha, f in sorted(groups.items())]
    detail = (f'Expected git SHA {expected[:12]}, found:\n' + '\n'.join(lines))

    if not allow_mixed:
        raise RuntimeError(
            'MIXED PROVENANCE — refusing to merge results from different code states.\n'
            + detail +
            '\nRegenerate with --force, or pass --allow-mixed-provenance to override '
            '(the resulting table will not be reproducible from any single commit).'
        )

    logger.warning('=' * 78)
    logger.warning('MIXED PROVENANCE ACCEPTED — results below span multiple code states')
    logger.warning('and CANNOT be reproduced from any single commit.')
    for ln in detail.split('\n'):
        logger.warning(ln)
    logger.warning('=' * 78)
    return summary
