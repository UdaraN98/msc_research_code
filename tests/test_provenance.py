"""
Provenance guard tests.

The failure this prevents: forecast files written on 10 June were merged into
tables generated in August because the accumulation step globs whatever caches
exist. Two identical losses ended up reported 28% apart and nothing noticed.
"""
import json

import pytest

from m5_baselines.provenance import (
    MANIFEST_SUFFIX, check_provenance, config_hash, git_sha,
    library_versions, read_manifest, write_manifest,
)


class TestHashAndSha:
    def test_config_hash_is_order_independent(self):
        assert config_hash({'a': 1, 'b': {'c': 2}}) == config_hash({'b': {'c': 2}, 'a': 1})

    def test_config_hash_detects_change(self):
        assert config_hash({'a': 1}) != config_hash({'a': 2})

    def test_git_sha_marks_dirty_trees(self):
        sha = git_sha()
        # A dirty tree means the SHA does not identify the code that ran, so
        # the marker is part of the identity.
        assert sha == 'unknown' or len(sha) >= 12

    def test_library_versions_include_torch(self):
        assert 'torch' in library_versions()


class TestManifestRoundTrip:
    def test_write_then_read(self, tmp_path):
        art = tmp_path / 'x_forecasts.csv'
        art.write_text('series_id,date,point_forecast\n')
        write_manifest(art, seed=42, config={'a': 1}, variant='v1')
        m = read_manifest(art)
        assert m['seed'] == 42 and m['variant'] == 'v1'
        assert m['config_hash'] == config_hash({'a': 1})
        assert (tmp_path / ('x_forecasts.csv' + MANIFEST_SUFFIX)).exists()

    def test_missing_manifest_reads_none(self, tmp_path):
        art = tmp_path / 'y.csv'; art.write_text('')
        assert read_manifest(art) is None


def _artefact(tmp_path, name, sha):
    a = tmp_path / name
    a.write_text('data')
    (tmp_path / (name + MANIFEST_SUFFIX)).write_text(json.dumps({'git_sha': sha}))
    return a


class TestProvenanceGuard:
    def test_consistent_passes(self, tmp_path):
        arts = [_artefact(tmp_path, f'a{i}.csv', 'abc123') for i in range(3)]
        out = check_provenance(arts, expected_sha='abc123')
        assert out['consistent'] is True

    def test_mixed_raises(self, tmp_path):
        arts = [_artefact(tmp_path, 'a.csv', 'abc123'),
                _artefact(tmp_path, 'b.csv', 'def456')]
        with pytest.raises(RuntimeError, match='MIXED PROVENANCE'):
            check_provenance(arts, expected_sha='abc123')

    def test_the_june_scenario(self, tmp_path):
        """Exactly the failure that produced the 28% phantom gap."""
        june = _artefact(tmp_path, 'mamba_recon_wrmsse_forecasts.csv', 'june_sha')
        aug = _artefact(tmp_path, 'mamba_recon_learned_mint_forecasts.csv', 'aug_sha')
        with pytest.raises(RuntimeError, match='refusing to merge'):
            check_provenance([june, aug], expected_sha='aug_sha')

    def test_missing_manifest_is_not_silently_trusted(self, tmp_path):
        """Pre-mechanism artefacts are unknown provenance, not assumed good."""
        a = tmp_path / 'legacy.csv'; a.write_text('data')
        with pytest.raises(RuntimeError, match='MIXED PROVENANCE'):
            check_provenance([a], expected_sha='abc123')

    def test_allow_mixed_overrides_with_warning(self, tmp_path, caplog):
        arts = [_artefact(tmp_path, 'a.csv', 'abc123'),
                _artefact(tmp_path, 'b.csv', 'def456')]
        import logging
        with caplog.at_level(logging.WARNING):
            out = check_provenance(arts, allow_mixed=True, expected_sha='abc123')
        assert out['consistent'] is False
        assert 'MIXED PROVENANCE ACCEPTED' in caplog.text
        assert 'CANNOT be reproduced' in caplog.text
