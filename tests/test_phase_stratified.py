"""Stride-aliasing detection test: phase_stratified_test and its control-calibrated level."""
import numpy as np
import pytest

from m5_baselines.phase_lock import (
    coset_candidates, control_calibrated_test, control_effect_bound, phase_stratified_test,
    trained_phases,
)

STATS = ('anova', 'coset_scan', 'contrast')


def _aliased(P=7, K=4, gap=1.0, trained=(0,), noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    r = np.arange(K * P) % P
    e = 1.0 + noise * rng.normal(size=K * P) + gap * ~np.isin(r, trained)
    return e, r


def _ar1(n, phi, rng):
    x = np.empty(n)
    x[0] = rng.normal() / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


class TestCosets:
    def test_candidates_are_trained_phase_sets(self):
        c = coset_candidates(12)
        assert len(c) == 2 + 3 + 4 + 6 + 12
        sets = {cs for _, cs in c}
        for s in range(1, 30):
            tp = tuple(trained_phases(s, 12, 48))
            assert (len(tp) == 12) or tp in sets

    def test_prime_period_has_only_singletons(self):
        assert coset_candidates(7) == [(7, (b,)) for b in range(7)]


class TestSize:
    @pytest.mark.parametrize('scheme', ['rotate', 'shuffle'])
    def test_iid_null_has_nominal_size(self, scheme):
        rng = np.random.default_rng(1)
        r = np.arange(28) % 7
        rej = np.zeros(3)
        n = 400
        for i in range(n):
            o = phase_stratified_test(rng.normal(size=28), r, 7, trained=[0], n_perm=99,
                                      seed=i, scheme=scheme)
            rej += [o[s]['p_value'] <= 0.05 for s in STATS]
        rate = rej / n
        se = np.sqrt(0.05 * 0.95 / n)
        assert np.all(rate <= 0.05 + 3 * se), rate

    def test_correlated_stationary_null_rotate(self):
        """Overlapping-window losses are autocorrelated; rotation keeps that structure."""
        rng = np.random.default_rng(2)
        r = np.arange(48) % 12
        rej = np.zeros(3)
        n = 300
        for i in range(n):
            e = _ar1(48, 0.7, rng)
            o = phase_stratified_test(e, r, 12, trained=[0, 6], n_perm=99, seed=i)
            rej += [o[s]['p_value'] <= 0.05 for s in STATS]
        rate = rej / n
        assert np.all(rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / n)), rate

    def test_block_level_shifts_do_not_matter(self):
        e, r = _aliased(gap=0.0, seed=3)
        shifted = e + np.repeat([0.0, 5.0, -3.0, 10.0], 7)
        a = phase_stratified_test(e, r, 7, trained=[0], n_perm=199, seed=0)
        b = phase_stratified_test(shifted, r, 7, trained=[0], n_perm=199, seed=0)
        for s in STATS:
            assert a[s]['p_value'] == pytest.approx(b[s]['p_value'])

    def test_reference_removes_intrinsic_phase_profile(self):
        """A phase profile shared with the reference (harder weekends) is not aliasing."""
        rng = np.random.default_rng(4)
        r = np.arange(42) % 7
        hard = np.where(r >= 5, 0.8, 0.0)
        raw_rej = adj_rej = 0
        for i in range(60):
            common = 0.2 * rng.normal(size=42)
            model = 1.0 + hard + common + 0.05 * rng.normal(size=42)
            ref = 1.2 + hard + common + 0.05 * rng.normal(size=42)
            raw_rej += phase_stratified_test(model, r, 7, n_perm=99, seed=i)['anova']['p_value'] <= .05
            adj_rej += phase_stratified_test(model, r, 7, n_perm=99, seed=i,
                                             reference=ref)['anova']['p_value'] <= .05
        assert raw_rej / 60 > 0.9
        assert adj_rej / 60 <= 0.15


class TestPower:
    def test_full_aliasing_detected_and_located(self):
        e, r = _aliased(P=7, K=4, gap=1.0)
        o = phase_stratified_test(e, r, 7, trained=[0], n_perm=999, seed=0)
        for s in STATS:
            assert o[s]['p_value'] <= 0.01
        assert o['coset_scan']['g_hat'] == 7 and o['coset_scan']['trained_hat'] == [0]
        assert o['contrast']['stat'] == pytest.approx(1.0, abs=0.3)

    def test_partial_aliasing_blind_recovery(self):
        P, s, L = 12, 4, 48
        tr = trained_phases(s, P, L)                 # g = 4: residues {0, 4, 8}
        e, r = _aliased(P=P, K=6, gap=0.8, trained=tr, noise=0.2, seed=5)
        o = phase_stratified_test(e, r, P, trained=tr, n_perm=999, seed=0)
        assert o['coset_scan']['p_value'] <= 0.01
        assert o['coset_scan']['g_hat'] == 4
        assert o['coset_scan']['trained_hat'] == tr

    def test_rotation_floor_for_cosets(self):
        """Rotations by multiples of g map a g-coset onto itself: with K blocks the
        scan cannot go below ~g**-(K-1) under 'rotate'; 'shuffle' has no such floor."""
        tr = [0, 4, 8]
        e, r = _aliased(P=12, K=3, gap=0.8, trained=tr, noise=0.2, seed=5)
        rot = phase_stratified_test(e, r, 12, n_perm=4000, seed=0)['coset_scan']['p_value']
        shf = phase_stratified_test(e, r, 12, n_perm=4000, seed=0,
                                    scheme='shuffle')['coset_scan']['p_value']
        assert rot == pytest.approx(4 ** -2, abs=0.015)
        assert shf <= 0.01

    def test_single_cycle_black_box_is_degenerate(self):
        """One issue time per residue: black-box statistics cannot move, contrast >= 1/P."""
        e, r = _aliased(P=7, K=1, gap=5.0)
        o = phase_stratified_test(e, r, 7, trained=[0], n_perm=999, seed=0)
        assert o['anova']['p_value'] == 1.0
        assert o['coset_scan']['p_value'] == 1.0
        assert o['contrast']['p_value'] >= 1 / 7 - 0.05


class TestDeterminism:
    def test_same_seed_same_result(self):
        e, r = _aliased(gap=0.2, seed=6)
        a = phase_stratified_test(e, r, 7, trained=[0], n_perm=500, seed=11)
        b = phase_stratified_test(e, r, 7, trained=[0], n_perm=500, seed=11)
        assert a == b

    def test_different_seed_close_result(self):
        e, r = _aliased(gap=0.2, seed=6)
        a = phase_stratified_test(e, r, 7, n_perm=4000, seed=1)['anova']['p_value']
        b = phase_stratified_test(e, r, 7, n_perm=4000, seed=2)['anova']['p_value']
        assert abs(a - b) < 0.03

    def test_order_of_blocks_is_irrelevant_to_statistics(self):
        e, r = _aliased(gap=0.5, seed=7)
        blocks = np.arange(28) // 7
        perm = np.r_[np.arange(14, 28), np.arange(0, 14)]
        a = phase_stratified_test(e, r, 7, blocks=blocks, n_perm=10)
        b = phase_stratified_test(e[perm], r[perm], 7, blocks=blocks[perm], n_perm=10)
        assert a['anova']['eta2'] == pytest.approx(b['anova']['eta2'])
        assert a['coset_scan']['stat'] == pytest.approx(b['coset_scan']['stat'])


class TestValidation:
    e, r = _aliased()

    @pytest.mark.parametrize('kw, match', [
        ({'errors': np.ones(5), 'residues': np.arange(4)}, 'same length'),
        ({'errors': np.ones((4, 2)), 'residues': np.arange(8)}, '1-D'),
        ({'period': 1}, 'period'),
        ({'period': 7.0}, 'period'),
        ({'errors': np.r_[np.nan, np.ones(27)]}, 'finite'),
        ({'residues': np.arange(28) % 7 + 0.5}, 'integers'),
        ({'trained': list(range(7))}, 'every residue'),
        ({'trained': []}, 'at least one'),
        ({'scheme': 'bogus'}, 'scheme'),
        ({'adjust': 'bogus', 'reference': np.ones(28)}, 'adjust'),
        ({'reference': np.ones(27)}, 'reference'),
        ({'reference': -np.ones(28), 'adjust': 'log_ratio'}, 'positive'),
        ({'blocks': np.zeros(27)}, 'blocks'),
        ({'n_perm': 0}, 'n_perm'),
    ])
    def test_bad_inputs_are_loud(self, kw, match):
        args = {'errors': self.e, 'residues': self.r, 'period': 7}
        args.update(kw)
        e, r, P = args.pop('errors'), args.pop('residues'), args.pop('period')
        with pytest.raises(ValueError, match=match):
            phase_stratified_test(e, r, P, **args)

    def test_residues_are_reduced_mod_period(self):
        a = phase_stratified_test(self.e, self.r, 7, trained=[0], n_perm=50)
        b = phase_stratified_test(self.e, self.r + 7 * 100, 7, trained=[7], n_perm=50)
        assert a == b

    def test_trained_residues_absent_from_data(self):
        with pytest.raises(ValueError, match='no issue time'):
            phase_stratified_test(np.ones(3), [1, 2, 3], 7, trained=[0], n_perm=5)


class TestControlCalibrated:
    def test_exchangeable_null_has_nominal_size(self):
        rng = np.random.default_rng(8)
        n, rej = 400, 0
        for i in range(n):
            x = rng.lognormal(size=10)
            rej += control_calibrated_test(x[:2], x[2:], n_perm=199, seed=i)['p_value'] <= 0.05
        assert rej / n <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / n)

    def test_single_suspect_is_a_rank_test(self):
        top = control_calibrated_test([100.0], np.arange(19.0), n_perm=4000, seed=0)
        assert top['p_value'] == pytest.approx(1 / 20, abs=0.01)
        mid = control_calibrated_test([9.5], np.arange(19.0), n_perm=4000, seed=0)
        assert mid['p_value'] == pytest.approx(10 / 20, abs=0.03)

    def test_strata_only_exchange_within(self):
        # Huge stratum difference, no suspect effect within strata.
        t, c = [100.0, 1.0], [100.0, 100.0, 1.0, 1.0]
        r = control_calibrated_test(t, c, test_strata=['a', 'b'],
                                    control_strata=['a', 'a', 'b', 'b'], n_perm=999)
        assert r['p_value'] > 0.5
        r2 = control_calibrated_test(t, c, n_perm=999)
        assert r2['n_strata'] == 1

    def test_margins_and_bound(self):
        rng = np.random.default_rng(9)
        c = rng.lognormal(0.0, 0.2, 12)
        t = rng.lognormal(np.log(8.0), 0.2, 6)
        assert control_calibrated_test(t, c, margin=2, margin_type='ratio')['p_value'] < 0.01
        assert control_calibrated_test(t, c, margin=30, margin_type='ratio')['p_value'] > 0.5
        lb = control_effect_bound(t, c, margin_type='ratio', n_perm=999)
        assert 3.0 < lb < 8.0
        sb = control_effect_bound(t, c, margin_type='shift', n_perm=999,
                                  grid=np.linspace(0, 10, 101))
        assert 3.0 < sb < t.mean() - c.mean()
        assert control_effect_bound(c[:6], c[6:], n_perm=999) is None or \
            control_effect_bound(c[:6], c[6:], n_perm=999) < 2

    def test_validation(self):
        with pytest.raises(ValueError):
            control_calibrated_test([], [1.0])
        with pytest.raises(ValueError):
            control_calibrated_test([np.nan], [1.0])
        with pytest.raises(ValueError):
            control_calibrated_test([1.0], [1.0, -1.0], margin=2, margin_type='ratio')
        with pytest.raises(ValueError):
            control_calibrated_test([1.0], [1.0], margin_type='bogus')
        with pytest.raises(ValueError):
            control_calibrated_test([1.0], [1.0], test_strata=['a'], control_strata=['b'])
        with pytest.raises(ValueError):
            control_calibrated_test([1.0], [1.0], n_perm=0)
