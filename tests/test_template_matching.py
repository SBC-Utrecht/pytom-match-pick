import unittest

import cupy as cp
import numpy as np
import voltools as vt

from pytom_tm.angles import angle_to_angle_list
from pytom_tm.mask import spherical_mask
from pytom_tm.matching import (
    TemplateMatchingGPU,
    normalise_and_update_results_kernel,
)


class TestTM(unittest.TestCase):
    def setUp(self):
        self.t_size = 12
        self.volume = np.zeros((100,) * 3, dtype=float)
        self.template = np.zeros((self.t_size,) * 3, dtype=float)
        self.template[3:8, 4:8, 3:7] = 1.0
        self.template[7, 8, 5:7] = 1.0
        self.mask = spherical_mask(self.t_size, 5, 0.5)
        self.gpu_id = "gpu:0"
        self.angles = angle_to_angle_list(38.53)

    def test_normalise_and_update_results_kernel(self):
        rng = np.random.default_rng(0)
        shape = (100, 107, 59)
        n_voxels = np.float32(np.prod(shape))
        # an unscaled correlation map, the local standard deviation, and the results
        # of earlier rotations
        cc_map = rng.normal(size=shape).astype(np.float32) * n_voxels
        std_volume = rng.uniform(0.5, 2.0, size=shape).astype(np.float32)
        scores = rng.normal(size=shape).astype(np.float32)
        angles = np.full(shape, 3, dtype=np.float32)
        stats_roi = np.zeros(shape, dtype=bool)
        stats_roi[10:90, 5:100, :50] = True
        # the mask of the statistics is a flipped view in the search
        stats_roi = np.ascontiguousarray(stats_roi[::-1, ::-1, ::-1])

        ccc = cc_map / n_voxels / std_volume
        new_maximum = scores < ccc
        expected_square_sum = np.sum(ccc[stats_roi].astype(np.float64) ** 2)

        cp_cc_map, cp_scores = cp.asarray(cc_map), cp.asarray(scores)
        cp_angles = cp.asarray(angles)
        normalise_and_update_results_kernel(
            cp_scores,
            cp_cc_map,
            cp.asarray(std_volume),
            n_voxels,
            7,
            cp.asarray(stats_roi),
            cp_scores,
            cp_angles,
            cp_cc_map,
        )
        self.assertTrue(
            0 < new_maximum.sum() < new_maximum.size,
            msg="Test needs positions with and without a new maximum",
        )
        np.testing.assert_allclose(
            cp_scores.get(),
            np.where(new_maximum, ccc, scores),
            rtol=1e-6,
            err_msg="Scores should be the maximum of the old scores and the "
            "normalised correlation",
        )
        np.testing.assert_array_equal(
            cp_angles.get(),
            np.where(new_maximum, np.float32(7), angles),
            err_msg="Angle index should be set where a new maximum is found",
        )
        self.assertTrue(
            bool((cp_cc_map[cp.asarray(~stats_roi)] == 0).all()),
            msg="Outside the statistics region the squared scores should be 0",
        )
        self.assertAlmostEqual(
            float(cp.sum(cp_cc_map)) / expected_square_sum,
            1.0,
            places=5,
            msg="Sum of squares in the statistics region differs from the numpy result",
        )

    def test_search_spherical_mask(self):
        angle_id = 100
        rotation = self.angles[angle_id]
        loc = (77, 26, 40)
        self.volume[
            loc[0] - self.t_size // 2 : loc[0] + self.t_size // 2,
            loc[1] - self.t_size // 2 : loc[1] + self.t_size // 2,
            loc[2] - self.t_size // 2 : loc[2] + self.t_size // 2,
        ] = vt.transform(
            self.template,
            rotation=rotation,
            rotation_units="rad",
            rotation_order="rzxz",
            device="cpu",
        )

        tm = TemplateMatchingGPU(
            0,
            0,
            self.volume,
            self.template,
            self.mask,
            self.angles,
            list(range(len(self.angles))),
        )
        score_volume, angle_volume, stats = tm.run()

        ind = np.unravel_index(score_volume.argmax(), self.volume.shape)
        self.assertTrue(
            score_volume.max() > 0.99, msg="lcc max value lower than expected"
        )
        self.assertEqual(angle_id, angle_volume[ind])
        self.assertSequenceEqual(loc, ind)
        expected_search_space = len(self.angles) * self.volume.size
        self.assertEqual(
            stats["search_space"],
            expected_search_space,
            msg="Search space should exactly equal this value",
        )
        self.assertAlmostEqual(
            stats["std"],
            0.005006,
            places=5,
            msg="Standard deviation of the search should be almost equal",
        )

    def test_search_non_spherical_mask(self):
        angle_id = 100
        rotation = self.angles[angle_id]
        loc = (77, 26, 40)
        self.volume[
            loc[0] - self.t_size // 2 : loc[0] + self.t_size // 2,
            loc[1] - self.t_size // 2 : loc[1] + self.t_size // 2,
            loc[2] - self.t_size // 2 : loc[2] + self.t_size // 2,
        ] = vt.transform(
            self.template,
            rotation=rotation,
            rotation_units="rad",
            rotation_order="rzxz",
            device="cpu",
        )

        tm = TemplateMatchingGPU(
            0,
            0,
            self.volume,
            self.template,
            self.mask,
            self.angles,
            list(range(len(self.angles))),
            mask_is_spherical=False,
        )
        score_volume, angle_volume, stats = tm.run()

        ind = np.unravel_index(score_volume.argmax(), self.volume.shape)
        self.assertTrue(
            score_volume.max() > 0.99, msg="lcc max value lower than expected"
        )
        self.assertEqual(angle_id, angle_volume[ind])
        self.assertSequenceEqual(loc, ind)

        expected_search_space = len(self.angles) * self.volume.size
        self.assertEqual(
            stats["search_space"],
            expected_search_space,
            msg="Search space should exactly equal this value",
        )
        self.assertAlmostEqual(
            stats["std"],
            0.005015,
            places=4,
            msg="Standard deviation of the search should be almost equal",
        )

    def test_search_noise_correction(self):
        angle_id = 100
        rotation = self.angles[angle_id]
        loc = (77, 26, 40)
        self.volume[
            loc[0] - self.t_size // 2 : loc[0] + self.t_size // 2,
            loc[1] - self.t_size // 2 : loc[1] + self.t_size // 2,
            loc[2] - self.t_size // 2 : loc[2] + self.t_size // 2,
        ] = vt.transform(
            self.template,
            rotation=rotation,
            rotation_units="rad",
            rotation_order="rzxz",
            device="cpu",
        )

        tm = TemplateMatchingGPU(
            0,
            0,
            self.volume,
            self.template,
            self.mask,
            self.angles,
            list(range(len(self.angles))),
            noise_correction=True,
        )
        score_volume, angle_volume, stats = tm.run()

        ind = np.unravel_index(score_volume.argmax(), self.volume.shape)
        # Noise correction subtracts the correlation of a phase-randomized version of
        # the template, built with a Gerchberg-Saxton support constraint using
        # self.mask, from the score map, then adds back the mean noise correlation.
        # This affine shift is not bounded to [-1, 1] like the raw ccc, so the
        # corrected peak can end up above (or below) the ~1.0 seen without noise
        # correction (test_search_spherical_mask), depending on how the noise
        # template happens to correlate at that particular location.
        self.assertAlmostEqual(
            score_volume.max(),
            0.43142,
            places=2,
            msg="lcc max value not almost equal to expected",
        )
        self.assertEqual(angle_id, angle_volume[ind])
        self.assertSequenceEqual(loc, ind)
        expected_search_space = len(self.angles) * self.volume.size
        self.assertEqual(
            stats["search_space"],
            expected_search_space,
            msg="Search space should exactly equal this value",
        )
        self.assertAlmostEqual(
            stats["std"],
            0.005006,
            places=4,
            msg="Standard deviation of the search should be almost equal",
        )
