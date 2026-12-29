import pathlib
import unittest
from dataclasses import asdict
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

import mrcfile
import numpy as np
import voltools as vt
from testing_utils import (
    ACCUMULATED_DOSE,
    CTF_PARAMS,
    TILT_ANGLES,
    chdir,
    make_relion5_tomo_stars,
)

from pytom_tm.angles import angle_to_angle_list
from pytom_tm.dataclass import CtfData, RelionTiltSeriesMetaData, TiltSeriesMetaData
from pytom_tm.extract import extract_particles
from pytom_tm.io import (
    UnequalSpacingError,
    parse_relion5_star_data,
    read_mrc,
    write_mrc,
)
from pytom_tm.mask import spherical_mask
from pytom_tm.tmjob import TMJob, TMJobError, get_defocus_offsets, load_json_to_tmjob

TOMO_SHAPE = (100, 107, 59)
TEMPLATE_SIZE = 13
LOCATION = (77, 26, 40)
ANGLE_ID = 100
ANGULAR_SEARCH = "38.53"
TS_METADATA = TiltSeriesMetaData(tilt_angles=[-90, 90])
TEMP_DIR = TemporaryDirectory()
TEST_DATA_DIR = pathlib.Path(TEMP_DIR.name)
TEST_TOMOGRAM = TEST_DATA_DIR.joinpath("tomogram.mrc")
TEST_TOMOGRAM_UNEQUAL_SPACING = TEST_DATA_DIR.joinpath("tomogram_unequal_spacing.mrc")
TEST_SYMLINK_TOMOGRAM = TEST_DATA_DIR.joinpath("margomot.mrc")
TEST_BROKEN_TOMOGRAM_MASK = TEST_DATA_DIR.joinpath("broken_tomogram_mask.mrc")
TEST_WRONG_SIZE_TOMO_MASK = TEST_DATA_DIR.joinpath("wrong_size_tomogram_mask.mrc")
TEST_EXTRACTION_MASK_OUTSIDE = TEST_DATA_DIR.joinpath("extraction_mask_outside.mrc")
TEST_EXTRACTION_MASK_INSIDE = TEST_DATA_DIR.joinpath("extraction_mask_inside.mrc")
TEST_EXTRACTION_MASK_INT8 = TEST_DATA_DIR.joinpath("extraction_mask_int8.mrc")
TEST_TOMOGRAM_MASK_EDGE = TEST_DATA_DIR.joinpath("tomogram_mask_edge.mrc")
TEST_TEMPLATE = TEST_DATA_DIR.joinpath("template.mrc")
TEST_TEMPLATE_UNEQUAL_SPACING = TEST_DATA_DIR.joinpath("template_unequal_spacing.mrc")
TEST_TEMPLATE_NOT_CUBIC = TEST_DATA_DIR.joinpath("template_not_cubic.mrc")
TEST_MASK_NOT_CUBIC = TEST_DATA_DIR.joinpath("mask_not_cubic.mrc")
TEST_TEMPLATE_WRONG_VOXEL_SIZE = TEST_DATA_DIR.joinpath("template_voxel_error_test.mrc")
TEST_MASK = TEST_DATA_DIR.joinpath("mask.mrc")
TEST_MASK_WRONG_SIZE = TEST_DATA_DIR.joinpath("mask_wrong_size.mrc")
TEST_SCORES = TEST_DATA_DIR.joinpath("tomogram_scores.mrc")
TEST_ANGLES = TEST_DATA_DIR.joinpath("tomogram_angles.mrc")
TEST_CUSTOM_ANGULAR_SEARCH = TEST_DATA_DIR.joinpath("custom_angular_search.txt")
TEST_WHITENING_FILTER = TEST_DATA_DIR.joinpath("tomogram_whitening_filter.npy")
TEST_JOB_JSON_BASE = pathlib.Path("tomogram_job.json")
TEST_JOB_JSON = TEST_DATA_DIR / TEST_JOB_JSON_BASE
TEST_JOB_SYMLINK_JSON = TEST_DATA_DIR / "tomogram_job_symlink.json"
TEST_JOB_JSON_WHITENING = TEST_DATA_DIR.joinpath("tomogram_job_whitening.json")
TEST_JOB_OLD_VERSION = TEST_DATA_DIR.joinpath("tomogram_job_old_version.json")
TEST_JOB_NO_TS_MD = TEST_DATA_DIR.joinpath("tomogram_job_no_ts_metadata.json")
TEST_JOB_RELION5_DIR = TEST_DATA_DIR.joinpath("relion5_data")


class TestTMJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Create template, mask and tomogram
        volume = np.zeros(TOMO_SHAPE, dtype=np.float32)
        template = np.zeros((TEMPLATE_SIZE,) * 3, dtype=np.float32)
        template[3:8, 4:8, 3:7] = 1.0
        template[7, 8, 5:7] = 1.0
        mask = spherical_mask(TEMPLATE_SIZE, 5, 0.5)
        mask_wrong_size = spherical_mask(TEMPLATE_SIZE - 1, 5, 0.5)
        rotation = angle_to_angle_list(float(ANGULAR_SEARCH))[ANGLE_ID]

        volume[
            LOCATION[0] - TEMPLATE_SIZE // 2 : LOCATION[0]
            + TEMPLATE_SIZE // 2
            + TEMPLATE_SIZE % 2,
            LOCATION[1] - TEMPLATE_SIZE // 2 : LOCATION[1]
            + TEMPLATE_SIZE // 2
            + TEMPLATE_SIZE % 2,
            LOCATION[2] - TEMPLATE_SIZE // 2 : LOCATION[2]
            + TEMPLATE_SIZE // 2
            + TEMPLATE_SIZE % 2,
        ] = vt.transform(
            template,
            rotation=rotation,
            rotation_units="rad",
            rotation_order="rzxz",
            device="cpu",
        )

        # add some noise
        rng = np.random.default_rng(0)
        volume += rng.normal(loc=0, scale=0.1, size=volume.shape)

        # extraction mask
        extraction_mask_outside = np.zeros(TOMO_SHAPE, dtype=np.float32)
        extraction_mask_outside[20:40, 60:80, 10:30] = 1
        extraction_mask_inside = np.zeros(TOMO_SHAPE, dtype=np.float32)
        extraction_mask_inside[70:90, 15:35, 30:50] = 1
        # Specific extraction mask to test the int8 edge case (see #198):
        extraction_mask_int8 = np.ones(TOMO_SHAPE, dtype=np.int8)
        extraction_mask_int8 *= -128
        extraction_mask_int8[70:90, 15:35, 30:50] = -127

        TEST_DATA_DIR.mkdir(exist_ok=True)
        write_mrc(TEST_EXTRACTION_MASK_OUTSIDE, extraction_mask_outside, 1.0)
        write_mrc(TEST_EXTRACTION_MASK_INSIDE, extraction_mask_inside, 1.0)
        # For this one we use mrcfile directly since write_mrc expects only floats:
        mrcfile.write(TEST_EXTRACTION_MASK_INT8, extraction_mask_int8.T, voxel_size=1.0)
        write_mrc(TEST_MASK, mask, 1.0)
        write_mrc(TEST_MASK_WRONG_SIZE, mask_wrong_size, 1.0)
        write_mrc(TEST_TEMPLATE, template, 1.0)
        write_mrc(TEST_TEMPLATE_WRONG_VOXEL_SIZE, template, 1.5)
        not_cubic_shape = (TEMPLATE_SIZE, TEMPLATE_SIZE, TEMPLATE_SIZE - 2)
        write_mrc(
            TEST_TEMPLATE_NOT_CUBIC,
            np.zeros(not_cubic_shape, dtype=np.float32),
            1.0,
        )
        write_mrc(
            TEST_MASK_NOT_CUBIC,
            np.zeros(not_cubic_shape, dtype=np.float32),
            1.0,
        )
        mrcfile.write(
            TEST_TEMPLATE_UNEQUAL_SPACING, template, voxel_size=(1.5, 1.0, 2.0)
        )
        write_mrc(TEST_TOMOGRAM, volume, 1.0)
        write_mrc(TEST_TOMOGRAM_UNEQUAL_SPACING, volume, voxel_size=(1.5, 1.0, 2.0))

        # do a run without splitting to compare against
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
        )
        score, angle = job.start_job(0, return_volumes=True)
        write_mrc(TEST_SCORES, score, job.voxel_size)
        write_mrc(TEST_ANGLES, angle, job.voxel_size)
        job.write_to_json(TEST_JOB_JSON)

        # do a run against a symlinked tomogram
        TEST_SYMLINK_TOMOGRAM.symlink_to(TEST_TOMOGRAM)
        job = TMJob(
            "0",
            10,
            TEST_SYMLINK_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
        )
        score, angle = job.start_job(0, return_volumes=True)
        job.write_to_json(TEST_JOB_SYMLINK_JSON)

        np.savetxt(TEST_CUSTOM_ANGULAR_SEARCH, np.random.rand(100, 3))

        # create job with spectrum whitening
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            TS_METADATA,
            angle_increment=90.00,
            voxel_size=1.0,
            whiten_spectrum=True,
        )
        job.write_to_json(TEST_JOB_JSON_WHITENING)

        # write broken tomogram mask
        broken_tomogram_mask = np.zeros(TOMO_SHAPE, dtype=np.float32)
        write_mrc(TEST_BROKEN_TOMOGRAM_MASK, broken_tomogram_mask, 1.0)

        # write wrong size tomogram mask
        size = list(TOMO_SHAPE)
        size[0] += 1
        wrong_size_tomogram_mask = np.ones(tuple(size), dtype=np.float32)
        write_mrc(TEST_WRONG_SIZE_TOMO_MASK, wrong_size_tomogram_mask, 1.0)

    @classmethod
    def tearDownClass(cls) -> None:
        TEMP_DIR.cleanup()

    def setUp(self):
        self.job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
        )

    def test_tm_job_defaults(self):
        # test default angle increment
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            voxel_size=1.0,
        )
        self.assertEqual(job.rotation_file, 7.0)

    def test_tm_job_errors(self):
        with self.assertRaises(
            ValueError,
            msg="Different voxel size in tomogram and template and no voxel size "
            "provided should raise a ValueError",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE_WRONG_VOXEL_SIZE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
            )
        with self.assertRaisesRegex(
            UnequalSpacingError,
            "tomogram voxel spacing",
            msg="Unequal spacing should raise specific Error",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM_UNEQUAL_SPACING,
                TEST_TEMPLATE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
            )

        with self.assertRaisesRegex(
            UnequalSpacingError,
            "template voxel spacing",
            msg="Unequal spacing should raise specific Error",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE_UNEQUAL_SPACING,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
            )

        with self.assertRaisesRegex(
            UnequalSpacingError,
            "mask voxel spacing",
            msg="Unequal spacing should raise specific Error",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                # Use unequal spaced template as broken mask
                TEST_TEMPLATE_UNEQUAL_SPACING,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
            )

        # test searches raise correct errors
        for param in ["search_x", "search_y", "search_z"]:
            with self.assertRaises(
                ValueError, msg="Invalid start index in search should raise ValueError"
            ):
                TMJob(
                    "0",
                    10,
                    TEST_TOMOGRAM,
                    TEST_TEMPLATE,
                    TEST_MASK,
                    TEST_DATA_DIR,
                    ts_metadata=TS_METADATA,
                    voxel_size=1.0,
                    **{param: [-10, 100]},
                )
            with self.assertRaises(
                ValueError, msg="Invalid start index in search should raise ValueError"
            ):
                TMJob(
                    "0",
                    10,
                    TEST_TOMOGRAM,
                    TEST_TEMPLATE,
                    TEST_MASK,
                    TEST_DATA_DIR,
                    ts_metadata=TS_METADATA,
                    voxel_size=1.0,
                    **{param: [110, 130]},
                )
            with self.assertRaises(
                ValueError, msg="Invalid end index in search should raise ValueError"
            ):
                TMJob(
                    "0",
                    10,
                    TEST_TOMOGRAM,
                    TEST_TEMPLATE,
                    TEST_MASK,
                    TEST_DATA_DIR,
                    ts_metadata=TS_METADATA,
                    voxel_size=1.0,
                    **{param: [0, 120]},
                )
        # Test broken angle input
        with self.assertRaisesRegex(TMJobError, "Invalid angular search"):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment="1.2.3",
                voxel_size=1.0,
            )

        # Test broken template mask
        with self.assertRaisesRegex(ValueError, str(TEST_BROKEN_TOMOGRAM_MASK)):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
                tomogram_mask=TEST_BROKEN_TOMOGRAM_MASK,
            )
        # Test tomogram mask without values inside the search volume
        with self.assertRaisesRegex(ValueError, "inside the search volume"):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
                search_x=[0, 50],
                tomogram_mask=TEST_EXTRACTION_MASK_INSIDE,
            )
        # Test wrong size template mask
        with self.assertRaisesRegex(ValueError, str(TOMO_SHAPE)):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
                tomogram_mask=TEST_WRONG_SIZE_TOMO_MASK,
            )
        # Test non-cubic template
        with self.assertRaisesRegex(
            ValueError,
            "not cubic",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE_NOT_CUBIC,
                TEST_MASK_NOT_CUBIC,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
            )
        # Test template mask mismatch
        with self.assertRaisesRegex(
            ValueError,
            rf"{TEMPLATE_SIZE, TEMPLATE_SIZE, TEMPLATE_SIZE}"
            ".*"
            rf"{TEMPLATE_SIZE - 1, TEMPLATE_SIZE - 1, TEMPLATE_SIZE - 1}",
        ):
            TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK_WRONG_SIZE,
                TEST_DATA_DIR,
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
            )
        # Test negative or zero voxel size
        for voxel_size in [0, -1.0]:
            with self.assertRaisesRegex(ValueError, "Invalid voxel size"):
                TMJob(
                    "0",
                    10,
                    TEST_TOMOGRAM,
                    TEST_TEMPLATE,
                    TEST_MASK,
                    TEST_DATA_DIR,
                    ts_metadata=TS_METADATA,
                    voxel_size=voxel_size,
                )

        # Test error double splitting the same job
        job_rot = self.job.copy()
        job_vol = self.job.copy()
        self.assertEqual(len(job_rot.sub_jobs), 0)
        self.assertEqual(len(job_vol.sub_jobs), 0)
        # do initial splits
        _ = job_rot.split_rotation_search(2)
        _ = job_vol.split_volume_search((2, 2, 2))
        self.assertNotEqual(len(job_rot.sub_jobs), 0)
        self.assertNotEqual(len(job_vol.sub_jobs), 0)

        # Now make sure that both jobs on any other split
        for job in [job_rot, job_vol]:
            with self.assertRaisesRegex(TMJobError, "already has subjobs"):
                job.split_rotation_search(2)
            with self.assertRaisesRegex(TMJobError, "already has subjobs"):
                job.split_volume_search((2, 2, 2))

    def test_tm_job_copy(self):
        copy = self.job.copy()
        self.assertIsNot(
            self.job, copy, msg="Copying the job should create a new object."
        )
        self.assertEqual(
            TOMO_SHAPE,
            copy.tomo_shape,
            msg="Tomogram shape not correct in job, perhaps transpose issue?",
        )

    def test_filter_caching(self):
        job = self.job.copy()
        # make sure cache is empty
        self.assertIs(job._tomogram_filter, None)
        self.assertIs(job._template_filter, None)

        # make sure asking for either tomogram- or template-filter fills the cache
        # for both
        self.assertIsNot(job.tomogram_filter, None)
        self.assertIsNot(job._tomogram_filter, None)
        self.assertIsNot(job._template_filter, None)

        # reset and repeat for template filter
        job._tomogram_filter = None
        job._template_filter = None
        self.assertIsNot(job.template_filter, None)
        self.assertIsNot(job._tomogram_filter, None)
        self.assertIsNot(job._template_filter, None)

        # make sure they are copied over (for splitting)
        job2 = job.copy()
        self.assertIsNot(job2._tomogram_filter, None)
        self.assertIsNot(job2._template_filter, None)

        # make sure we can still json dump
        with NamedTemporaryFile(suffix=".json") as temp:
            job.write_to_json(pathlib.Path(temp.name))

    def test_filtered_tomogram_generated_once(self):
        # the (expensive) full tomogram filtering should happen exactly once, no
        # matter how many times / ways the job gets split, and the result should be
        # shared by every resulting sub job
        job = self.job.copy()
        self.assertIsNone(job.filtered_tomogram_path)

        with patch(
            "pytom_tm.tmjob.write_mrc", side_effect=write_mrc
        ) as mocked_write_mrc:
            sub_jobs = job.split_volume_search((2, 2, 1))
            for x in sub_jobs:
                x.split_rotation_search(2)

        filtered_tomogram_writes = [
            call.args[0]
            for call in mocked_write_mrc.call_args_list
            if str(call.args[0]).endswith("_filtered_tomogram.mrc")
        ]
        self.assertEqual(
            len(filtered_tomogram_writes),
            1,
            msg="the filtered tomogram should only be generated once, even though "
            "the job was split both by volume and (per subvolume) by rotation",
        )

        self.assertIsNotNone(job.filtered_tomogram_path)
        self.assertTrue(job.filtered_tomogram_path.exists())
        for x in sub_jobs:
            for sub_x in x.sub_jobs:
                self.assertEqual(
                    sub_x.filtered_tomogram_path,
                    job.filtered_tomogram_path,
                    msg="sub jobs should share the same filtered tomogram file",
                )

    def test_tm_job_weighting_options(self):
        # run with all options
        metadata = TiltSeriesMetaData(
            tilt_angles=TILT_ANGLES,
            dose_accumulation=ACCUMULATED_DOSE,
            ctf_data=CTF_PARAMS,
            defocus_handedness=1,
            per_tilt_weighting=True,
        )
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=metadata,
            angle_increment=90.00,
            voxel_size=1.0,
            low_pass=10,
            high_pass=100,
            whiten_spectrum=True,
        )
        score, _angle = job.start_job(0, return_volumes=True)
        self.assertEqual(
            score.shape, job.tomo_shape, msg="TMJob with all options failed"
        )

        # run with only tilt weighting
        # (in test_weights different options are tested for create_wedge)
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=metadata,
            angle_increment=90.00,
            voxel_size=1.0,
        )
        score, _angle = job.start_job(0, return_volumes=True)
        self.assertEqual(
            score.shape, job.tomo_shape, msg="TMJob with only wedge creation failed"
        )

        # run with only bandpass (in test_weights bandpass option are tested)
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=90.00,
            voxel_size=1.0,
            low_pass=10,
            high_pass=100,
        )
        score, _angle = job.start_job(0, return_volumes=True)
        self.assertEqual(
            score.shape, job.tomo_shape, msg="TMJob with only band-pass failed"
        )

        # run with only spectrum whitening
        # (in test_weights the whitening filter is tested)
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=90.00,
            voxel_size=1.0,
            whiten_spectrum=True,
        )
        score, _angle = job.start_job(0, return_volumes=True)
        self.assertEqual(
            score.shape, job.tomo_shape, msg="TMJob with only whitening filter failed"
        )

        # load the whitening filter from previous job to compare against
        whitening_filter = np.load(TEST_WHITENING_FILTER)
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=90.00,
            voxel_size=1.0,
            whiten_spectrum=True,
            search_z=[0, 30],
        )
        new_whitening_filter = np.load(TEST_WHITENING_FILTER)
        self.assertNotEqual(
            whitening_filter.shape,
            new_whitening_filter.shape,
            msg="After reducing the search region below the default estimation "
            "patch size the whitening filter should have less sampling points",
        )
        self.assertEqual(
            new_whitening_filter.shape,
            (min(64, min(job.search_size)) // 2 + 1,),
            msg="The whitening filter does not have the expected size, it should be "
            "equal (x // 2) + 1, where x is min(64, smallest search box dimension).",
        )

        # TMJob with none of these weighting options is tested in all other runs
        # in this file.

    def test_tm_job_mirror_and_invert_template(self):
        # The final score map is a max-projection over all searched rotations, which
        # is not linear in the template values: negating the template does not simply
        # negate the resulting max-projected score map. To verify the (linear) effect
        # of --invert-template-contrast in isolation, restrict the angular search to
        # a single, fixed rotation so the max-projection has only one candidate.
        single_angle_search = TEST_DATA_DIR.joinpath("single_angle_search.txt")
        np.savetxt(single_angle_search, np.zeros((1, 3)))

        baseline_job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=single_angle_search,
            voxel_size=1.0,
        )
        self.assertFalse(baseline_job.mirror_template)
        self.assertFalse(baseline_job.invert_template_contrast)
        baseline_score, _ = baseline_job.start_job(0, return_volumes=True)

        # inverting the template contrast should negate the (normalized) score map
        inverted_job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=single_angle_search,
            voxel_size=1.0,
            invert_template_contrast=True,
        )
        inverted_score, _ = inverted_job.start_job(0, return_volumes=True)
        np.testing.assert_allclose(
            inverted_score,
            -baseline_score,
            atol=1e-5,
            err_msg="--invert-template-contrast should negate the score map",
        )

        # mirroring the template (and mask) on-the-fly should give the same result
        # as pre-flipping the template and mask MRC files on disk
        mirrored_template_path = TEST_DATA_DIR.joinpath("template_mirrored.mrc")
        mirrored_mask_path = TEST_DATA_DIR.joinpath("mask_mirrored.mrc")
        write_mrc(mirrored_template_path, np.flip(read_mrc(TEST_TEMPLATE), axis=0), 1.0)
        write_mrc(mirrored_mask_path, np.flip(read_mrc(TEST_MASK), axis=0), 1.0)

        pre_mirrored_job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            mirrored_template_path,
            mirrored_mask_path,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
        )
        pre_mirrored_score, _ = pre_mirrored_job.start_job(0, return_volumes=True)

        on_the_fly_mirrored_job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            mirror_template=True,
        )
        on_the_fly_mirrored_score, _ = on_the_fly_mirrored_job.start_job(
            0, return_volumes=True
        )
        np.testing.assert_allclose(
            on_the_fly_mirrored_score,
            pre_mirrored_score,
            atol=1e-5,
            err_msg="--mirror-template should match matching against a pre-flipped "
            "template and mask",
        )

    def test_load_json_to_tmjob(self):
        # check base job loading
        job = load_json_to_tmjob(TEST_JOB_JSON)
        self.assertIsInstance(
            job, TMJob, msg="TMJob could not be properly loaded from disk."
        )
        self.assertFalse(
            job.mirror_template,
            msg="mirror_template should default to False for backward compatible "
            "loading of jobs written before this option existed",
        )
        self.assertFalse(
            job.invert_template_contrast,
            msg="invert_template_contrast should default to False for backward "
            "compatible loading of jobs written before this option existed",
        )

        # check mirror_template/invert_template_contrast round-trip through json
        job.mirror_template = True
        job.invert_template_contrast = True
        round_trip_json = TEST_DATA_DIR.joinpath("job_mirror_invert.json")
        job.write_to_json(round_trip_json)
        round_trip_job = load_json_to_tmjob(round_trip_json)
        self.assertTrue(round_trip_job.mirror_template)
        self.assertTrue(round_trip_job.invert_template_contrast)

        # check job loading and preventing whitening filter recalculation
        with self.assertNoLogs(logger="pytom_tm", level="INFO"):
            _ = load_json_to_tmjob(TEST_JOB_JSON_WHITENING, load_for_extraction=True)
        with self.assertLogs(logger="pytom_tm", level="INFO") as cm:
            _ = load_json_to_tmjob(TEST_JOB_JSON_WHITENING, load_for_extraction=False)
        self.assertIn("Estimating whitening filter...", "".join(cm.output))

        # test dataclass loading
        metadata = TS_METADATA.replace(tilt_angles=TILT_ANGLES, ctf_data=CTF_PARAMS)
        job.ts_metadata = metadata
        json_location = TEST_DATA_DIR.joinpath("job_dataclass.json")
        job.write_to_json(json_location)

        load_job = load_json_to_tmjob(json_location)
        for ctf1, ctf2 in zip(job.ts_metadata.ctf_data, load_job.ts_metadata.ctf_data):
            self.assertIs(type(ctf1), type(ctf2))
            self.assertIs(type(ctf1), CtfData)
            self.assertEqual(ctf1, ctf2)

        # turn current job into 0.10.0 job with ctf dict instead of dataclass
        job.ctf_data = []
        for ctf in CTF_PARAMS:
            job.ctf_data.append(asdict(ctf))
            del job.ctf_data[-1]["phase_shift_deg"]
        job.write_to_json(TEST_JOB_OLD_VERSION)

        # test backward compatibility with the update to 0.11.0
        job = load_json_to_tmjob(TEST_JOB_OLD_VERSION)
        for ctf in job.ts_metadata.ctf_data:
            self.assertIs(type(ctf), CtfData)
            self.assertEqual(ctf.phase_shift_deg, 0.0)

        # test backwards compatibility with the update on 0.12.0
        # no tilt series dataclass
        job = load_json_to_tmjob(TEST_JOB_JSON)
        # remove the ts_metadata and populate the old fields
        metadata = job.__dict__.pop("ts_metadata")
        job.tilt_angles = metadata.tilt_angles
        job.ctf_data = metadata.ctf_data
        job.dose_accumulation = metadata.dose_accumulation
        job.tilt_weighting = metadata.per_tilt_weighting
        job.write_to_json(TEST_JOB_NO_TS_MD)

        job2 = load_json_to_tmjob(TEST_JOB_NO_TS_MD)
        self.assertIs(type(job2.ts_metadata), TiltSeriesMetaData)
        self.assertEqual(job2.ts_metadata, metadata)

        # Now test proper subclassing
        job.metadata = {"relion5_binning": 1.0, "relion5_ts_ps": 2.0}
        job.write_to_json(TEST_JOB_NO_TS_MD)
        job2 = load_json_to_tmjob(TEST_JOB_NO_TS_MD)
        self.assertIs(type(job2.ts_metadata), RelionTiltSeriesMetaData)

        # test that tomo_ids are properly when loading jobs that refer symlinks
        # see issue 314
        job = load_json_to_tmjob(TEST_JOB_SYMLINK_JSON)
        self.assertEqual(job.tomo_id, "margomot")

    def test_custom_angular_search(self):
        with TemporaryDirectory() as data_dir:
            data_dir = pathlib.Path(data_dir)
            job = TMJob(
                "0",
                10,
                TEST_TOMOGRAM,
                TEST_TEMPLATE,
                TEST_MASK,
                data_dir,
                ts_metadata=TS_METADATA,
                angle_increment=TEST_CUSTOM_ANGULAR_SEARCH,
                voxel_size=1.0,
            )
            self.assertEqual(
                job.rotation_file,
                TEST_CUSTOM_ANGULAR_SEARCH,
                msg="Passing a custom angular search file to TMJob failed.",
            )

            # Also test extraction works with custom angle file

            scores, angles = job.start_job(0, return_volumes=True)
            write_mrc(data_dir / "tomogram_scores.mrc", scores, job.voxel_size)
            write_mrc(data_dir / "tomogram_angles.mrc", angles, job.voxel_size)
            _df, scores = extract_particles(
                job, 100, particle_diameter=10, create_plot=False
            )
            self.assertNotEqual(
                len(scores), 0, msg="Here we expect to get some annotations."
            )

    def test_tm_job_split_volume(self):
        # Splitting the volume into smaller boxes than the template
        # should not raise an error
        _ = self.job.split_volume_search((10, 3, 2))
        # Reset
        self.job.sub_jobs = []
        # Make sure that asking for more splits than pixels results in
        # just a pixel number of jobs
        with self.assertWarnsRegex(RuntimeWarning, "More splits than pixels"):
            self.job.split_volume_search((TOMO_SHAPE[0] + 42, 1, 1))
        self.assertEqual(len(self.job.sub_jobs), TOMO_SHAPE[0])
        # Reset
        self.job.sub_jobs = []
        # Negative splits should fail
        with self.assertRaisesRegex(RuntimeError, "splits=-42"):
            self.job.split_volume_search((-42, 1, 1))
        sub_jobs = self.job.split_volume_search((2, 3, 2))
        stats = []
        for x in sub_jobs:
            stats.append(x.start_job(0))
            job_scores = TEST_DATA_DIR.joinpath(f"tomogram_scores_{x.job_key}.mrc")
            job_angles = TEST_DATA_DIR.joinpath(f"tomogram_angles_{x.job_key}.mrc")
            self.assertTrue(
                job_scores.exists(), msg="Expected output from job does not exist."
            )
            self.assertTrue(
                job_angles.exists(), msg="Expected output from job does not exist."
            )
        score, angle = self.job.merge_sub_jobs(stats)
        ind = np.unravel_index(score.argmax(), score.shape)

        self.assertTrue(score.max() > 0.931, msg="lcc max value lower than expected")
        self.assertEqual(ANGLE_ID, angle[ind])
        self.assertSequenceEqual(LOCATION, ind)

        # Small difference in the edge regions of the split dimension. This is because
        # the cross correlation function is not well defined in the boundary area, only
        # a small part of the template is correlated here (and we are not really
        # interested in it). Probably the inaccuracy in this area becomes more apparent
        # when splitting into subvolumes due to a smaller number of sampling points in
        # Fourier space.
        ok_region = slice(TEMPLATE_SIZE // 2, -TEMPLATE_SIZE // 2)
        score_diff = np.abs(
            score[ok_region, ok_region, ok_region]
            - read_mrc(TEST_SCORES)[ok_region, ok_region, ok_region]
        ).sum()

        self.assertAlmostEqual(
            score_diff, 0, places=1, msg="score diff should not be larger than 0.01"
        )
        # There is some race condition that sometimes gives
        # a different angle for 1 specific point.
        # This point is deterministic but different per machine
        # We suspect it has something to do with the FFT padding
        # See https://github.com/SBC-Utrecht/pytom-match-pick/pull/163

        # angle_diff = np.abs(
        #    angle[ok_region, ok_region, ok_region] -
        #    read_mrc(TEST_ANGLES)[ok_region, ok_region, ok_region]
        #    ).sum()

        # self.assertAlmostEqual(angle_diff, 0, places=1,
        #    msg='angle diff should not change')

        # get search statistics before and after splitting
        split_stats = self.job.job_stats
        reference_stats = load_json_to_tmjob(TEST_JOB_JSON).job_stats
        self.assertEqual(
            split_stats["search_space"],
            reference_stats["search_space"],
            msg="Search space should remain identical upon subvolume splitting.",
        )
        self.assertAlmostEqual(
            split_stats["std"],
            reference_stats["std"],
            places=3,
            msg="Standard deviation over template matching with subvolume splitting "
            "should be almost identical.",
        )

    def test_splitting_with_tomogram_mask(self):
        job = self.job.copy()
        job.tomogram_mask = TEST_EXTRACTION_MASK_INSIDE
        job.split_volume_search((10, 10, 10))
        self.assertLess(len(job.sub_jobs), 10 * 10 * 10)

        # When the search is restricted along x, y or z the mask should be read at the
        # position of each subvolume in the tomogram: the mask has values from 70 to
        # 90 in x, which is in the last two of the three subvolumes.
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            search_x=[40, 100],
            tomogram_mask=TEST_EXTRACTION_MASK_INSIDE,
        )
        sub_jobs = job.split_volume_search((3, 1, 1))
        self.assertEqual(len(sub_jobs), 2)
        for sub_job in sub_jobs:
            # start and end in the tomogram of the data unique to this subvolume
            start = sub_job.search_origin[0] + sub_job.sub_start[0]
            end = start + sub_job.sub_step[0]
            self.assertTrue(
                start < 90 and end > 70,
                msg="a subvolume without tomogram mask values was not skipped",
            )

    def test_splitting_shrinks_to_tomogram_mask(self):
        # Only positions inside the tomogram mask need a score, so a subvolume is
        # shrunk to the bounding box of the mask inside its unique data points,
        # extended by the template overhang. The mask has values in
        # [70:90, 15:35, 30:50], which this split cuts in two along y.
        overhang = sum(divmod(TEMPLATE_SIZE, 2))
        mask = read_mrc(TEST_EXTRACTION_MASK_INSIDE) > 0
        job = self.job.copy()
        job.tomogram_mask = TEST_EXTRACTION_MASK_INSIDE
        sub_jobs = job.split_volume_search((2, 4, 1))
        self.assertEqual(len(sub_jobs), 2)

        covered = np.zeros(TOMO_SHAPE, dtype=int)
        for sub_job in sub_jobs:
            unique = tuple(
                slice(start, start + step)
                for start, step in zip(sub_job.whole_start, sub_job.sub_step)
            )
            covered[unique] += 1
            for axis in range(3):
                other_axes = tuple(i for i in range(3) if i != axis)
                profile = mask[unique].any(axis=other_axes)
                self.assertTrue(
                    profile[0] and profile[-1],
                    msg="unique data points of a subvolume should be the bounding box "
                    "of the tomogram mask inside it",
                )
                # the data extends by the overhang on both sides of the unique data
                # points (the mask is not close to a border of the tomogram)
                self.assertEqual(sub_job.sub_start[axis], overhang)
                self.assertEqual(
                    sub_job.search_size[axis], sub_job.sub_step[axis] + 2 * overhang
                )
                self.assertEqual(
                    sub_job.search_origin[axis] + sub_job.sub_start[axis],
                    sub_job.whole_start[axis],
                )
        self.assertTrue(
            np.all(covered[mask] == 1),
            msg="every position in the tomogram mask should be unique to one subvolume",
        )
        self.assertEqual(
            covered.sum(),
            mask.sum(),
            msg="the subvolumes should not score positions outside the bounding box "
            "of the tomogram mask",
        )

        # the scores inside the mask should be the same as for the full tomogram
        stats = [sub_job.start_job(0) for sub_job in sub_jobs]
        score, angle = job.merge_sub_jobs(stats)
        job.clear_filtered_tomogram()
        self.assertEqual(score.shape, TOMO_SHAPE)
        self.assertTrue(
            np.all(np.isneginf(score[covered == 0])),
            msg="positions outside the subvolumes should not have a score",
        )
        score_diff = np.abs(score - read_mrc(TEST_SCORES))[mask].max()
        self.assertLess(
            score_diff,
            1e-4,
            msg="scores inside the tomogram mask should not change when the "
            "subvolumes are shrunk to the mask",
        )
        ind = np.unravel_index(score.argmax(), score.shape)
        self.assertEqual(ANGLE_ID, angle[ind])
        self.assertSequenceEqual(LOCATION, ind)

        # statistics are over the positions that were searched, with the variance of
        # each subvolume weighted by the size of its search
        search_spaces = [s["search_space"] for s in stats]
        self.assertEqual(
            search_spaces,
            [int(np.prod(sub_job.sub_step)) * job.n_rotations for sub_job in sub_jobs],
        )
        self.assertEqual(job.job_stats["search_space"], sum(search_spaces))
        self.assertNotEqual(search_spaces[0], search_spaces[1])
        self.assertAlmostEqual(
            job.job_stats["variance"],
            sum(s["variance"] * s["search_space"] for s in stats) / sum(search_spaces),
            places=10,
        )

        # A subvolume at the border of the search volume has no data to extend into:
        # the mask has values in [95:, :3, 30:50]. Along x and y the mask with its
        # overhang is smaller than the template, so the data is extended away from
        # the border to fit the template.
        tomogram_mask_edge = np.zeros(TOMO_SHAPE, dtype=np.float32)
        tomogram_mask_edge[95:, :3, 30:50] = 1
        write_mrc(TEST_TOMOGRAM_MASK_EDGE, tomogram_mask_edge, 1.0)
        job = self.job.copy()
        job.tomogram_mask = TEST_TOMOGRAM_MASK_EDGE
        sub_jobs = job.split_volume_search((2, 1, 1))
        self.assertEqual(len(sub_jobs), 1)
        sub_job = sub_jobs[0]
        self.assertEqual(
            sub_job.search_origin, (TOMO_SHAPE[0] - TEMPLATE_SIZE, 0, 30 - overhang)
        )
        self.assertEqual(
            sub_job.search_size, (TEMPLATE_SIZE, TEMPLATE_SIZE, 20 + 2 * overhang)
        )
        self.assertEqual(sub_job.whole_start, (95, 0, 30))
        self.assertEqual(
            sub_job.sub_start, (95 - (TOMO_SHAPE[0] - TEMPLATE_SIZE), 0, overhang)
        )
        self.assertEqual(sub_job.sub_step, (5, 3, 20))
        # and it can be searched
        sub_job.start_job(0)
        score, _ = job.merge_sub_jobs()
        job.clear_filtered_tomogram()
        self.assertTrue(np.isfinite(score[tomogram_mask_edge > 0]).all())
        self.assertEqual(np.isfinite(score).sum(), 5 * 3 * 20)

    def test_tomogram_mask_search_box(self):
        # Without search ranges only the bounding box of the tomogram mask is
        # searched, extended by half the template size. The mask has values in
        # [70:90, 15:35, 30:50].
        overhang = sum(divmod(TEMPLATE_SIZE, 2))
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            tomogram_mask=TEST_EXTRACTION_MASK_INSIDE,
        )
        self.assertEqual(
            job.search_origin, [70 - overhang, 15 - overhang, 30 - overhang]
        )
        self.assertEqual(job.search_size, [20 + 2 * overhang] * 3)

        # the box is stored in the job file, so a loaded job searches the same volume
        with NamedTemporaryFile(suffix=".json") as f:
            job.write_to_json(pathlib.Path(f.name))
            loaded_job = load_json_to_tmjob(pathlib.Path(f.name))
        self.assertEqual(loaded_job.search_origin, job.search_origin)
        self.assertEqual(loaded_job.search_size, job.search_size)

        # the scores inside the mask should be the same as for the full tomogram
        score, angle = job.start_job(0, return_volumes=True)
        self.assertEqual(score.shape, tuple(job.search_size))
        box = tuple(
            slice(origin, origin + size)
            for origin, size in zip(job.search_origin, job.search_size)
        )
        inside_mask = read_mrc(TEST_EXTRACTION_MASK_INSIDE)[box] > 0
        score_diff = np.abs(score - read_mrc(TEST_SCORES)[box])[inside_mask].max()
        self.assertLess(
            score_diff,
            1e-4,
            msg="scores inside the tomogram mask should not change when only the "
            "bounding box of the mask is searched",
        )
        ind = np.unravel_index(score.argmax(), score.shape)
        self.assertEqual(ANGLE_ID, angle[ind])
        self.assertSequenceEqual(
            LOCATION, [i + origin for i, origin in zip(ind, job.search_origin)]
        )

        # a search range that is provided is not changed
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            search_x=[0, TOMO_SHAPE[0]],
            search_z=[20, 59],
            tomogram_mask=TEST_EXTRACTION_MASK_INSIDE,
        )
        self.assertEqual(job.search_origin, [0, 15 - overhang, 20])
        self.assertEqual(job.search_size, [TOMO_SHAPE[0], 20 + 2 * overhang, 39])

        # the box should not go outside the tomogram
        tomogram_mask_edge = np.zeros(TOMO_SHAPE, dtype=np.float32)
        tomogram_mask_edge[95:, :3, 30:50] = 1
        write_mrc(TEST_TOMOGRAM_MASK_EDGE, tomogram_mask_edge, 1.0)
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            tomogram_mask=TEST_TOMOGRAM_MASK_EDGE,
        )
        # along x and y the mask with its overhang is smaller than the template, so
        # the box is extended away from the side of the tomogram to fit the template
        self.assertEqual(
            job.search_origin, [TOMO_SHAPE[0] - TEMPLATE_SIZE, 0, 30 - overhang]
        )
        self.assertEqual(
            job.search_size, [TEMPLATE_SIZE, TEMPLATE_SIZE, 20 + 2 * overhang]
        )
        # and it can be searched
        score, _ = job.start_job(0, return_volumes=True)
        self.assertEqual(score.shape, tuple(job.search_size))
        self.assertTrue(np.isfinite(score).all())

    def test_splitting_with_offsets(self):
        # check if subjobs have correct offsets for the main job,
        # the last sub job will have the largest errors
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            search_x=[9, 90],
            search_y=[25, 102],
            search_z=[19, 54],
        )
        # split along each dimension and get only the last sub job
        last_sub_job = job.split_volume_search((2, 3, 2))[-1]
        # Make sure the start of the data + size of the last subjob
        # result in the correct size
        final_size = [
            i + j for i, j in zip(last_sub_job.whole_start, last_sub_job.sub_step)
        ]
        self.assertEqual(
            final_size,
            job.search_size,
            msg="the last subjobs (unique) start position plus its size should equal "
            "the search size of the main job",
        )

    def test_tm_job_split_angles(self):
        sub_jobs = self.job.split_rotation_search(3)
        stats = []
        for x in sub_jobs:
            stats.append(x.start_job(0))
            job_scores = TEST_DATA_DIR.joinpath(f"tomogram_scores_{x.job_key}.mrc")
            job_angles = TEST_DATA_DIR.joinpath(f"tomogram_angles_{x.job_key}.mrc")
            self.assertTrue(
                job_scores.exists(), msg="Expected output from job does not exist."
            )
            self.assertTrue(
                job_angles.exists(), msg="Expected output from job does not exist."
            )
        score, angle = self.job.merge_sub_jobs(stats)
        ind = np.unravel_index(score.argmax(), score.shape)

        self.assertTrue(score.max() > 0.931, msg="lcc max value lower than expected")
        self.assertEqual(ANGLE_ID, angle[ind])
        self.assertSequenceEqual(LOCATION, ind)

        self.assertTrue(
            np.abs(score - read_mrc(TEST_SCORES)).sum() == 0,
            msg="split rotation search should be identical",
        )
        self.assertTrue(
            np.abs(angle - read_mrc(TEST_ANGLES)).sum() == 0,
            msg="split rotation search should be identical",
        )

        # get search statistics before and after splitting
        split_stats = self.job.job_stats
        reference_stats = load_json_to_tmjob(TEST_JOB_JSON).job_stats
        self.assertEqual(
            split_stats["search_space"],
            reference_stats["search_space"],
            msg="Search space should remain identical upon angular search splitting.",
        )
        self.assertAlmostEqual(
            split_stats["std"],
            reference_stats["std"],
            places=6,
            msg="Standard deviation of template matching with angular search split "
            "should be almost identical.",
        )

    def test_tm_job_half_precision(self):
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=TS_METADATA,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=1.0,
            output_dtype=np.float16,
        )
        s, a = job.start_job(0, return_volumes=True)
        self.assertEqual(s.dtype, np.float16)
        self.assertEqual(a.dtype, np.float32)

    def test_extractions(self):
        self.job.tomo_id = "rec_" + self.job.tomo_id
        scores, angles = self.job.start_job(0, return_volumes=True)
        # set the appropriate headers when writing!
        write_mrc(
            TEST_DATA_DIR.joinpath(f"{self.job.tomo_id}_scores.mrc"),
            scores,
            self.job.voxel_size,
        )
        write_mrc(
            TEST_DATA_DIR.joinpath(f"{self.job.tomo_id}_angles.mrc"),
            angles,
            self.job.voxel_size,
        )

        # extract particles after running the job
        _df, scores = extract_particles(
            self.job, 100, particle_diameter=10, create_plot=False
        )
        self.assertNotEqual(
            len(scores), 0, msg="Here we expect to get some annotations."
        )

        # test for log if cutoff is negative
        with self.assertLogs(logger="pytom_tm", level="WARNING") as cm:
            _ = extract_particles(
                self.job, 100, particle_diameter=10, create_plot=False, cut_off=-1
            )
        self.assertNotEqual(
            len(scores), 0, msg="Here we expect to get some annotations."
        )
        self.assertIn("cut-off is smaller than 0", "".join(cm.output))

        # test for particle diameter stuff
        with self.assertRaisesRegex(ValueError, "particle diameter"):
            _ = extract_particles(self.job, 100, create_plot=False)
        job = self.job.copy()
        job.particle_diameter = 10
        with self.assertLogs(logger="pytom_tm", level="INFO") as cm:
            _df, scores = extract_particles(job, 100, create_plot=False)

        self.assertIn("No particle diameter was provided,", "".join(cm.output))

        # extract particles in relion5 style
        df_rel5, scores = extract_particles(
            self.job, 100, particle_diameter=10, create_plot=False, relion5_compat=True
        )
        for column in (
            "rlnCenteredCoordinateXAngst",
            "rlnCenteredCoordinateYAngst",
            "rlnCenteredCoordinateZAngst",
            "rlnTomoName",
            "rlnTomoTiltSeriesPixelSize",
        ):
            self.assertTrue(
                column in df_rel5.columns,
                msg=f"Expected {column} in relion5 dataframe.",
            )
        centered_location = (
            np.array(LOCATION) - (np.array(TOMO_SHAPE) / 2)
        ) * self.job.voxel_size
        diff = np.abs(np.array(df_rel5.iloc[0, 0:3]) - centered_location).sum()
        self.assertEqual(
            diff,
            0,
            msg="relion5 compat mode should return a centered location of the object",
        )
        self.assertNotIn("rec_", df_rel5["rlnTomoName"][0])

        # test extraction mask that does not cover the particle
        _df, scores = extract_particles(
            self.job,
            5,
            100,
            tomogram_mask_path=TEST_EXTRACTION_MASK_OUTSIDE,
            create_plot=False,
        )
        self.assertEqual(
            len(scores),
            0,
            msg="Length of returned list should be 0 after applying mask where the "
            "object is not in the region of interest.",
        )
        # test if the extraction mask can be grabbed from the job instead
        job = self.job.copy()
        job.tomogram_mask = TEST_EXTRACTION_MASK_OUTSIDE
        _df, scores = extract_particles(
            job,
            100,
            particle_diameter=10,
            create_plot=False,
        )
        self.assertEqual(
            len(scores),
            0,
            msg="Length of returned list should be 0 after applying mask where the "
            "object is not in the region of interest.",
        )
        # test if all masks are ignored if ignore_tomogram_mask=True
        # and that a warning is raised
        with self.assertLogs(logger="pytom_tm", level="WARNING") as cm:
            _df, scores = extract_particles(
                job,
                100,
                particle_diameter=10,
                tomogram_mask_path=TEST_EXTRACTION_MASK_OUTSIDE,
                create_plot=False,
                ignore_tomogram_mask=True,
            )
        # Test if expected warning is logged
        for o in cm.output:
            if "Ignoring tomogram mask" in o:
                break
        else:
            # break is not hit
            self.fail("expected warning is not logged")  # pragma: no cover
        self.assertNotEqual(
            len(scores),
            0,
            msg="We would expect some annotations if all tomogram masks are ignored",
        )

        # test mask that covers the particle
        # and should override the one now attached to the job
        _df, scores = extract_particles(
            job,
            100,
            particle_diameter=5,
            tomogram_mask_path=TEST_EXTRACTION_MASK_INSIDE,
            create_plot=False,
        )
        self.assertNotEqual(
            len(scores),
            0,
            msg="We expected a detected particle with a extraction mask that "
            "covers the object.",
        )
        # test extraction mask of int8 dtype:
        job = self.job.copy()
        job.tomogram_mask = TEST_EXTRACTION_MASK_INT8
        _df, scores = extract_particles(
            job,
            100,
            particle_diameter=5,
            create_plot=False,
        )
        self.assertNotEqual(
            len(scores),
            0,
            msg="We expected a detected particle with a extraction mask that "
            "covers the object.",
        )
        # test mask that is the wrong size raises an error
        with self.assertRaisesRegex(ValueError, str(TOMO_SHAPE)):
            _, _ = extract_particles(
                job,
                100,
                particle_diameter=5,
                tomogram_mask_path=TEST_WRONG_SIZE_TOMO_MASK,
                create_plot=False,
            )

        # Also test the raise if it somehow got attached to the job
        job = self.job.copy()
        job.tomogram_mask = TEST_WRONG_SIZE_TOMO_MASK
        with self.assertRaisesRegex(ValueError, str(TOMO_SHAPE)):
            _, _ = extract_particles(
                job,
                5,
                100,
                create_plot=False,
            )

        # Test exraction with tophat filter and plotting
        _df, scores = extract_particles(
            job,
            100,
            particle_diameter=5,
            tomogram_mask_path=TEST_EXTRACTION_MASK_INSIDE,
            create_plot=True,
            tophat_filter=True,
        )
        self.assertNotEqual(
            len(scores),
            0,
            msg="We expected a detected particle with a extraction mask that "
            "covers the object.",
        )
        # We don't look for the plots, they might be skipped if no plotting is available

        # Test raise on faulty stats
        job = self.job.copy()
        for i in [float("inf"), float("nan")]:
            job.job_stats["variance"] = i
            with self.assertRaisesRegex(ValueError, "variance.*NaN or inf"):
                _, _ = extract_particles(
                    job,
                    100,
                    5,
                )

        job = self.job.copy()
        for i in [float("inf"), float("nan")]:
            job.job_stats["std"] = i
            with self.assertRaisesRegex(ValueError, "std.*NaN or inf"):
                _, _ = extract_particles(
                    job,
                    100,
                    5,
                )

    def test_get_defocus_offsets(self):
        ts_metadata = TiltSeriesMetaData(tilt_angles=list(range(-51, 54, 3)))
        x_offset_um = 200 * 13.79 * 1e-4
        z_offset_um = 100 * 13.79 * 1e-4
        defocus_offsets = get_defocus_offsets(x_offset_um, z_offset_um, ts_metadata)
        self.assertEqual(
            len(defocus_offsets),
            len(ts_metadata),
            msg="get_defocus_offsets did not return a list with the same length as "
            "the number of tilt_angles",
        )
        def_metadata = ts_metadata.replace(defocus_handedness=-1)
        defocus_offsets_inverted = get_defocus_offsets(
            x_offset_um, z_offset_um, def_metadata
        )
        # only the offset at the 0 degrees tilt is expected to be identical,
        # so the test checks if exactly one element is the same
        self.assertTrue(
            (defocus_offsets == defocus_offsets_inverted).sum() == 1,
            msg="inverted handedness should have one identical offset",
        )

    def test_running_with_relative_paths(self):
        # test issue #301
        # make sure we can load if we run with relative paths
        # and chdir out of the result dir
        with chdir(TEST_DATA_DIR):
            job = TMJob(
                "0",
                10,
                pathlib.Path(TEST_TOMOGRAM.name),
                pathlib.Path(TEST_TEMPLATE.name),
                pathlib.Path(TEST_MASK.name),
                TEST_DATA_DIR,  # should end up in the expected spot
                ts_metadata=TS_METADATA,
                angle_increment=ANGULAR_SEARCH,
                voxel_size=1.0,
            )
            job.start_job(0, return_volumes=False)
            job.write_to_json("test_issue_301.json")

        job = load_json_to_tmjob(TEST_DATA_DIR / "test_issue_301.json")
        self.assertIsInstance(
            job,
            TMJob,
            msg=(
                "TMJob could not be properly loaded after running "
                "with relative paths and chdir."
            ),
        )

    def test_relion5_metadata_passthrough(self):
        # write relion5 tomogram.star etc
        make_relion5_tomo_stars(TEST_TOMOGRAM.stem, TEST_JOB_RELION5_DIR)
        relion5_tomograms_star = TEST_JOB_RELION5_DIR / "tomogram.star"
        # mimick entry point for this
        (voxel_size, metadata) = parse_relion5_star_data(
            relion5_tomograms_star,
            TEST_TOMOGRAM,
        )
        job = TMJob(
            "0",
            10,
            TEST_TOMOGRAM,
            TEST_TEMPLATE,
            TEST_MASK,
            TEST_DATA_DIR,
            ts_metadata=metadata,
            angle_increment=ANGULAR_SEARCH,
            voxel_size=voxel_size,
        )
        job.start_job(0, return_volumes=False)

        # repeat of relion5 extraction in extraction test above but with better center
        df_rel5, _scores = extract_particles(
            job, 100, particle_diameter=10, create_plot=False, relion5_compat=True
        )
        binning = job.ts_metadata.binning
        voxel_size = job.ts_metadata.tilt_series_pixel_size
        center = (np.array(TOMO_SHAPE) * binning) / 2 - 1
        centered_location = (np.array(LOCATION) * binning - center) * voxel_size
        diff = np.abs(np.array(df_rel5.iloc[0, 0:3]) - centered_location).sum()
        self.assertEqual(
            diff,
            0,
            msg="relion5 compat mode should return a centered location of the object",
        )

        # Redo with a fake bin2
        job_bin2 = job.copy()
        job_metadata2 = job.ts_metadata.replace(binning=2.0)
        job_bin2.ts_metadata = job_metadata2

        df_rel5, _scores = extract_particles(
            job_bin2, 100, particle_diameter=10, create_plot=False, relion5_compat=True
        )
        binning = job_bin2.ts_metadata.binning
        voxel_size = job_bin2.ts_metadata.tilt_series_pixel_size
        center = (np.array(TOMO_SHAPE) * binning) / 2 - 1
        centered_location = (np.array(LOCATION) * binning - center) * voxel_size
        diff = np.abs(np.array(df_rel5.iloc[0, 0:3]) - centered_location).sum()
        self.assertEqual(
            diff,
            0,
            msg="relion5 compat mode should obey binning",
        )
