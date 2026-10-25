import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZIP_STORED, ZipFile

spec = importlib.util.spec_from_file_location(
    'sentence_keypoint_selection',
    (Path(__file__).resolve().parents[3] / "ai") / 'src/cv_pipeline/select_sentence_keypoints.py',
)
selection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selection)
run = selection.run


class SentenceSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.meta = self.root / 'metadata'
        self.meta.mkdir()
        self.labels = self.root / 'labels.txt'
        self.labels.write_text('병원\n가다\n눈\n팔\n찔리다\n다리\n')
        self.zip = self.root / 'input.zip'
        self.out = self.root / 'out'
        for i, glosses in enumerate((['병원', '가다'], ['병원', '예외'], ['눈', '가다'], ['다리', '가다']), 1):
            doc = {'metaData': {'duration': 2}, 'data': [
                {'start': n * .5, 'end': n * .5 + .4, 'attributes': [{'name': t}]}
                for n, t in enumerate(glosses)]}
            (self.meta / f'NIA_SL_SEN{i:04d}_REAL01_F_morpheme.json').write_text(json.dumps(doc))
        with ZipFile(self.zip, 'w', compression=ZIP_STORED) as z:
            for i in range(1, 5):
                for angle in 'FL':
                    for frame in range(2):
                        # Deliberately hostile archive directory; never used as output path.
                        z.writestr(f'../../NIA_SL_SEN{i:04d}_REAL01_{angle}_{frame:012d}_keypoints.json', '{}')

    def call(self, **kwargs):
        return run(self.zip, self.meta, [self.labels], self.out, reserve_gb=0, **kwargs)

    def test_default_dry_run_keeps_whole_sentence_and_blocks_unreviewed_meanings(self):
        report = self.call()
        self.assertTrue(report['ready'])
        self.assertEqual(report['selected_clips'], 1)
        self.assertEqual(report['selected_frames'], 2)
        self.assertEqual(report['rejection_counts'], {'oov': 1, 'semantic_review_required': 1, 'excluded_label': 1})
        self.assertFalse(self.out.exists())

    def test_extract_safe_paths_resume_crc_and_refuse_overwrite(self):
        report = self.call(extract=True)
        self.assertEqual(report['written_frames'], 2)
        self.assertEqual(len(list(self.out.rglob('*.json'))), 2)
        report = self.call(extract=True)
        self.assertEqual(report['verified_existing_frames'], 2)
        next(self.out.rglob('*.json')).write_text('[]')  # same length, different CRC
        with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
            self.call(extract=True)

    def test_review_unlocks_ambiguous_sample_but_never_leg(self):
        report = self.call(reviewed={'NIA_SL_SEN0003_REAL01_F', 'NIA_SL_SEN0004_REAL01_F'})
        self.assertEqual(report['selected_clips'], 2)
        self.assertNotIn('다리', report['allowed_labels'])

    def test_multiple_views_use_their_own_annotations(self):
        original = self.meta / 'NIA_SL_SEN0001_REAL01_F_morpheme.json'
        (self.meta / 'NIA_SL_SEN0001_REAL01_L_morpheme.json').write_bytes(original.read_bytes())
        report = self.call(angles=('F', 'L'), extract=True)
        self.assertTrue(report['extraction_complete'])
        self.assertEqual(report['selected_angle_counts'], {'F': 1, 'L': 1})
        self.assertEqual(report['selected_utterance_groups'], 1)
        self.assertEqual(report['written_frames'], 4)
        self.assertEqual(len(list(self.out.rglob('*.json'))), 4)

    def test_missing_requested_view_blocks_extraction(self):
        report = self.call(angles=('D', 'F'), extract=True)
        self.assertFalse(report['ready'])
        self.assertEqual(report['missing_requested_angles'], ['D'])
        self.assertFalse(self.out.exists())

    def test_duplicate_semantic_annotation_is_rejected(self):
        original = self.meta / 'NIA_SL_SEN0001_REAL01_F_morpheme.json'
        (self.meta / 'NIA_SL_SEN0001_REAL01_U_F_morpheme.json').write_bytes(original.read_bytes())
        with self.assertRaisesRegex(ValueError, 'duplicate normalized annotation'):
            self.call()

    def test_missing_and_gapped_frames_prevent_extraction(self):
        with ZipFile(self.zip, 'w') as z:
            for index in [0, 2]:
                z.writestr(f'NIA_SL_SEN0001_REAL01_F_{index:012d}_keypoints.json', '{}')
        report = self.call(extract=True)
        self.assertFalse(report['ready'])
        self.assertEqual(report['incomplete_clips'], ['NIA_SL_SEN0001_REAL01_F'])
        self.assertFalse(self.out.exists())

    def test_disk_space_guard(self):
        with patch.object(selection.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 0})()):
            report = self.call(extract=True)
        self.assertFalse(report['space_ok'])
        self.assertFalse(self.out.exists())

    def test_default_reserve_requires_ten_gb_after_extraction(self):
        for free, expected in ((10_000_008_191, False), (10_000_008_192, True)):
            with self.subTest(free=free):
                with patch.object(selection.shutil, 'disk_usage', return_value=type('Usage', (), {'free': free})()):
                    report = run(self.zip, self.meta, [self.labels], self.out)
                self.assertEqual(report['reserved_free_bytes'], 10_000_000_000)
                self.assertEqual(report['space_ok'], expected)

    def test_gap_is_quarantined_without_blocking_other_complete_sentences(self):
        with ZipFile(self.zip, 'w') as z:
            for sample, indices in ((1, [0, 2]), (3, [0, 1])):
                for index in indices:
                    z.writestr(f'NIA_SL_SEN{sample:04d}_REAL01_F_{index:012d}_keypoints.json', '{}')
        report = self.call(reviewed={'NIA_SL_SEN0003_REAL01_F'})
        self.assertTrue(report['ready'])
        self.assertEqual(report['selected_clips'], 1)
        self.assertEqual(report['rejection_counts']['frame_index_gap'], 1)

    def test_corrupted_zip_member_is_not_committed(self):
        with ZipFile(self.zip) as z:
            info = z.infolist()[0]
            offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
        with self.zip.open('r+b') as handle:
            handle.seek(offset)
            handle.write(b'!')
        with self.assertRaises(BadZipFile):
            self.call(extract=True)
        self.assertEqual(list(self.out.rglob('*.json')), [])
        self.assertEqual(list(self.out.rglob('*.partial')), [])


if __name__ == '__main__':
    unittest.main()
