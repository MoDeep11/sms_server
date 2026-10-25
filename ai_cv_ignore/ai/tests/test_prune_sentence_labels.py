import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'prune_sentence_labels', (Path(__file__).resolve().parents[3] / "ai") / 'scripts/prune_sentence_labels.py')
pruner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pruner)


class PruningTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / 'raw/sentence/keypoints-selected/REAL01'
        self.manifests = self.root / 'manifests'
        self.manifests.mkdir()
        self.labels = self.manifests / 'new friendly labels.txt'
        self.labels.write_text('\n'.join(['곳', '가다'] + [f'기타{i}' for i in range(48)]) + '\n')
        self.samples = {}
        for i, glosses in ((1, ['곳', '가다']), (2, ['곳', '왼쪽'])):
            sample = f'NIA_SL_SEN{i:04d}_REAL01_F'
            folder = self.raw / sample
            folder.mkdir(parents=True)
            (folder / f'{sample}_000000000000_keypoints.json').write_text('{}')
            self.samples[sample] = {'glosses': glosses}
        self.report = self.manifests / 'sentence-real01-all-angles-extraction.json'
        self.report.write_text(json.dumps(dict(extraction_complete=True, samples=self.samples)))
        self.archive = self.root / 'raw/sentence/keypoints-archives/REAL01.tar.zst'
        self.archive.parent.mkdir()
        self.archive.write_bytes(b'untouched-backup')

    def test_preview_does_not_delete_and_apply_keeps_whole_allowed_sentence(self):
        original_report = self.report.read_bytes()
        plan = pruner.build_plan(self.root)
        self.assertEqual(plan['summary']['keep_angle_samples'], 1)
        self.assertEqual(plan['summary']['delete_angle_samples'], 1)
        self.assertEqual(len(list(self.raw.iterdir())), 2)
        result = pruner.apply_plan(plan)
        self.assertEqual(result['deleted_angle_samples'], 1)
        self.assertTrue((self.raw / 'NIA_SL_SEN0001_REAL01_F').is_dir())
        self.assertFalse((self.raw / 'NIA_SL_SEN0002_REAL01_F').exists())
        self.assertEqual(self.report.read_bytes(), original_report)
        self.assertEqual(self.archive.read_bytes(), b'untouched-backup')

    def test_unknown_sample_blocks_all_deletion(self):
        (self.raw / 'NIA_SL_SEN9999_REAL01_F').mkdir()
        plan = pruner.build_plan(self.root)
        with self.assertRaisesRegex(ValueError, 'unknown paths'):
            pruner.apply_plan(plan)
        self.assertTrue((self.raw / 'NIA_SL_SEN0002_REAL01_F').exists())

    def test_changed_vocabulary_blocks_stale_plan(self):
        plan = pruner.build_plan(self.root)
        self.labels.write_text(self.labels.read_text().replace('가다', '오다'))
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            pruner.apply_plan(plan)
        self.assertEqual(len(list(self.raw.iterdir())), 2)

    def test_non_frame_file_in_target_blocks_deletion(self):
        (self.raw / 'NIA_SL_SEN0002_REAL01_F/notes.txt').write_text('keep this note')
        plan = pruner.build_plan(self.root)
        with self.assertRaisesRegex(ValueError, 'unexpected file'):
            pruner.apply_plan(plan)
        self.assertTrue((self.raw / 'NIA_SL_SEN0002_REAL01_F/notes.txt').exists())

    def test_edited_plan_cannot_add_deletion_targets(self):
        plan = pruner.build_plan(self.root)
        plan['decisions'][0]['keep'] = False
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            pruner.apply_plan(plan)
        self.assertEqual(len(list(self.raw.iterdir())), 2)

    def test_all_signer_mode_reports_missing_people_and_blocks_deletion(self):
        plan = pruner.build_plan(self.root)
        self.assertEqual(plan['summary']['present_signers'], ['REAL01'])
        self.assertEqual(len(plan['summary']['missing_signers']), 17)
        with self.assertRaisesRegex(ValueError, 'not all REAL01..REAL18'):
            pruner.apply_plan(plan, require_all_signers=True)
        self.assertEqual(len(list(self.raw.iterdir())), 2)


if __name__ == '__main__':
    unittest.main()
