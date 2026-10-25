import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'archive_sentence_keypoints', (Path(__file__).resolve().parents[3] / "ai") / 'scripts/archive_sentence_keypoints.py')
archiver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archiver)


@unittest.skipUnless(shutil.which('zstd') and shutil.which('tar'), 'requires tar and zstd')
class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'raw/sentence/keypoints-selected/REAL01'
        sample = 'NIA_SL_SEN0001_REAL01_F'
        clip = self.source / sample
        clip.mkdir(parents=True)
        for number in range(3):
            (clip / f'{sample}_{number:012d}_keypoints.json').write_text('{"frame":123}')
        self.report = self.root / 'manifests/sentence-real01-all-angles-extraction.json'
        self.report.parent.mkdir()
        self.report.write_text(json.dumps(dict(extraction_complete=True, zip_signers=['REAL01'],
            selected_frames=3, selected_bytes=39, selected_allocated_bytes=12288,
            samples={sample: {}})))

    def test_verify_then_delete_and_resume(self):
        result = archiver.pack_one(self.root, 1, delete_sources=True, reserve_gb=0)
        self.assertTrue(result['verified'])
        self.assertTrue(result['raw_removed'])
        self.assertFalse(self.source.exists())
        archive = Path(result['archive'])
        self.assertEqual(archiver.sha256(archive), result['archive_sha256'])
        self.assertTrue(self.report.exists())
        again = archiver.pack_one(self.root, 1, delete_sources=True, reserve_gb=0)
        self.assertEqual(again['archive_sha256'], result['archive_sha256'])

    def test_changed_original_content_is_detected(self):
        files = archiver.inventory(self.source)
        archive = self.root / 'test.tar.zst'
        archiver.create_archive(self.source, archive)
        next(self.source.rglob('*.json')).write_text('{"frame":456}')
        with self.assertRaisesRegex(ValueError, 'content mismatch'):
            archiver.verify_archive(archive, self.source, files)
        self.assertTrue(self.source.exists())

    def test_report_mismatch_never_deletes_source(self):
        report = json.loads(self.report.read_text())
        report['selected_frames'] = 4
        self.report.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'source does not match'):
            archiver.pack_one(self.root, 1, delete_sources=True, reserve_gb=0)
        self.assertTrue(self.source.exists())

    def test_archive_missing_source_file_is_detected(self):
        original = next(self.source.rglob('*.json'))
        saved = original.read_bytes()
        original.unlink()
        archive = self.root / 'incomplete.tar.zst'
        archiver.create_archive(self.source, archive)
        original.write_bytes(saved)
        with self.assertRaisesRegex(ValueError, 'archive missing'):
            archiver.verify_archive(archive, self.source, archiver.inventory(self.source))
        self.assertTrue(self.source.exists())


if __name__ == '__main__':
    unittest.main()
