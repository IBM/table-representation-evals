"""Publication completeness, privacy, and archive integrity without model assets."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('static_demo', Path(__file__).resolve().parents[1] / 'scripts/static_demo.py')
static = importlib.util.module_from_spec(spec)
spec.loader.exec_module(static)


class StaticPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest = {'schema_version': '1.0', 'mode': 'precomputed', 'scenarios': [{'id': 'example'}],
                         'runs': [{'id': 'run-1', 'scenario_id': 'example', 'featured': True}],
                         'experiments': [{'id': 'comparison-1'}], 'files': {}, 'routes': {}}
        self.write('scenario.json', {'id': 'example'}, '/api/scenarios/example')
        self.write('run.json', {'id': 'run-1', 'scenario_id': 'example', 'status': 'completed', 'results': [{'score': 0.123456789}]},
                   '/api/runs/run-1', '/api/runs/run-1/export')
        self.write('report.json', {'id': 'comparison-1', 'status': 'completed', 'coverage': {'planned': 1},
                                  'cases': [{'run_id': 'run-1'}]}, '/api/experiments/comparison-1')
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, value, *routes):
        content = static.encoded(value)
        (self.root / name).write_bytes(content)
        self.manifest['files'][name] = {'bytes': len(content), 'sha256': static.sha256(content)}
        for route in routes:
            self.manifest['routes'][route] = name

    def save(self):
        (self.root / 'manifest.json').write_bytes(static.encoded(self.manifest))

    def test_complete_publication_and_tamper_detection(self):
        self.assertEqual(static.verify(self.root)['mode'], 'precomputed')
        (self.root / 'run.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            static.verify(self.root)

    def test_missing_comparison_case_is_rejected(self):
        self.write('report.json', {'id': 'comparison-1', 'status': 'completed', 'coverage': {'planned': 1},
                                  'cases': [{'run_id': 'missing'}]}, '/api/experiments/comparison-1')
        self.save()
        with self.assertRaisesRegex(ValueError, 'case trace'):
            static.verify(self.root)

    def test_missing_model_input_and_unlisted_files_are_rejected(self):
        self.write('run.json', {'id': 'run-1', 'scenario_id': 'example', 'status': 'completed',
                              'inputs_artifact': {'url': '/api/inputs/' + 'a' * 64}}, '/api/runs/run-1', '/api/runs/run-1/export')
        self.save()
        with self.assertRaisesRegex(ValueError, 'model-input artifact'):
            static.verify(self.root)
        (self.root / 'private.txt').write_text('unrelated local file')
        with self.assertRaisesRegex(ValueError, 'unlisted'):
            static.verify(self.root)

    def test_public_copy_preserves_scientific_values_and_records_redactions(self):
        original = {'prediction': 1.23456789, 'model_input': 'carat: 1.05', 'worker_pid': 123,
                    'provenance': {'checkpoint_path': '/Users/example/models/model', 'source_hash': 'abc123'},
                    'labels': [1, 0, None], 'content_hash': 'original'}
        before = copy.deepcopy(original)
        result, changes = static.public_copy(original)
        self.assertEqual(original, before)
        self.assertEqual(result['prediction'], original['prediction'])
        self.assertEqual(result['model_input'], original['model_input'])
        self.assertEqual(result['labels'], original['labels'])
        self.assertEqual(result['content_hash'], 'original')
        self.assertEqual(result['provenance']['source_hash'], 'abc123')
        self.assertEqual(result['provenance']['checkpoint_path'], '<local>/model')
        self.assertEqual(set(changes), {'/worker_pid', '/provenance/checkpoint_path'})
        with self.assertRaisesRegex(ValueError, 'Unreviewed local path'):
            static.public_copy({'description': 'Loaded from /Users/example/private.csv'})

    def test_verification_rejects_unredacted_host_metadata(self):
        self.write('scenario.json', {'id': 'example', 'root': '/Users/example/private'}, '/api/scenarios/example')
        self.save()
        with self.assertRaisesRegex(ValueError, 'local host details'):
            static.verify(self.root)

    def test_scenario_without_featured_experiment_is_rejected(self):
        self.manifest['runs'][0]['featured'] = False
        self.save()
        with self.assertRaisesRegex(ValueError, 'featured saved experiment'):
            static.verify(self.root)

    def test_model_input_content_address_must_match(self):
        self.write('input.json', {'model_input': 'complete input'}, '/api/inputs/' + 'a' * 64)
        self.save()
        with self.assertRaisesRegex(ValueError, 'content address'):
            static.verify(self.root)

    def test_archive_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as destination:
            archive = self.root / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('../escape.json', '{}')
            with self.assertRaisesRegex(ValueError, 'relative JSON paths'):
                static.unpack(archive, Path(destination))
            self.assertFalse((Path(destination).parent / 'escape.json').exists())


if __name__ == '__main__':
    unittest.main()
