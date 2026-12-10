"""Check the public starter against the actual benchmark configuration builder."""
import ast
from pathlib import Path
from typing import Optional
import unittest
from omegaconf import OmegaConf
from integration.tembed.serialization import serialize_rows


class IntroductionTests(unittest.TestCase):
    def test_starter_resolves_one_supported_full_dataset_job(self):
        root = Path(__file__).resolve().parents[2]
        source = ast.parse((root / 'run_experiments.py').read_text())
        functions = [n for n in source.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('_load_yaml', '_build_jobs')]
        namespace = {'Path': Path, 'Optional': Optional, 'OmegaConf': OmegaConf}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(root/'run_experiments.py'), 'exec'), namespace)
        config = OmegaConf.load(root/'studio/docs/examples/studio_first_run.yaml')
        jobs = namespace['_build_jobs'](config, root, 'results')
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        self.assertEqual(job.dataset_name, 'Amazon-Google')
        self.assertEqual(job.task.task_name, 'row_similarity_search')
        self.assertEqual(job.task.top_k, 10)
        self.assertEqual(job.approach.embedding_model, 'all-MiniLM-L6-v2')
        self.assertIsNone(job.test_case_limit)

    def test_documented_serializer_output_uses_shared_implementation(self):
        self.assertEqual(serialize_rows([{'TAIL_NUM': 'N627AE', 'ORIGIN': 'PHL', 'DEST': 'MDT'}]),
                         ['TAIL_NUM: N627AE; ORIGIN: PHL; DEST: MDT'])
