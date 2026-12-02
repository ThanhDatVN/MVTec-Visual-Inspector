"""Test budget and stop/resume behavior without authenticating or allocating compute."""

import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('modal'), 'requires requirements-modal.txt')
class BaselineControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
        with patch.object(sys, 'path', [scripts, *sys.path]):
            cls.batch = importlib.import_module('modal_baseline_batch')

    def test_failed_numeric_gate_stops_and_resume_does_not_reallocate(self):
        calls = []

        def function(action, result):
            def remote(*args):
                calls.append((action, args[0]))
                return result
            return SimpleNamespace(remote=remote)

        bundles = [{'category': cat, 'archive_sha256': 'fixture', 'manifest_hash': 'fixture'}
                   for cat in ('sheet_metal', 'walnuts')]
        rates = {'cpu_hour_cost': .0473, 'mem_gib_hour_cost': .008, 'gpu_hour_cost_a10g': 1.1}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (patch.object(self.batch, 'Path', lambda _: root),
                  patch.object(self.batch.worker, 'results', SimpleNamespace(commit=lambda: None)),
                  patch.object(self.batch.worker, 'prepare_category', function('prepare', {'seconds': 0})),
                  patch.object(self.batch.worker, 'score_category', function('score', {'seconds': 0})),
                  patch.object(self.batch.worker, 'evaluate_category',
                               function('evaluate', {'seconds': 0, 'numeric_gate': False}))):
                first = self.batch.pipeline.local('fixture', bundles, {'cap_usd': 8}, rates, [])
                lines = (root / 'fixture/ledger.jsonl').read_text().splitlines()
                second = self.batch.pipeline.local('fixture', bundles, {'cap_usd': 8}, rates, [])
            self.assertEqual(first['status'], 'numeric_gate_failed')
            self.assertEqual(second['status'], 'numeric_gate_failed')
            self.assertEqual(calls, [('prepare', 'sheet_metal'), ('score', 'sheet_metal'),
                                     ('evaluate', 'sheet_metal')])
            self.assertEqual(lines, (root / 'fixture/ledger.jsonl').read_text().splitlines())

    def test_reservation_rejection_does_not_append_or_launch_a_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            ledger = Path(temporary) / 'ledger.jsonl'
            reserve = self.batch.worker.reserve
            reserve(ledger, category='fixture', action='score', hourly=1., seconds=1800, cap=1.)
            with self.assertRaisesRegex(RuntimeError, 'cap reached'):
                reserve(ledger, category='fixture', action='score', hourly=1., seconds=1800, cap=1.)
            self.assertEqual(len([json.loads(line) for line in ledger.read_text().splitlines()]), 1)


@unittest.skipUnless(importlib.util.find_spec('modal'), 'requires requirements-modal.txt')
class RefitControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / 'scripts')
        with patch.object(sys, 'path', [scripts, *sys.path]):
            cls.batch = importlib.import_module('modal_baseline_refit_check')

    def run_controller(self, repeatable):
        calls = []
        rates = {'cpu_hour_cost': .0473, 'mem_gib_hour_cost': .008, 'gpu_hour_cost_a10g': 1.1}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def refit(*_):
                calls.append('fit')
                result = {'repeatability_gate': repeatable}
                self.batch.worker.write_json(root / 'repeat-fit.json', result)
                return result

            def function(action):
                def remote(*_):
                    calls.append(action)
                    return {'numeric_gate': True}
                return SimpleNamespace(remote=remote)

            wall = {'archive_sha256': 'fixture', 'manifest_hash': 'fixture'}
            with (patch.object(self.batch, 'Path', lambda _: root),
                  patch.object(self.batch.worker, 'results', SimpleNamespace(commit=lambda: None)),
                  patch.object(self.batch, 'repeat_fit', SimpleNamespace(remote=refit)),
                  patch.object(self.batch.worker, 'prepare_category', function('prepare')),
                  patch.object(self.batch.worker, 'score_category', function('score')),
                  patch.object(self.batch.worker, 'evaluate_category', function('evaluate'))):
                first = self.batch.pipeline.local('fixture', {'cap_usd': 8}, [], wall, rates, [])
                lines = (root / 'ledger.jsonl').read_text().splitlines()
                second = self.batch.pipeline.local('fixture', {'cap_usd': 8}, [], wall, rates, [])
            self.assertEqual(lines, (root / 'ledger.jsonl').read_text().splitlines())
            self.assertTrue(first['original_rice_gate_remains_failed'])
            self.assertTrue(second['model_research_remains_on_hold'])
            return first, calls

    def test_unrepeatable_bank_does_not_launch_wallplugs(self):
        status, calls = self.run_controller(False)
        self.assertEqual(status['status'], 'refit_not_repeatable')
        self.assertEqual(calls, ['fit'])

    def test_repeatable_bank_completes_control_once_without_waiving_original_failure(self):
        status, calls = self.run_controller(True)
        self.assertEqual(status['status'], 'baseline_diagnostics_completed')
        self.assertEqual(calls, ['fit', 'prepare', 'score', 'evaluate'])


if __name__ == '__main__':
    unittest.main()
