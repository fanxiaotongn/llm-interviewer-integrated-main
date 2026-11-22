"""Source-owned quotations and non-applicable error labels; no model calls."""
import copy
import json
from pathlib import Path
import unittest

try:
    from .test_integrated import full_case
except ImportError:
    from test_integrated import full_case
from agents.agent7_seven import engine
from agents.agent7_seven.c1.source_quotes import attach_source_quotes, evidence_transport
from agents.agent7_seven.c1.stages import complete_source_indexes
from agents.agent7_seven.baseline.verdict_transport import canonicalize
from agents.agent7_seven.baseline.validation import validate


class QuoteTransportTests(unittest.TestCase):
    def test_schema_and_review_input_do_not_require_the_model_to_copy_quotes(self):
        _, _, values = full_case()
        transport = evidence_transport(values['c1_assess'])
        meaning = transport['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0]
        self.assertNotIn('quotes', meaning)
        self.assertEqual(next(iter(meaning)), 'segment_ids')
        self.assertIn('quotes', values['c1_assess']['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0])

    def test_cross_segment_meaning_gets_two_independent_exact_originals(self):
        context, _, values = full_case()
        context['teaching'] = [{'id': 'T0001', 'role': 'candidate', 'text': '按照'},
                               {'id': 'T0002', 'role': 'candidate', 'text': '嫡庶之别，'}]
        value = evidence_transport(values['c1_assess'])
        meaning = value['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0]
        meaning['segment_ids'] = ['T0001', 'T0002']; meaning['meaning'] = '按照嫡庶之别划分'
        result, _ = attach_source_quotes(value, context)
        quotes = result['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0]['quotes']
        self.assertEqual(quotes, [{'segment_id': 'T0001', 'quote': '按照'}, {'segment_id': 'T0002', 'quote': '嫡庶之别，'}])
        self.assertEqual(result['grade'], value['grade'])
        self.assertEqual(result['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0]['meaning'], meaning['meaning'])

    def test_unknown_or_examiner_or_defense_source_is_rejected_not_guessed(self):
        context, _, values = full_case()
        context['teaching'].append({'id': 'T0099', 'role': 'interviewer', 'text': '提示'})
        for sid in ['T9999', 'T0099', 'D0002']:
            value = evidence_transport(values['c1_assess'])
            value['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'][0]['segment_ids'] = [sid]
            with self.assertRaises(ValueError): attach_source_quotes(value, context)

    def test_non_errors_have_no_error_scope_to_guess(self):
        for status in ['supported', 'uncertain']:
            value = {'verdicts': [{'claim_id': 'F01', 'status': status, 'scope': 'support', 'impact': 'minor', 'reason': '原判断'}]}
            normalized, notes = canonicalize('fact_verify', value)
            self.assertEqual(normalized['verdicts'][0]['status'], status)
            self.assertFalse(normalized['verdicts'][0]['error_classification_applicable'])
            self.assertEqual(normalized['verdicts'][0]['reason'], '原判断')
            self.assertTrue(notes)
            self.assertEqual(value['verdicts'][0]['scope'], 'support')

    def test_confirmed_error_still_requires_real_scope_and_impact(self):
        for bad in ['support', None, 'detail']:
            with self.assertRaises(ValueError):
                canonicalize('fact_verify', {'verdicts': [{'claim_id': 'F01', 'status': 'confirmed_error',
                    'error_scope': bad, 'error_impact': 'substantial'}]})
        normalized, _ = canonicalize('fact_verify', {'verdicts': [{'claim_id': 'F01', 'status': 'confirmed_error',
            'error_scope': 'core', 'error_impact': 'substantial'}]})
        self.assertEqual(normalized['verdicts'][0]['scope'], 'core')
        self.assertEqual(normalized['verdicts'][0]['impact'], 'substantial')

    def test_real_9_and_12_failures_pass_evidence_structure_without_changing_judgments(self):
        root = Path(engine.__file__).resolve().parents[2]
        batch = root / 'outputs/a7_runtime_fix_v1_live_9_12_21_20261122'
        if not batch.exists(): self.skipTest('Local failure records only')
        for number in [9, 12]:
            folder = batch / 'cases' / str(number) / 'score1'
            context = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
            task = json.loads((folder / 'stages/c1_task.json').read_text(encoding='utf-8'))
            for f in (folder / 'model_responses').glob('assess*.json'):
                raw = json.loads(f.read_text(encoding='utf-8'))['response']['c1_assess']
                value, _ = complete_source_indexes(evidence_transport(raw), context)
                engine.validate('c1_assess', value, context, {'c1_task': task}, engine.C1_RULES)
                self.assertEqual(value['grade'], raw['grade'])
                self.assertEqual(value['overall_impact'], raw['overall_impact'])
                for old_goal, new_goal in zip(raw['goals'], value['goals']):
                    self.assertEqual(old_goal['status'], new_goal['status'])
                    for old_part, new_part in zip(old_goal['parts'], new_goal['parts']):
                        self.assertEqual(old_part['status'], new_part['status'])
                        self.assertEqual(evidence_transport({'goals': [{'parts': [old_part]}]})['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'],
                                         evidence_transport({'goals': [{'parts': [new_part]}]})['goals'][0]['parts'][0]['meaning_scope']['covered_meanings'])
                        self.assertEqual(old_part['meaning_scope']['missing_required_meanings'], new_part['meaning_scope']['missing_required_meanings'])

    def test_real_21_non_error_support_labels_no_longer_block_fact_verification(self):
        root = Path(engine.__file__).resolve().parents[2]
        folder = root / 'outputs/a7_runtime_fix_v1_live_9_12_21_20261122/cases/21/score1'
        if not folder.exists(): self.skipTest('Local failure records only')
        context = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
        knowledge = json.loads((folder / 'knowledge.json').read_text(encoding='utf-8'))
        stages = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in (folder / 'stages').glob('*.json')}
        for f in (folder / 'model_responses').glob('audit*.json'):
            raw = json.loads(f.read_text(encoding='utf-8'))['response']['fact_verify']
            normalized, _ = canonicalize('fact_verify', raw)
            self.assertTrue(all(v['scope'] in ('core', 'local') for v in normalized['verdicts']))
            # The historical response also contains independent support/relation
            # contradictions. Scope repair must not disable that separate check.
            try:
                validate('fact_verify', normalized, context, knowledge, [], stages, engine.BASE_RULES)
            except ValueError as error:
                self.assertNotIn('scope invalid', str(error))
                self.assertIn('supported needs direct support', str(error))
            self.assertEqual([v['status'] for v in normalized['verdicts']], [v['status'] for v in raw['verdicts']])


if __name__ == '__main__':
    unittest.main()
