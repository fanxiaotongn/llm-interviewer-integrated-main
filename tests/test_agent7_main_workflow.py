"""Formal entry, shared identity and capped report integration without live APIs."""
import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents import agent7_implementation, agent7_service
from agents.agent7_seven.engine import RULES
from preprocessing.interview_identity.shared import bind_bundle
from scoring.report_builder import build_report
from workflow.graph import EvaluationWorkflow, _implementation_node


ROOT = Path(__file__).resolve().parents[1]


class MainWorkflowTests(unittest.TestCase):
    def test_default_entry_exports_the_new_engine_and_seven_criteria(self):
        self.assertIs(agent7_implementation.evaluate, agent7_service.evaluate)
        self.assertEqual([c['id'] for c in agent7_implementation.RUBRIC['criteria']], ['A','C1','C2','C3','I','B','O'])
        source = (ROOT / 'agents/agent7_seven/MIGRATION_SOURCE.json').read_text(encoding='utf-8')
        self.assertIn('runtime_fix_v2', source)

    def test_report_preserves_engine_section_cap_not_sum_of_seven_parts(self):
        criteria = [{'id': c['id'], 'score': 2.0, 'band_id': c['bands'][1]['id'], 'basis': '证据',
                     'evidence_ids': ['T0001'], 'limitation': '局限'} for c in RULES['criteria']]
        sections = [{'id': 'content', 'before_section_caps': 6.0, 'score': 5.0}]
        raw = {'status': 'scored', 'score_details': {'format': 'agent7_seven_v2', 'score': 13.0,
                'criteria': criteria, 'sections': sections, 'content_caps': [{'max_score': 5.0}]},
               'evidence': {'format': 'agent7_seven_sources', 'context': {'teaching': [
                   {'id': 'T0001', 'text': '课堂原话', 'start': 1, 'end': 2, 'role': 'candidate'}]}}}
        report = build_report('sample', {'teaching_implementation': raw})
        a7 = report['agents']['agent7']
        self.assertEqual(a7['score']['value'], 13.0)
        self.assertEqual(sum(c['score'] for c in a7['criteria']), 14.0)
        self.assertEqual(a7['score']['method'], 'section_caps')
        self.assertEqual([c['id'] for c in a7['criteria']], ['A','C1','C2','C3','I','B','O'])
        self.assertEqual(a7['criteria'][0]['evidence_ids'], ['E001'])
        self.assertEqual(a7['rubric_version'], RULES['version'])

    def test_full_langgraph_waits_for_shared_identity_before_agent7(self):
        seen = []
        def identity(state):
            seen.append('identity')
            return {'facts': {**state['facts'], '_shared_ready': True}, 'metadata': {'identity': 'ready'}}
        def implementation(state):
            self.assertTrue(state['facts'].get('_shared_ready'))
            seen.append('agent7')
            return {'agent_outputs': {'teaching_implementation': {'status': 'scored', 'score_details': {'score': 20.0}}}}
        with patch('workflow.graph._speaker_role_node', identity), patch('workflow.graph._implementation_node', implementation):
            raw = asyncio.run(EvaluationWorkflow().run_candidate('test', {}, None,
                score_teaching=True, enabled_agents=['teaching_implementation']))
        self.assertEqual(seen, ['identity', 'agent7'])
        self.assertEqual(len(raw['modules']), 10)
        self.assertEqual(raw['modules']['teaching_implementation']['score_details']['score'], 20.0)

    def test_formal_node_runs_once_without_legacy_extract_then_score_calls(self):
        output = {'status': 'scored', 'score_details': {'format': 'agent7_seven_v2', 'score': 21.5}, 'evidence': {}}
        with patch('agents.agent7_implementation.evaluate', return_value=(output, {'generation_calls': 4})) as model, \
             patch('agents.agent7_implementation.extract') as extract:
            result = _implementation_node({'facts': {}, 'options': {'score_teaching': True}})
        self.assertEqual(model.call_count, 1)
        self.assertEqual(extract.call_count, 0)
        self.assertEqual(result['scores']['teaching_implementation']['score'], 21.5)

    def test_real_verified_bundle_rebinds_to_new_events_but_rejects_changed_words(self):
        facts_path = ROOT / 'outputs/prepared_v1/12_54.7/processed/facts.json'
        bundle = ROOT / 'outputs/a7_runtime_fix_v1_offline_20261122/identity12'
        if not facts_path.exists(): self.skipTest('Local data only')
        facts = json.loads(facts_path.read_text(encoding='utf-8'))
        old = json.loads((ROOT / 'outputs/a7_runtime_fix_v2_live_9_12_21_20261122/cases/12/score1/input.json').read_text(encoding='utf-8'))
        facts['question'] = {**old['question'], 'requirements': [r['text'] for r in old['question']['requirements']]}
        facts['events']['items'] = []
        context, roles, _ = bind_bundle(facts, bundle)
        self.assertEqual(roles['status'], 'resolved')
        self.assertEqual(context['events'], [])
        changed = copy.deepcopy(facts)
        next(r for r in changed['transcript']['items'] if r['stage'] == 'defense')['text'] += '改变'
        with self.assertRaises(ValueError): bind_bundle(changed, bundle)

    def test_three_real_model_returns_replay_identically_through_formal_service(self):
        batch = ROOT / 'outputs/a7_runtime_fix_v2_live_9_12_21_20261122/cases'
        if not batch.exists(): self.skipTest('Local real response fixtures only')
        for n in (9,12,21):
            folder = batch / str(n) / 'score1'
            old = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))
            context = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
            roles = json.loads((folder / 'roles.json').read_text(encoding='utf-8'))
            images = json.loads((folder / 'board_images.json').read_text(encoding='utf-8'))
            knowledge = json.loads((folder / 'knowledge.json').read_text(encoding='utf-8'))
            class KB:
                collection = type('Collection', (), {'name': 'offline_response_replay'})()
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def retrieve(self, *args, **kwargs):
                    return [{'chunk_id': r['chunk_id'], 'content': r['content'], 'metadata': r['metadata']}
                            for r in knowledge['references']]
            responses = {}
            for name in ('assess','board','audit'):
                f = next((folder / 'actual_responses').glob(name + '_*.json'))
                responses[name] = json.loads(f.read_text(encoding='utf-8'))['response']
            responses['c1_task'] = old['stages']['c1_task']
            with tempfile.TemporaryDirectory() as temporary, \
                 patch('agents.agent7_service.inputs', return_value=(context, roles, images)):
                result, usage = agent7_service.evaluate({'_agent_output_root': temporary},
                    model_call=lambda stage, *args: (copy.deepcopy(responses[stage]), {'offline_replay': True}),
                    knowledge_factory=KB)
            self.assertEqual(result['status'], 'scored', result.get('score_details', {}).get('errors'))
            self.assertEqual(result['score_details']['score'], old['score']['value'])
            self.assertEqual(result['score_details']['criteria'], old['criteria'])
            self.assertEqual(usage['generation_calls'], 4)
            self.assertTrue(result['score_details']['integration']['main_workflow_connected'])


if __name__ == '__main__':
    unittest.main()
