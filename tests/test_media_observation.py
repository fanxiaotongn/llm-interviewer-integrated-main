import unittest
import copy
from unittest.mock import patch
from agents.media_observation import normalize
from agents.agent3_appearance import build_observation_prompt as appearance_prompt
from agents.agent4_verbal import build_observation_prompt as verbal_prompt


class MediaObservationTests(unittest.TestCase):
    def test_named_visual_dimensions_preserve_original_words_and_convert_clip_time(self):
        raw = {'appearance_dress_2': {'evidence': [{'timestamp': '00:00 - 01:16', 'observation': '白色衬衫，衣着整洁'}]}}
        value = normalize('appearance', raw, {'start': 266.7, 'end': 355.95})
        self.assertEqual(value['evidence_list'][0]['absolute_time'], '266.70 - 342.70')
        self.assertEqual(value['evidence_list'][0]['observation'], '白色衬衫，衣着整洁')
        self.assertEqual(value['raw_observation'], raw)

    def test_audio_evidence_is_renamed_without_creating_new_facts(self):
        raw = {'dimension_scores': [{'dimension_id': 'verbal_clarity_accuracy_speed_8',
            'evidence': [{'timestamp': '355.95-481.51', 'type': 'fluency', 'description': '少量重复'}]}]}
        value = normalize('verbal', raw, {'start': 355.95, 'end': 481.51})
        self.assertEqual(value['dimension_evidence'][0]['evidence_items'][0]['observation'], '少量重复')
        self.assertEqual(value['dimension_evidence'][0]['evidence_items'][0]['timestamp'], '355.95-481.51')
        self.assertEqual(value['raw_observation'], raw)

    def test_errors_and_unrecognized_shapes_do_not_become_valid_evidence(self):
        for raw in [{'status': 'error', 'error': '403'}, {'note': 'unknown'}]:
            self.assertEqual(normalize('appearance', raw, {}), raw)

    def test_observation_prompts_publish_the_actual_expected_json_contract(self):
        self.assertIn('evidence_list', appearance_prompt())
        self.assertIn('dimension_evidence', verbal_prompt())
        self.assertIn('evidence_items', verbal_prompt())

    def test_arithmetic_is_computed_locally_without_regenerating_valid_grades(self):
        from scoring.agent_scorer import load_scoring_rubric, score_module
        rubric = load_scoring_rubric('appearance')
        dimensions = []
        for spec in rubric['dimensions']:
            level = spec['performance_levels'][-1]
            dimensions.append({'id': spec['id'], 'score': level['score_range'][0],
                'band': level['level'], 'score_range': level['score_range'],
                **{key: '依据实际观察' for key in ('main_strength', 'main_problem', 'why_not_lower_band', 'why_not_higher_band')}})
        original = {'score': 999, 'dimensions': dimensions}
        with patch('scoring.agent_scorer.call_json', return_value=(copy.deepcopy(original), {})) as model:
            result, _ = score_module('appearance', [{'unit_id': 'u1', 'observation': {
                'evidence_list': [{'observation': '衣着整洁'}]}}])
        self.assertEqual(model.call_count, 1)
        self.assertEqual(result['score'], round(sum(r['score'] for r in dimensions), 1))
        self.assertEqual(result['model_reported_score'], 999)
