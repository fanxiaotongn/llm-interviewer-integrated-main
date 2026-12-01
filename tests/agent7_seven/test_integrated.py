"""Offline contracts and real complete-entry wiring with synthetic model outputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from agents.agent7_seven import engine
from agents.agent7_seven.baseline import engine as baseline_engine
from agents.agent7_seven.baseline.validation import selected_band
from agents.agent7_seven.baseline.contracts import SCHEMAS
from agents.agent7_seven.shared_input import (
    object_hash, load_fresh, resolve_roles, resolve_fragments, require_ready, c1_context, ROLE_VERSION)
from preprocessing.interview_identity.cache import reuse_roles
from agents.agent7_seven.c1.stages import run_stage, complete_source_indexes
from agents.agent7_seven.baseline.clients import ModelError

FIXTURE = Path(__file__).with_name('fixture.json')


def full_case():
    fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
    context = fixture.pop('context')
    context['excluded_segments'] = []
    record = {'status': 'resolved', 'input_sha256': 'synthetic', 'manual_sha256': None,
              'version': ROLE_VERSION, 'resolved_context_sha256': object_hash(context),
              'segments': [{'id': r['id'], 'role': r['role'], 'source': 'facts', 'text_sha256': object_hash(r['text'])}
                           for r in context['teaching'] + context['defense']]}

    def grade(key, value, evidence=None):
        return dict(score=value, band_id=selected_band(engine.BASE_RULES, key, value)['id'],
                    evidence_ids=evidence or ['T0001'], basis='合成现场证据支持', limitation='合成样本限制',
                    why_not_lower='主要功能有证据', why_not_higher='尚不充分')

    task = {'content_tasks': engine.legacy_content_tasks(fixture['c1_task']),
            'performance_requirements': [{'id': 'PR01', 'requirement_ids': ['R02'], 'dimension': 'O',
                                          'kind': 'activity', 'description': '课堂活动'}],
            'constraints': {'expected_seconds': 600, 'question_count': None}}
    fixture['c1_task']['performance_requirements'] = copy.deepcopy(task['performance_requirements'])
    fixture['c1_task']['constraints'] = copy.deepcopy(task['constraints'])
    claim = {'id': 'F01', 'segment_ids': ['T0001'], 'proposition': '建立后增加办法', 'topic': '制度', 'suspect_reason': ''}
    verdict = dict(claim_id='F01', status='supported', scope='local', impact='minor', reference_ids=['QTEXT'],
                   reason='合成材料支持', correction_segment_ids=[], candidate_meaning='建立与增加',
                   reference_meaning='制度发展', evidence_relation='direct_support', context_check='全文核查', conflict='', core_impact='')
    teaching = {'grades': {k: grade(k, value) for k, value in [('A', 2.8), ('C2', 3.8), ('C3', 3.0), ('I', 2.8), ('O', 4.8)]},
        'task_coverage': [{'task_id': 'G01', 'parts': [{'part_id': 'P01', 'status': 'fulfilled', 'segment_ids': ['T0001'],
                           'reason': '合成原话支持', 'whole_transcript_checked': True, 'missing_function': ''}]}],
        'core_delivery': 'mainline',
        'transformation': {'predominant': 'mixed', 'coverage': 'some_key', 'examples': [],
            'core_task_analysis': [{'task_id': 'G01', 'mode': 'mixed', 'segment_ids': ['T0001'], 'reason': '合成解释'}], 'reason': '合成加工'},
        'interaction': {'response_handling': 'substantive', 'question_segment_ids': ['T0001'], 'feedback_segment_ids': ['T0001'],
            'chains': [{'question_segment_ids': ['T0001'], 'answer_segment_ids': [], 'feedback_segment_ids': ['T0001'],
                        'function': 'explanation', 'reason': '合成推进'}], 'reason': '合成互动'},
        'organization': {'activity_status': 'implemented', 'activity_segment_ids': ['T0001'], 'activity_reason': '合成活动',
            'summary_status': 'effective', 'summary_segment_ids': ['T0001'], 'summary_reason': '合成小结', 'time_impact': 'none', 'reason': '合成流程'}}
    qa = {'id': 'QA01', 'question_segment_ids': ['D0001'], 'answer_segment_ids': ['D0002'], 'intent': '制度变化',
          'required_points': ['过程'], 'covered_points': ['过程'], 'missed_points': [], 'relevance': 'direct', 'assessment': 'correct',
          'reason': '合成回答', 'related_dimensions': ['C3'], 'enrichment_points': [], 'final_answer_segment_ids': ['D0002'],
          'self_correction': 'none', 'self_correction_reason': ''}
    fixture.update(task=task, fact_scan={'claims': [claim], 'lookup_queries': [], 'scan_coverage': '全量'},
        fact_verify={'verdicts': [verdict], 'coverage_notes': '合成核查'}, teaching=teaching,
        defense_analysis={'qa': [qa], 'claims': [{**claim, 'id': 'DF01', 'segment_ids': ['D0002']}], 'lookup_queries': []},
        defense_review={'verdicts': [{**verdict, 'claim_id': 'DF01'}], 'issue_updates': [],
            'c2_recovery': {'increase': 0, 'qa_ids': [], 'segment_ids': [], 'reason': '无恢复'},
            'c3_review': grade('C3', 3.0, ['D0002']), 'classroom_rechecks': [], 'limitations': []},
        decision_review={'reviewed_core_delivery': 'mainline', 'final_classroom_revisions': [], 'issue_groups': [], 'c3_review': grade('C3', 3.0, ['T0001', 'D0002']),
            'content_cap_review': {'status': 'not_applicable', 'issue_group_ids': [], 'overall_core_distorted': False, 'reason': '无整体失真'},
            'cross_dimension_checks': [], 'consistency_checks': [{'criterion': k, 'status': 'consistent', 'reason': '合成一致'}
                                                                 for k in ('C2', 'C3', 'I', 'O')]},
        board={'grade': grade('B', 3.0, ['IMG01']), 'content_level': 'substantive_points', 'observations': [], 'limitations': []})
    # The four-call entry carries the other stages in two merged transports.
    # They share the very same sub-objects as the single-stage keys, so a test
    # that edits one stage edits the merged response that will be returned.
    fixture['assess'] = {key: fixture[key] for key in ('fact_scan', 'c1_assess', 'teaching', 'defense_analysis')}
    fixture['audit'] = {key: fixture[key] for key in ('fact_verify', 'defense_review', 'decision_review', 'c1_review')}
    return context, record, fixture


def response_for(responses, stage, user):
    base = stage.removesuffix('_repair')
    value = copy.deepcopy(responses[base])
    if stage.endswith('_repair'):
        wanted = set(json.loads(user)['output_schema'])
        return {key: value[key] for key in wanted}
    return value


class IntegratedTests(unittest.TestCase):
    def test_full_fresh_seven_part_entry_calls_c1_and_all_other_stages(self):
        context, roles, responses = full_case()
        calls, prompts = [], []

        def model(stage, system, user, images=None):
            calls.append(stage)
            prompts.append((stage, system, user))
            return copy.deepcopy(responses[stage]), {}

        result = engine.evaluate(context, roles, [{'id': 'IMG01', 'path': 'synthetic.jpg', 'timestamp': 500}],
                                 {'references': []}, model_call=model)
        self.assertEqual(result['status'], 'scored', result.get('errors'))
        self.assertEqual(calls, ['c1_task', 'assess', 'board', 'audit'])
        self.assertEqual(result['score'], {'value': 25.0, 'max': 35})
        self.assertEqual({c['id']: c['score'] for c in result['criteria']}['C1'], 4.8)
        self.assertFalse(result['integration']['previous_scores_used'])
        self.assertFalse(result['integration']['duplicate_legacy_C1_scored'])
        self.assertFalse(any(b['criterion'] == 'C1' for b in result['boundaries']))
        self.assertNotIn('C1', SCHEMAS['teaching']['grades'])
        self.assertNotIn('c1_review', SCHEMAS['decision_review'])
        for stage, _, user in prompts:
            payload = json.loads(user)
            if stage == 'assess':
                self.assertIn('c1_rubric', payload)
                self.assertNotIn('initial_assessment', payload)
            if stage == 'audit':
                self.assertIn('initial_assessment', payload)
                self.assertIn('defense_analysis', payload)

    def test_review_adjustment_reports_score_after_c3_boundary(self):
        context, roles, responses = full_case()
        fact_verdict = responses['fact_verify']['verdicts'][0]
        fact_verdict.update(status='confirmed_error', scope='core', impact='substantial',
                            evidence_relation='direct_conflict', conflict='合成核心史实冲突',
                            core_impact='影响核心历史关系')
        responses['defense_review']['issue_updates'] = [{
            'claim_id': 'F01', 'status': 'not_asked', 'qa_ids': [],
            'answer_segment_ids': [], 'reason': '答辩未涉及该问题',
            'question_relation': 'none', 'question_segment_ids': [],
            'relation_reason': '没有相关答辩问题',
        }]
        decision = responses['decision_review']
        decision['issue_groups'] = [{
            'id': 'IG01', 'claim_ids': ['F01'], 'status': 'confirmed_error',
            'scope': 'core', 'severity': 'material', 'reference_ids': ['QTEXT'],
            'evidence_segment_ids': ['T0001'], 'conflict': '合成核心史实冲突',
            'core_impact': '影响核心历史关系', 'independence_reason': '唯一问题组',
            'defense_state': 'not_asked', 'qa_ids': [], 'question_segment_ids': [],
            'answer_segment_ids': [], 'relation_reason': '答辩未涉及该问题',
            'persistence_segment_ids': [], 'severity_reason': '合成测试设为实质问题',
        }]
        decision['cross_dimension_checks'] = [{
            'issue_group_id': 'IG01', 'affected_criteria': ['C3'],
            'independent_effects': [{'criterion': 'C3', 'reason': '影响知识准确性',
                                     'segment_ids': ['T0001']}],
        }]
        decision['c3_review'].update(score=2.8, band_id='C3_4')

        result = engine.evaluate(
            context, roles, [{'id': 'IMG01', 'path': 'synthetic.jpg', 'timestamp': 500}],
            {'references': []},
            model_call=lambda stage, system, user, images=None:
                (response_for(responses, stage, user), {}),
        )

        self.assertEqual(result['status'], 'scored', result.get('errors'))
        adjustment = next(row for row in result['review_adjustments']
                          if row['criterion'] == 'C3' and row['type'] == 'final_semantic_review')
        self.assertEqual(adjustment['after'], 2.8)
        self.assertEqual(adjustment['final_after_boundaries'], 2.4)
        self.assertEqual(adjustment['final_band_after_boundaries'], 'C3_3')

    def test_board_band_mismatch_is_normalized_without_extra_call(self):
        context, roles, responses = full_case()
        calls, prompts = [], []

        def model(stage, system, user, images=None):
            calls.append(stage)
            prompts.append((stage, user))
            if stage == 'board' and calls.count('board') == 1:
                invalid = copy.deepcopy(responses['board'])
                invalid['grade'].update(score=1.0, band_id='B2')
                return invalid, {}
            return response_for(responses, stage, user), {}

        result = engine.evaluate(
            context, roles, [{'id': 'IMG01', 'path': 'synthetic.jpg', 'timestamp': 500}],
            {'references': []}, model_call=model)

        self.assertEqual(result['status'], 'scored', result.get('errors'))
        self.assertEqual(calls, ['c1_task', 'assess', 'board', 'audit'])
        self.assertEqual(result['stages']['board']['grade']['score'], 1.0)
        self.assertEqual(result['stages']['board']['grade']['band_id'], 'B1')
        normalization = next(row for row in result['calls']['board'][0]['contract_normalizations']
                             if row['type'] == 'align_board_band_to_published_score_range')
        self.assertFalse(normalization['scores_changed'])

    def test_known_sidebar_alias_is_canonicalized_only_when_source_exists(self):
        context, _, responses = full_case()
        context['question']['sidebar'] = {'text': '教材补充材料'}
        teaching = copy.deepcopy(responses['teaching'])
        teaching['transformation']['examples'] = [{
            'segment_ids': ['T0001'], 'material_ref': 'SIDEBAR', 'claim_ids': ['F01'],
            'kind': 'analysis', 'reason': '结合侧栏材料分析',
        }]

        normalized, notes = baseline_engine.normalize_contract(
            'teaching', teaching, {'task': responses['task']}, {'references': []}, context)

        self.assertEqual(normalized['transformation']['examples'][0]['material_ref'], 'QSIDEBAR')
        self.assertEqual(notes[0]['type'], 'canonicalize_sidebar_reference')
        self.assertFalse(notes[0]['text_or_scores_changed'])

    def test_unlisted_material_reference_is_dropped_without_changing_scores(self):
        context, _, responses = full_case()
        teaching = copy.deepcopy(responses['teaching'])
        teaching['transformation']['examples'] = [{
            'segment_ids': ['T0001'], 'material_ref': '未提供的插图', 'claim_ids': ['F01'],
            'kind': 'analysis', 'reason': '基于课堂原话展开分析',
        }]

        normalized, notes = baseline_engine.normalize_contract(
            'teaching', teaching, {'task': responses['task']}, {'references': []}, context)

        self.assertIsNone(normalized['transformation']['examples'][0]['material_ref'])
        self.assertEqual(notes[0]['type'], 'drop_unlisted_material_reference')
        self.assertFalse(notes[0]['scores_changed'])

    def test_board_band_label_is_aligned_to_published_range_without_changing_score(self):
        board = {
            'grade': {'score': 1.0, 'band_id': 'B2', 'evidence_ids': ['IMG01'],
                      'basis': '只出现通用标题。', 'limitation': '没有具体内容。',
                      'why_not_lower': '标题清晰。', 'why_not_higher': '没有实质信息。'},
            'content_level': 'generic_titles', 'observations': [], 'limitations': ['仅有标题'],
        }

        normalized, notes = baseline_engine.normalize_contract(
            'board', board, {}, {'references': []})

        self.assertEqual(normalized['grade']['score'], 1.0)
        self.assertEqual(normalized['grade']['band_id'], 'B1')
        self.assertEqual(notes[0]['type'], 'align_board_band_to_published_score_range')
        self.assertFalse(notes[0]['scores_changed'])

    def test_unreferenced_fact_verdict_is_downgraded_to_uncertain(self):
        verdict = {
            'claim_id':'F01', 'status':'confirmed_error', 'reference_ids':[],
            'evidence_relation':'direct_conflict', 'reason':'���核验命题',
        }
        normalized, notes = baseline_engine.normalize_contract(
            'fact_verify', {'verdicts':[verdict]}, {}, {'references':[]})

        self.assertEqual(normalized['verdicts'][0]['status'], 'uncertain')
        self.assertEqual(normalized['verdicts'][0]['evidence_relation'], 'insufficient')
        self.assertEqual(notes[0]['type'], 'unreferenced_fact_verdict_downgraded')

    def test_fixed_task_blueprint_and_role_claims_cannot_be_overridden(self):
        context, roles, responses = full_case()
        responses['defense_analysis']['claims'][0]['segment_ids'] = ['D0001']
        result = engine.evaluate(context, roles, [{'id': 'IMG01'}], {'references': []},
                                 model_call=lambda stage, *args: (response_for(responses, stage, args[1]), {}))
        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(result['score']['value'])
        self.assertIn('非考生', result['errors'][0]['message'])

    def test_unresolved_roles_block_every_scoring_call(self):
        context, roles, _ = full_case()
        roles['status'] = 'needs_review'
        with self.assertRaises(ValueError):
            engine.evaluate(context, roles, [], {}, model_call=lambda *args: self.fail('must not call model'))

    def test_real_unresolved_contradiction_is_not_published_by_clearing_queue(self):
        context, roles, responses = full_case()
        responses['c1_review']['consistency'] = {'status': 'needs_review', 'reason': '全课功能与证据真实矛盾'}
        calls = []

        def model(stage, system, user, images=None):
            calls.append(stage)
            return response_for(responses, stage, user), {}

        result = engine.evaluate(context, roles, [{'id': 'IMG01', 'timestamp': 500}], {'references': []}, model_call=model)
        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(result['score']['value'])
        self.assertEqual(calls, ['c1_task', 'assess', 'board', 'audit', 'audit_repair'])

    def test_old_ct_namespace_can_only_map_by_exact_unique_part_set(self):
        context, roles, responses = full_case()
        responses['teaching']['task_coverage'][0]['task_id'] = 'CT01'
        responses['teaching']['transformation']['core_task_analysis'][0]['task_id'] = 'CT01'
        result = engine.evaluate(context, roles, [{'id': 'IMG01', 'timestamp': 500}], {'references': []},
                                 model_call=lambda stage, *args: (response_for(responses, stage, args[1]), {}))
        self.assertEqual(result['status'], 'scored', result.get('errors'))
        self.assertEqual(result['score']['value'], 25.0)
        self.assertEqual(result['stages']['teaching']['task_coverage'][0]['task_id'], 'G01')

    def test_existing_roles_are_not_reclassified(self):
        context, record, _ = full_case()
        record.pop('status')
        resolved, final = resolve_roles(context, record, lambda *args: self.fail('must not call model'), lambda *args: None)
        require_ready(resolved, final)

    def test_defense_identity_disagreement_is_not_guessed(self):
        context, record, _ = full_case()
        for row in record['segments']:
            if row['id'] == 'D0002':
                row.update(role=None, source='missing')
        context['defense'][1]['role'] = None
        stages = []

        def model(stage, *args):
            stages.append(stage)
            return {'segments': [{'id': 'D0002', 'role': 'candidate' if stage == 'roles' else 'interviewer',
                                  'confidence': 0.99, 'reason': '合成话轮依据'}]}, {}

        resolved, final = resolve_roles(context, record, model, lambda *args: None)
        self.assertEqual(stages, ['roles', 'role_audit'])
        self.assertEqual(final['unresolved_ids'], ['D0002'])
        self.assertEqual(resolved['defense'][1]['role'], 'unknown')

    def test_cache_binds_text_question_and_manual_revision(self):
        context, record, _ = full_case()
        restored, _ = reuse_roles(copy.deepcopy(context), record, record)
        require_ready(restored, record)
        revised = copy.deepcopy(record)
        revised['input_sha256'] = 'changed question/transcript'
        with self.assertRaises(ValueError):
            reuse_roles(context, revised, record)
        revised = copy.deepcopy(record)
        revised['manual_sha256'] = 'changed human annotation'
        with self.assertRaises(ValueError):
            reuse_roles(context, revised, record)

    def test_candidate_question_repetition_is_not_examiner_evidence(self):
        context, _, _ = full_case()
        context['defense'][1]['text'] = '您问我制度如何变化，我认为是增加办法。'
        self.assertEqual(c1_context(context)['defense'], context['defense'])
        with self.assertRaises(ValueError):
            engine.validate_role_sources('defense_analysis', {'qa': [{'question_segment_ids': ['D0002']}]}, context)

    def test_defense_can_only_locate_existing_teaching_evidence_for_c1(self):
        context, _, responses = full_case()
        review = responses['c1_review']
        review['goals'][0]['parts'][0]['segment_ids'] = ['D0002']
        with self.assertRaisesRegex(ValueError, 'unknown ID'):
            engine.validate('c1_review', review, c1_context(context), {'c1_task': responses['c1_task']}, engine.C1_RULES)

    def test_isolated_filler_kept_unattributed_and_forbidden_as_score_evidence(self):
        context, record, _ = full_case()
        context['defense'][1].update(text='啊', role='unknown')
        record['segments'][-1].update(role='unknown', source='model')
        result, final = resolve_fragments(context, record, lambda *args: ({'segments': [{
            'id': 'D0002', 'safe_to_exclude': True, 'confidence': 0.99, 'reason': '问题前的孤立声音，无回应功能'}]}, {}), lambda *args: None)
        require_ready(result, final)
        self.assertEqual(final['excluded_non_evidential_ids'], ['D0002'])
        self.assertEqual(result['excluded_segments'][0]['role'], 'unknown')
        self.assertFalse(result['excluded_segments'][0]['usable_for_scoring'])
        self.assertNotIn('D0002', {r['id'] for r in result['defense']})

    def test_possible_affirmative_answer_is_not_dropped_as_a_filler(self):
        context, record, _ = full_case()
        context['defense'][1].update(text='嗯', role='unknown')
        record['segments'][-1].update(role='unknown', source='model')
        _, final = resolve_fragments(context, record, lambda *args: ({'segments': [{
            'id': 'D0002', 'safe_to_exclude': False, 'confidence': 0.99, 'reason': '可能是对实质问题的肯定回应'}]}, {}), lambda *args: None)
        self.assertEqual(final['status'], 'needs_review')
        self.assertEqual(final['unresolved_ids'], ['D0002'])

    def test_non_c1_rule_objects_and_weights_preserved(self):
        base = {c['id']: c for c in engine.BASE_RULES['criteria']}
        actual = {c['id']: c for c in engine.RULES['criteria']}
        for key in base:
            if key != 'C1':
                self.assertEqual(actual[key], base[key])
        self.assertEqual(sum(c['max_score'] for c in actual.values()), 35)
        self.assertEqual(engine.RULES['content_caps'], engine.BASE_RULES['content_caps'])
        self.assertEqual(actual['C1'], next(c for c in engine.C1_RULES['criteria'] if c['id'] == 'C1'))

    def test_c1_rejects_fabricated_quote_and_fulfilled_with_necessary_gaps(self):
        context, _, responses = full_case()
        stages = {'c1_task': responses['c1_task']}
        original = responses['c1_assess']
        invented = copy.deepcopy(original)
        part = invented['goals'][0]['parts'][0]
        part['meaning_scope']['covered_meanings'][0]['quotes'][0]['quote'] = '皇帝命令诸侯建立全新制度'
        with self.assertRaisesRegex(ValueError, 'exact contiguous'):
            engine.validate('c1_assess', invented, context, stages, engine.C1_RULES)
        contradictory = copy.deepcopy(original)
        scope = contradictory['goals'][0]['parts'][0]['meaning_scope']
        scope.update(uncovered_meanings=['必要的发展阶段'], missing_required_meanings=['必要的发展阶段'])
        with self.assertRaisesRegex(ValueError, 'fulfilled contradicts'):
            engine.validate('c1_assess', contradictory, context, stages, engine.C1_RULES)

    def test_c1_local_core_gap_does_not_restore_automatic_2_9_cap(self):
        context, roles, responses = full_case()
        review = responses['c1_review']
        goal = review['goals'][0]
        goal.update(status='partial', loss_level='local')
        part = goal['parts'][0]
        part['status'] = 'partial'
        part['meaning_scope'].update(uncovered_meanings=['局部阶段细节'], missing_required_meanings=['局部阶段细节'])
        review['overall_impact'] = 'local_gaps'
        review['grade'].update(score=4.2, band_id='C1_3')
        review['band_audit'].update(remaining_gap_level='substantial', content_sufficiency='basic')
        engine.validate('c1_review', review, context, {'c1_task': responses['c1_task']}, engine.C1_RULES)
        result = engine.evaluate(context, roles, [{'id': 'IMG01', 'timestamp': 500}], {'references': []},
                                 model_call=lambda stage, *args: (response_for(responses, stage, args[1]), {}))
        self.assertEqual(result['status'], 'scored')
        self.assertEqual(next(c for c in result['criteria'] if c['id'] == 'C1')['score'], 4.2)
        self.assertFalse(any(c['criterion'] == 'C1' for c in result['boundaries']))

    def test_c1_major_functional_loss_cannot_be_published_as_high_band(self):
        context, _, responses = full_case()
        review = responses['c1_review']
        goal = review['goals'][0]
        goal.update(status='partial', loss_level='major', decisive_part_ids=['P01'])
        goal['parts'][0]['status'] = 'partial'
        review.update(major_goal_ids=['G01'], overall_impact='major_goal_unmet')
        with self.assertRaisesRegex(ValueError, 'major_goal_unmet requires'):
            engine.validate('c1_review', review, context, {'c1_task': responses['c1_task']}, engine.C1_RULES)

    def test_cache_cannot_hide_substantive_unknown_text_as_filler(self):
        context, record, _ = full_case()
        saved = copy.deepcopy(record)
        saved['segments'][-1].update(role='unknown', evidence_policy='excluded_non_evidential',
            fragment_audit={'id': 'D0002', 'safe_to_exclude': True, 'confidence': 0.99, 'reason': '无内容'})
        with self.assertRaisesRegex(ValueError, '非证据片段核验'):
            reuse_roles(context, record, saved)

    def test_audited_exact_input_fragment_can_be_reused_without_redrawing(self):
        context, record, _ = full_case()
        context['defense'][1].update(text='啊', role='unknown')
        record['segments'][-1].update(role='unknown', source='model', text_sha256=object_hash('啊'),
            fragment_audit={'id': 'D0002', 'safe_to_exclude': True, 'confidence': 0.9,
                            'reason': '问题前孤立的声音，没有答案或问题内容'})
        resolved, final = resolve_fragments(context, record, lambda *args: self.fail('already audited'), lambda *args: None)
        require_ready(resolved, final)
        restored, _ = reuse_roles(context, record, final)
        self.assertEqual(restored, resolved)

    def test_multi_goal_review_uses_one_call_without_goal_average(self):
        context, _, responses = full_case()
        task = responses['c1_task']
        second = copy.deepcopy(task['goals'][0])
        second['id'] = 'G02'
        second['parts'][0]['id'] = 'P02'
        task['goals'].append(second)
        review = responses['c1_review']
        second = copy.deepcopy(review['goals'][0])
        second['goal_id'] = 'G02'
        second['parts'][0]['part_id'] = 'P02'
        review['goals'].append(second)
        calls = []
        def model(stage, system, user):
            calls.append(stage)
            self.assertEqual(json.loads(user)['classroom'], context['teaching'])
            return copy.deepcopy(review), {}
        value, _ = run_stage('c1_review', engine.C1_RULES, context,
                             {'c1_task': task, 'c1_assess': review}, model, lambda *args: None)
        self.assertEqual(calls, ['c1_review'])
        self.assertEqual(value, review)

    def test_malformed_c1_json_has_bounded_structural_retry_and_preserved_error(self):
        context, _, responses = full_case()
        calls, records = [], []

        def model(stage, *args):
            calls.append(stage)
            if len(calls) == 1:
                error = ModelError('invalid JSON')
                error.partial_response = {'content': '{broken}', 'finish_reason': 'stop'}
                raise error
            return copy.deepcopy(responses[stage]), {}

        value, _ = run_stage('c1_task', engine.C1_RULES, context, {}, model,
                             lambda *args: records.append(args))
        self.assertEqual(value, responses['c1_task'])
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(row[0] == 'validation_errors' and row[2]['partial_response']['content'] == '{broken}' for row in records))

    def test_c1_source_index_completion_does_not_edit_quotes_meanings_or_score(self):
        context, _, responses = full_case()
        value = copy.deepcopy(responses['c1_assess'])
        goal = value['goals'][0]
        part = goal['parts'][0]
        goal['segment_ids'] = []
        part['segment_ids'] = []
        scope = part['meaning_scope']
        scope.update(uncovered_meanings=[], missing_required_meanings=['尚缺必要过程'])
        original_meanings = copy.deepcopy(scope['covered_meanings'])
        normalized, notes = complete_source_indexes(value, context)
        npart = normalized['goals'][0]['parts'][0]
        self.assertEqual(npart['segment_ids'], ['T0001'])
        self.assertEqual(normalized['goals'][0]['segment_ids'], ['T0001'])
        self.assertEqual(npart['meaning_scope']['covered_meanings'], original_meanings)
        self.assertEqual(npart['meaning_scope']['missing_required_meanings'], ['尚缺必要过程'])
        self.assertEqual(normalized['grade'], value['grade'])
        self.assertTrue(notes)
        with self.assertRaisesRegex(ValueError, 'fulfilled contradicts'):
            engine.validate('c1_assess', normalized, context, {'c1_task': responses['c1_task']}, engine.C1_RULES)

    def test_load_fresh_preserves_source_roles_and_binds_manual_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'data' / 'sample'
            processed = root / 'outputs' / 'sample' / 'processed'
            (data / 'transcripts').mkdir(parents=True)
            processed.mkdir(parents=True)
            rows = [{'index': 0, 'start': 10, 'end': 20, 'text': '制度建立', 'speaker': '1', 'stage': 'teaching'},
                    {'index': 1, 'start': 30, 'end': 35, 'text': '为什么？', 'speaker': '2', 'stage': 'defense'}]
            facts = {'candidate': {'candidate_id': 'sample'}, 'teaching_stage': {'start': 10, 'end': 20, 'duration': 10},
                     'events': {'status': 'formal', 'items': []}, 'quality': {'status': 'passed'}, 'transcript': {'items': rows}}
            (processed / 'facts.json').write_text(json.dumps(facts), encoding='utf-8')
            question = {'title': '制度', 'text': '制度建立', 'requirements': ['讲述制度'], 'scores': 'SECRET'}
            (data / 'manifest.json').write_text(json.dumps({'question': question, 'scores': ['SECRET']}), encoding='utf-8')
            raw = [dict(rows[0], role='candidate'), dict(rows[1], role='interviewer')]
            (data / 'transcripts/transcript.xfyun.json').write_text(json.dumps(raw), encoding='utf-8')
            context, _, record = load_fresh(processed / 'facts.json', root / 'data')
            self.assertEqual(context['teaching'][0]['role'], 'candidate')
            self.assertEqual(context['defense'][0]['role'], 'interviewer')
            self.assertNotIn('SECRET', json.dumps(context))
            override = {'input_sha256': record['input_sha256'], 'segments': [{
                'id': 'D0001', 'text_sha256': object_hash('为什么？'), 'role': 'candidate', 'reason': '人工确认系复述'}]}
            corrected, _, _ = load_fresh(processed / 'facts.json', root / 'data', override)
            self.assertEqual(corrected['defense'][0]['role'], 'candidate')
            question['requirements'] = ['另一要求']
            (data / 'manifest.json').write_text(json.dumps({'question': question}), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_fresh(processed / 'facts.json', root / 'data', override)


if __name__ == '__main__':
    unittest.main()
