"""Fresh seven-part assessment; C1 v3 replaces the legacy C1 at aggregation."""
import copy
import json
from pathlib import Path

from .baseline.engine import evaluate as evaluate_baseline
from .baseline.clients import call_model
from .c1.engine import validate
from .c1.stages import run_stage
from .shared_input import c1_context, require_ready, object_hash
from .task_blueprint import content_tasks, fixed_task
from .source_validation import validate_role_sources

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / 'rubric.json').read_text(encoding='utf-8'))
C1_RULES = json.loads((HERE / 'c1/rubric.json').read_text(encoding='utf-8'))
BASE_RULES = json.loads((HERE / 'baseline/rubric.json').read_text(encoding='utf-8'))


def legacy_content_tasks(task):
    """One question-only content blueprint anchors C1 and the other six parts."""
    return content_tasks(task)


def aggregate(base, c1_stages):
    if 'criteria' not in base:
        return base
    result = copy.deepcopy(base)
    review = c1_stages['c1_review']
    grade = copy.deepcopy(review['grade'])
    grade['model_basis'] = grade['basis']
    grade['final_basis'] = grade['basis'] + '；C1 v3最终复核：' + review['impact_reason']
    old = {r['id']: r for r in base['criteria']}
    result['criteria'] = [dict(id='C1', **grade) if r['id'] == 'C1' else copy.deepcopy(r) for r in base['criteria']]
    grades = {r['id']: r for r in result['criteria']}
    result['boundaries'] = [b for b in result['boundaries'] if b['criterion'] != 'C1']
    # Shared section policy remains: off-topic/core-unimplemented /6, reading /8.
    # The former is now determined by the final C1 evidence, not its obsolete scaffold.
    result['content_caps'] = [c for c in result['content_caps'] if c['rule'] != 'off_topic_or_core_not_implemented']
    if review['overall_impact'] == 'core_absent':
        result['content_caps'].append({'rule': 'off_topic_or_core_not_implemented',
            'max_score': RULES['content_caps']['off_topic_or_core_not_implemented'], 'source': 'c1_v3_final_review'})
    notes = []
    if review['consistency']['status'] != 'consistent':
        notes.append({'criterion': 'C1', **review['consistency']})
    delivery = base['reviewed_classroom_features']['core_delivery']
    if ((review['overall_impact'] == 'core_absent' and delivery in ('mainline', 'complete'))
            or (review['overall_impact'] in ('none', 'local_gaps') and delivery == 'absent')):
        notes.append({'criterion': 'integration', 'status': 'needs_review',
                      'reason': 'C1最终证据与其他维度使用的主体实施状态矛盾，须复核共享事实'})
    # Ordinary scoring uncertainty is decided in the merged audit. A real
    # contradiction is never hidden by clearing pending_reviews or renamed scored.
    if notes:
        raise ValueError('终审未完成一致裁决：' + json.dumps(notes, ensure_ascii=False))
    sections = []
    for section in RULES['sections']:
        values = [grades[key]['score'] for key in section['criteria']]
        raw = round(sum(values), 1) if all(v is not None for v in values) else None
        caps = [c['max_score'] for c in result['content_caps']] if section['id'] == 'content' else []
        sections.append({**section, 'before_section_caps': raw, 'score': min([raw] + caps) if raw is not None else None})
    total = round(sum(s['score'] for s in sections), 1) if all(s['score'] is not None for s in sections) else None
    result.update(version=RULES['version'], sections=sections, pending_reviews=[],
                  status='scored' if total is not None else 'incomplete',
                  score={'value': total, 'max': 35}, provisional_score=None,
                  reviewed_c1_goals=copy.deepcopy(review))
    result['classroom_initial']['C1'] = copy.deepcopy(c1_stages['c1_assess']['grade'])
    result['before_boundaries']['C1'] = copy.deepcopy(grade)
    for key in ('defense_adjustments', 'review_adjustments'):
        result[key] = [r for r in result.get(key, []) if r['criterion'] != 'C1']
    result['review_adjustments'].append({'criterion': 'C1', 'type': 'c1_v3_independent_review',
        'before': c1_stages['c1_assess']['grade']['score'], 'after': grade['score'], 'reason': review['impact_reason']})
    result['stages'].update(copy.deepcopy(c1_stages))
    result['integration'] = {'fresh_other_six_assessments': True, 'previous_scores_used': False,
        'C1_version': C1_RULES['version'], 'C3_policy': 'original_no_core_cap', 'O_policy': 'original_no_core_cap',
        'weights': {r['id']: r['max_score'] for r in RULES['criteria']},
        'legacy_C1_boundaries_disabled': True, 'duplicate_legacy_C1_scored': False,
        'main_workflow_connected': False}
    result['integration'].update(question_analysis_calls=1, normal_generation_calls=4,
                                 terminal_decision_required=True, task_blueprint_reused=True)
    assert all(grades[k] == old[k] for k in old if k != 'C1'), 'aggregation changed a non-C1 score'
    return result


def evaluate(context, roles, images, knowledge, *, model_call=call_model, retrieve=None, persist=None, event_context=None):
    """Four calls per lesson: c1_task (front) -> assess -> board -> audit.

    c1_task fixes one question-only blueprint that anchors both C1 and the other
    six parts. Two merged text calls and one visual call retain the evidence
    contracts. The audit resolves ordinary scoring doubts in the same response.
    """
    require_ready(context, roles)
    persist = persist or (lambda *args: None)
    ccontext = c1_context(context)
    cstages, cusage = {}, {}
    value, usage = run_stage('c1_task', C1_RULES, ccontext, cstages, model_call, persist)
    cstages['c1_task'] = value
    cusage['c1_task'] = usage
    persist('stages', 'c1_task', value)
    fixed_tasks = legacy_content_tasks(cstages['c1_task'])
    task = fixed_task(cstages['c1_task'])
    persist('stages', 'task', task)
    c1 = {'task': cstages['c1_task'], 'context': ccontext, 'rules': C1_RULES,
          'blueprint': fixed_tasks, 'fixed_task': task, 'active_rules': RULES, 'event_context': event_context}

    def model(stage, system, user, submitted_images=None):
        system += ('\n统一身份是已确认输入，禁止重新分配。历史命题只取candidate原话；'
                   '答辩question只能取interviewer，answer只能取candidate。'
                   'c1_assess子任务负责C1初评，c1_review子任务负责C1终审；其他子任务不另评C1。'
                   '固定题目目标只作输入，不输出task、不改编号、不重新拆分。不能恢复单个core缺失自动2.9边界。')
        persist('actual_prompts', f'{stage}_{object_hash(user)[:12]}', {'system': system, 'user': user})
        response, usage = model_call(stage, system, user, submitted_images)
        persist('actual_responses', f'{stage}_{object_hash(user)[:12]}', {'response': response, 'usage': usage})
        return response, usage

    base = evaluate_baseline(context, BASE_RULES, images, knowledge,
                             model_call=model, retrieve=retrieve, persist=persist, c1=c1)
    if 'criteria' in base:
        c1_stages = {name: base['stages'][name] for name in ('c1_task', 'c1_assess', 'c1_review')}
        result = aggregate(base, c1_stages)
    else:
        result = base
        result.setdefault('stages', {}).update(copy.deepcopy(cstages))
        result['version'] = RULES['version']
    result.setdefault('calls', {}).update(cusage)
    result['input_sha256'] = object_hash(context)
    result['role_input_sha256'] = roles['input_sha256']
    if event_context:
        result['teaching_process'] = copy.deepcopy(event_context)
        result.setdefault('integration', {}).update(event_evidence_version=event_context['version'],
            event_context_sha256=event_context['sha256'], event_context_in_text_assessment=True)
    result['excluded_non_evidential_segments'] = copy.deepcopy(context.get('excluded_segments', []))
    for row in context.get('excluded_segments', []):
        result.setdefault('source_index', {})[row['id']] = {'kind': 'unattributed_non_evidential', **row}
    return result
