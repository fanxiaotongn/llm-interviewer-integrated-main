"""One persisted identity preparation shared by Agent1/2/5/7."""
import copy
import json
from pathlib import Path

from agents.agent7_seven.baseline.inputs import question_view, transcript_view, InputError
from agents.agent7_seven.baseline.clients import call_model, load_env
from agents.agent7_seven.shared_input import object_hash, require_ready, ROLES, ROLE_VERSION
from . import support, defense, human, non_evidence
from .teaching import teaching_scope


def context_from_facts(facts):
    if facts.get('events', {}).get('status') != 'formal' or facts.get('quality', {}).get('status') != 'passed':
        raise InputError('Agent7需要通过正式事件与媒体质量验收的facts')
    teaching = transcript_view(facts, 'teaching')
    if not teaching:
        raise InputError('缺少课堂原话')
    stage = facts.get('teaching_stage', {})
    if not all(type(stage.get(k)) in (int, float) for k in ('start', 'end', 'duration')):
        raise InputError('试讲阶段时间无效')
    return {'candidate_id': facts.get('candidate', {}).get('candidate_id'),
            'question': question_view({'question': facts.get('question')}),
            'teaching_stage': {k: stage[k] for k in ('start', 'end', 'duration')},
            'teaching': teaching, 'defense': transcript_view(facts, 'defense'),
            'events': [{k: row.get(k) for k in ('event_id', 'unit_id', 'type', 'start', 'end')}
                       for row in facts.get('events', {}).get('items', [])],
            'input_limitations': [] if transcript_view(facts, 'defense') else ['缺少可用考后答辩，不自动扣分；知识补救复核受限']}


def validate_bundle(folder):
    version = support.read(Path(folder) / 'authorization.json').get('version')
    if version == human.VERSION:
        return human.validate_bundle(folder)
    if version == non_evidence.VERSION:
        return non_evidence.validate_bundle(folder)
    if version == defense.VERSION:
        return defense.validate_bundle(folder)
    raise InputError('不支持的身份准备包版本')


def bind_bundle(facts, folder):
    """Rebuild authorized roles, then bind to current fresh question/raw words.

    Re-segmented teaching events may differ; role reuse requires identical source
    words, times, source indices and question, never a previous scoring input.
    """
    prepared, record, authorization = validate_bundle(folder)
    current = context_from_facts(facts)
    original = {r['id']: r for r in prepared['teaching'] + prepared['defense'] + prepared.get('excluded_segments', [])}
    fresh = {r['id']: r for r in current['teaching'] + current['defense']}
    if (current['question'] != prepared['question'] or current['candidate_id'] != prepared['candidate_id']
            or current['teaching_stage'] != prepared['teaching_stage'] or set(original) != set(fresh)):
        raise InputError('已核验身份包与当前题目/时间/片段集合不一致')
    for sid, row in fresh.items():
        saved = original[sid]
        for key in ('text', 'start', 'end', 'speaker', 'source_index'):
            if row.get(key) != saved.get(key):
                raise InputError('身份包与当前原始转写不一致：' + sid + '/' + key)
        if row.get('role') in ROLES and row['role'] != saved.get('role'):
            raise InputError('当前明确role与身份包冲突：' + sid)
        row['role'] = saved.get('role')
    excluded = {r['id'] for r in prepared.get('excluded_segments', [])}
    current['excluded_segments'] = copy.deepcopy(prepared.get('excluded_segments', []))
    for stage in ('teaching', 'defense'):
        current[stage] = [r for r in current[stage] if r['id'] not in excluded]
    record = copy.deepcopy(record)
    record['resolved_context_sha256'] = object_hash(current)
    record['workflow_rebinding'] = {'source_bundle': str(Path(folder).resolve()),
                                   'current_question_and_raw_segments_identical': True,
                                   'scoring_stages_reused': False}
    require_ready(current, record)
    return current, record, authorization


def new_record(context):
    rows = [{'id': r['id'], 'role': r.get('role'), 'source': 'facts' if r.get('role') in ROLES else 'missing',
             'text_sha256': object_hash(r['text'])} for r in context['teaching'] + context['defense']]
    return {'version': ROLE_VERSION, 'input_sha256': object_hash(context), 'manual_sha256': None,
            'segments': rows, 'excluded_non_evidential_ids': [], 'unresolved_ids': []}


def prepare(facts, env_file=None, *, bundle=None, artifact_dir=None, model=None):
    load_env(env_file)
    calls = []
    def persist(folder, name, value):
        if artifact_dir:
            support.write(Path(artifact_dir) / folder / (name + '.json'), value)
    if bundle:
        context, roles, authorization = bind_bundle(facts, bundle)
        persist('', 'bundle_binding', {'source': str(bundle), 'authorization': authorization,
                                      'current_input_sha256': object_hash(context), 'score_reuse': False})
    else:
        context = context_from_facts(facts)
        context, roles = teaching_scope(context, new_record(context))
        ids = [r['id'] for r in roles['segments'] if r['id'].startswith('D') and r.get('role') not in ROLES]
        answers = []
        for index in (1, 2):
            if ids:
                system, user = defense.prompt(context, ids, audit=index == 2)
                persist('prompts', f'defense_roles_{index}', {'system': system, 'user': user})
                value, usage = (model or call_model)(f'defense_roles_{index}', system, user)
                calls.append(usage)
                persist('responses', f'defense_roles_{index}', {'response': value, 'usage': usage})
            else:
                value = {'segments': []}
            answers.append(value)
        context, roles = defense.combine(context, roles, *answers, ids)
        if roles['unresolved_ids']:
            context, roles = non_evidence.apply(context, roles)
    persist('', 'input', context)
    persist('', 'roles', roles)
    # Missing substantive identity is recorded; never guessed to obtain a score.
    enriched = copy.deepcopy(facts)
    by_index = {r.get('index'): r for r in enriched.get('transcript', {}).get('items', [])}
    excluded = {r['id'] for r in context.get('excluded_segments', [])}
    for row in context['teaching'] + context['defense'] + context.get('excluded_segments', []):
        if row['source_index'] not in by_index:
            raise InputError('当前facts缺少原话索引：' + str(row['source_index']))
        dest = by_index[row['source_index']]
        dest['role'] = row.get('role')
        if row['id'] in excluded:
            dest['usable_for_scoring'] = False
    enriched['_agent7_context'], enriched['_agent7_roles'] = context, roles
    enriched['_agent7_identity_artifacts'] = str(artifact_dir) if artifact_dir else None
    metadata = {'status': roles['status'], 'available': roles['status'] == 'resolved',
                'source': 'verified_bundle' if bundle else 'shared_defense_text',
                'model_calls': len(calls), 'audio_identity_calls': 0, 'teaching_identity_calls': 0,
                'unresolved_ids': roles['unresolved_ids'], 'excluded_ids': sorted(excluded),
                'artifact_dir': str(artifact_dir) if artifact_dir else None}
    return enriched, metadata
