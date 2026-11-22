"""Bounded question analysis; merged scoring handles every goal in one request."""
import copy
import json

from .engine import build_prompt, validate, validate_assessment
from ..baseline.clients import ModelError
from .source_quotes import attach_source_quotes


def complete_source_indexes(value, context):
    """Propagate only existing child citation IDs upward; never edit a quotation."""
    value, notes = attach_source_quotes(value, context)
    known = {r['id'] for r in context['teaching']}

    def extend(row, child_ids, target):
        current = row.get('segment_ids')
        if (not isinstance(current, list) or not isinstance(child_ids, list)
                or any(sid not in known for sid in current + child_ids)):
            return
        added = [sid for sid in child_ids if sid not in current]
        if added:
            row['segment_ids'] = list(dict.fromkeys(current + added))
            notes.append({'target': target, 'added_child_source_ids': list(dict.fromkeys(added)),
                          'text_or_scores_changed': False})

    for goal in value.get('goals', []):
        for part in goal.get('parts', []):
            scope = part.get('meaning_scope', {})
            missing = scope.get('missing_required_meanings')
            uncovered = scope.get('uncovered_meanings')
            if (isinstance(missing, list) and isinstance(uncovered, list)
                    and all(isinstance(x, str) for x in missing + uncovered)):
                added = [x for x in missing if x not in uncovered]
                if added:
                    scope['uncovered_meanings'] = uncovered + added
                    notes.append({'target': goal.get('goal_id', '') + '/' + part.get('part_id', ''),
                                  'record_existing_required_gaps_in_uncovered': added,
                                  'text_or_scores_changed': False})
            for meaning in scope.get('covered_meanings', []):
                extend(part, meaning.get('segment_ids'), goal.get('goal_id', '') + '/' + part.get('part_id', ''))
            extend(goal, part.get('segment_ids'), goal.get('goal_id', ''))
    return value, notes


def decode_goal_transport(value):
    """Flattened JSON transport -> original contract, with no meaning/score edits."""
    if 'goal' not in value:
        return value
    goal = copy.deepcopy(value['goal'])
    parts = value.get('parts_by_id')
    if not isinstance(goal, dict) or not isinstance(parts, dict) or 'parts' in goal:
        raise ValueError('逐目标返回须为goal元数据与parts_by_id，goal不能嵌入parts')
    if any(not isinstance(part, dict) or part.get('part_id') != pid for pid, part in parts.items()):
        raise ValueError('parts_by_id键与part_id必须相符')
    goal['parts'] = list(parts.values())
    return {'whole_transcript_checked': value.get('whole_transcript_checked'), 'goals': [goal]}


def checked_call(stage, system, payload, check, model, persist):
    user = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else payload
    error = None
    usages = []
    for trial in range(1, 3):
        prompt = user if error is None else user + '\n上次返回未通过结构或契约校验：' + error + '\n根据原话重新核验，返回完整JSON，不自动封顶。'
        persist('prompts', f'{stage}_{trial}', {'system': system, 'user': prompt})
        try:
            value, usage = model(stage, system, prompt)
            usages.append(usage)
            persist('model_responses', f'{stage}_{trial}', {'response': value, 'usage': usage})
            if stage.endswith('_summary') and isinstance(payload, dict):
                expected = set(payload['output_schema'])
                extras = set(value) - expected
                if extras:
                    persist('normalization', f'{stage}_{trial}_extra_fields', {
                        'non_contract_field_names': sorted(extras), 'text_or_scores_changed': False})
                    value = {k: v for k, v in value.items() if k in expected}
            if isinstance(payload, dict) and 'parts_by_id' in payload.get('output_schema', {}):
                value = decode_goal_transport(value)
            if isinstance(payload, dict) and 'classroom' in payload:
                value, notes = complete_source_indexes(value, {'teaching': payload['classroom']})
                if notes:
                    persist('normalization', f'{stage}_{trial}', notes)
            elif stage.startswith(('c1_assess', 'c1_review')):
                original = json.loads(user)
                value, notes = complete_source_indexes(value, {'teaching': original['classroom']})
                if notes:
                    persist('normalization', f'{stage}_{trial}', notes)
            check(value)
            return value, {'attempts': usages}
        except (ValueError, KeyError, TypeError, AttributeError, ModelError) as exc:
            error = str(exc)
            persist('validation_errors', f'{stage}_{trial}', {'error': error,
                    'partial_response': getattr(exc, 'partial_response', None)})
            if isinstance(exc, ModelError) and not hasattr(exc, 'partial_response'):
                raise
            if trial == 2:
                raise ValueError(stage + ': ' + error) from exc


def run_stage(stage, rules, context, stages, model, persist):
    # The entry uses this for the single question-only call. Evidence for all
    # goals is carried together in assess/audit, never one call per goal.
    system, user = build_prompt(stage, rules, context, {}, stages)
    return checked_call(stage, system, user,
                        lambda value: validate(stage, value, context, stages, rules), model, persist)
