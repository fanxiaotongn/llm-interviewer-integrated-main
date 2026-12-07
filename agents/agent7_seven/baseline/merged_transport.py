"""One normal call and at most one exceptional repair per merged transport."""
import copy

from .clients import ModelError, complete_object_prefix
from .prompts import build_merged_prompt, merged_parts
from .validation import ContractError, require, validate
from ..c1.engine import validate as validate_c1
from ..c1.stages import complete_source_indexes
from ..c1.transport import decode as decode_c1
from ..source_validation import validate_role_sources


DEPENDENCIES = {
    'fact_scan': (), 'c1_assess': (), 'teaching': ('fact_scan', 'c1_assess'),
    'defense_analysis': ('fact_scan', 'teaching'), 'fact_verify': (),
    'defense_review': ('fact_verify',), 'c1_review': (),
    'decision_review': ('fact_verify', 'c1_review'),
}


def terminal_c1(value):
    require(value['consistency']['status'] == 'consistent',
            'C1终审须在本次返回内完成证据、功能、档位及分数裁决；普通档内犹豫不是人工复核理由')
    require(all(p['evidence_audit']['status'] in ('supported', 'corrected')
                for g in value['goals'] for p in g['parts']),
            'C1证据应原话支持或已缩小纠正，不能遗留未决覆盖')


def validate_parts(response, pending, accepted, stages, rules, context, knowledge, images, c1,
                   *, prefix_only=False):
    """Validate complete subcontracts identically for full or partial transports."""
    from .engine import normalize_contract
    errors, notes = {}, []
    if (not isinstance(response, dict) or set(response) - set(pending)
            or not prefix_only and set(response) != set(pending)):
        return {part: '顶层键必须恰好为请求子任务；不允许生成task或重写已通过子任务'
                for part in pending}, notes
    for part in pending:
        if part not in response:
            errors[part] = '该子任务没有完整可解析的JSON，须按output_schema重新返回'
            continue
        dependencies = list(DEPENDENCIES[part])
        if part == 'decision_review' and context['defense']:
            dependencies.append('defense_review')
        if any(dep in errors for dep in dependencies):
            errors[part] = '前序子任务未通过，须与其一起恢复后重新判断'
            continue
        try:
            sub = copy.deepcopy(response[part])
            transport_notes = []
            if part.startswith('c1_'):
                sub, transport_notes = decode_c1(sub, c1['task'])
            role_notes = validate_role_sources(part, sub, context)
            available = {**stages, **accepted}
            if part.startswith('c1_'):
                sub, added = complete_source_indexes(sub, c1['context'])
                validate_c1(part, sub, c1['context'], {'c1_task': c1['task']}, c1['rules'])
                if part == 'c1_review':
                    terminal_c1(sub)
            else:
                sub, added = normalize_contract(part, sub, available, knowledge, context)
                validate(part, sub, context, knowledge, images, available, rules)
            notes += transport_notes + role_notes + added
            accepted[part] = sub
        except (ContractError, KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            errors[part] = str(error)
    return errors, notes


def execute(transport, rules, context, knowledge, images, stages, model_call, persist, c1, calls):
    all_parts = merged_parts(transport, context)
    pending = list(all_parts)
    accepted, errors, previous_json_error = {}, {}, None
    history = calls.setdefault(transport, [])
    for attempt in range(1, 3):
        active = {**stages, **accepted}
        system, user = build_merged_prompt(transport, pending, context, knowledge, active, c1)
        if errors:
            import json
            payload = json.loads(user)
            payload['repair_errors'] = errors
            payload['repair_scope'] = '只返回失败子任务及其依赖下游；validated_subtasks不得重写，不提供目标分数'
            if previous_json_error:
                payload['previous_json_error'] = previous_json_error
                payload['repair_scope'] += '；严格使用本次output_schema的C1编号字典，不嵌套goals/parts数组'
            user = json.dumps(payload, ensure_ascii=False)
        name = transport if attempt == 1 else transport + '_repair'
        if persist:
            persist('prompts', f'{name}_{attempt}', {'system': system, 'user': user})
        try:
            response, usage = model_call(name, system, user, None)
        except ModelError as error:
            partial = getattr(error, 'partial_response', None)
            entry = {'attempt': attempt, 'validation': 'failed', 'error': str(error),
                     'partial_response': partial, 'requested_parts': list(pending)}
            history.append(entry)
            if partial:
                entry['usage'] = {k: partial[k] for k in ('model', 'max_output_tokens', 'usage') if k in partial}
                previous_json_error = partial.get('json_error') or {'message': str(error)}
                prefix = complete_object_prefix(partial.get('content'))
                # Only an unambiguous proper prefix is eligible. Do not scan
                # past malformed C1 or accept an entire invalid root as a score.
                if (prefix and len(prefix) < len(pending)
                        and list(prefix) == pending[:len(prefix)]):
                    errors, notes = validate_parts(prefix, pending, accepted, stages, rules,
                        context, knowledge, images, c1, prefix_only=True)
                    entry.update(accepted_parts=list(accepted), validation_errors=errors,
                                 contract_normalizations=notes, reused_complete_prefix=list(prefix))
                    if persist:
                        for part in accepted:
                            persist('stages', part, accepted[part])
                else:
                    errors = {part: '返回JSON无效，须完整返回本子任务；' + str(error) for part in pending}
                pending = [part for part in all_parts if part not in accepted]
            if persist:
                persist('model_responses', f'{name}_{attempt}', entry)
            # Payment/auth/network failures have their own bounded client policy;
            # do not regenerate a scoring response for them.
            if partial is None or attempt == 2:
                raise
            continue
        entry = {'attempt': attempt, 'response': response, 'usage': usage, 'requested_parts': list(pending)}
        history.append(entry)
        errors, notes = validate_parts(response, pending, accepted, stages, rules,
                                       context, knowledge, images, c1)
        entry.update(validation='passed' if not errors else 'failed', validation_errors=errors,
                     accepted_parts=list(accepted), contract_normalizations=notes)
        if persist:
            persist('model_responses', f'{name}_{attempt}', entry)
            for part in accepted:
                persist('stages', part, accepted[part])
        if not errors:
            return {part: accepted[part] for part in all_parts}
        pending = [part for part in all_parts if part not in accepted]
        if attempt == 2:
            raise ContractError(transport + '有界恢复后仍未通过：' + repr(errors))
    raise AssertionError('unreachable')
