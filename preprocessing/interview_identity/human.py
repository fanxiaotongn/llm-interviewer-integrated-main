import copy
from pathlib import Path
from . import support as prep
VERSION = 'agent7_human_identity_non_evidence_v4_20261119'
IGNORE_AUTHORIZATION = '用户明确确认：本次导出中未勾选的剩余待核验片段为语气词或与答辩无关的话语，可以忽略，不参与问题识别和评分；保留原话，不猜测身份。'


def apply_case(context, original_record, cached, decision, *, ignore_unselected=False):
    """Rebuild the scored view using exact source IDs; no renumbering or text edits."""
    context, cached = prep.restore_draft(context, original_record, cached)
    if decision.get('input_sha256') != original_record['input_sha256']:
        raise ValueError('人工决定输入摘要不匹配')
    if decision.get('source_roles_sha256') != prep.object_hash(cached):
        raise ValueError('人工决定所依据的角色文件已变化')
    pending = set(cached.get('unresolved_ids', []))
    selected = decision.get('segments')
    ignored = decision.get('unresolved_ids')
    if not isinstance(selected, list) or not isinstance(ignored, list):
        raise ValueError('人工决定必须包含segments和unresolved_ids数组')
    ids = [r.get('id') for r in selected]
    if len(set(ids)) != len(ids) or len(set(ignored)) != len(ignored):
        raise ValueError('人工决定编号重复')
    if set(ids) & set(ignored) or set(ids) | set(ignored) != pending:
        raise ValueError('人工选择及未选择必须完整且互斥地覆盖原待核验编号')
    if any(not isinstance(sid, str) or not sid.startswith('D') for sid in pending):
        raise ValueError('只处理答辩D片段，不扩展到试讲')
    rows = {r['id']: r for r in context['teaching'] + context['defense']}
    records = {r['id']: r for r in cached['segments']}
    for choice in selected:
        sid = choice['id']
        if choice.get('text_sha256') != prep.object_hash(rows[sid]['text']):
            raise ValueError('人工决定原话摘要不匹配：' + sid)
        if choice.get('role') not in prep.ROLES or not isinstance(choice.get('reason'), str) or not choice['reason'].strip():
            raise ValueError('人工决定角色或依据无效：' + sid)
        records[sid].update(role=choice['role'], source='human_review',
                            human_decision=copy.deepcopy(choice), evidence_policy='included')
        rows[sid]['role'] = choice['role']
    previously_excluded = {r['id'] for r in cached['segments'] if prep.verified_exclusion(rows[r['id']], r)}
    newly_excluded = set(ignored) if ignore_unselected else set()
    for sid in newly_excluded:
        records[sid].update(evidence_policy='excluded_by_user_as_non_evidential',
                            exclusion_authority='explicit_user_instruction_20261119',
                            exclusion_reason=IGNORE_AUTHORIZATION)
        # Non-evidence is not equivalent to "interviewer". Identity stays unknown.
        records[sid]['role'] = 'unknown'
        rows[sid]['role'] = 'unknown'
    excluded = previously_excluded | newly_excluded
    context['excluded_segments'] = [dict(r, usable_for_scoring=False,
        exclusion_reason=records[r['id']].get('exclusion_reason', '既有孤立语气词非证据核验'),
        exclusion_authority=records[r['id']].get('exclusion_authority', 'previous_fragment_audit'))
        for r in context['teaching'] + context['defense'] if r['id'] in excluded]
    for stage in ('teaching', 'defense'):
        context[stage] = [r for r in context[stage] if r['id'] not in excluded]
    cached.update(excluded_non_evidential_ids=sorted(excluded),
                  unresolved_ids=[r['id'] for r in cached['segments']
                                  if r['role'] not in prep.ROLES and r['id'] not in excluded],
                  human_review_version=VERSION, human_decision_sha256=prep.object_hash(decision),
                  human_exclusion_authorized=ignore_unselected)
    cached['status'] = 'needs_review' if cached['unresolved_ids'] else 'resolved'
    cached['resolved_context_sha256'] = prep.object_hash(context)
    if cached['status'] == 'resolved':
        prep.require_ready(context, cached)
    return context, cached

def validate_bundle(folder, *, facts=None, data_root=None):
    folder = Path(folder)
    authorization = prep.read(folder / 'authorization.json')
    if authorization.get('version') != VERSION:
        raise ValueError('人工复核输入版本无效')
    source_facts = Path(authorization['facts'])
    if facts is not None and Path(facts).resolve() != source_facts.resolve():
        raise ValueError('评分facts路径与人工复核来源不同')
    root = Path(authorization['data_root'])
    if data_root is not None and Path(data_root).resolve() != root.resolve():
        raise ValueError('评分data-root与人工复核来源不同')
    context, _, record = prep.load_fresh(source_facts, root)
    original = prep.read(folder / 'source_input.json')
    if prep.object_hash(context) != prep.object_hash(original):
        raise ValueError('原始题目或转写输入已改变，禁止使用旧人工决定')
    cached = prep.read(folder / 'source_roles.json')
    decision = prep.read(folder / 'human_decision.json')
    if (authorization['source_roles_sha256'] != prep.object_hash(cached)
            or authorization['human_decision_sha256'] != prep.object_hash(decision)):
        raise ValueError('人工复核归属或排除依据已改变')
    if authorization.get('ignore_unselected') and authorization.get('ignore_authorization') != IGNORE_AUTHORIZATION:
        raise ValueError('缺少用户明确同意忽略未勾选片段的记录')
    rebuilt_context, rebuilt_roles = apply_case(context, record, cached, decision,
        ignore_unselected=authorization.get('ignore_unselected') is True)
    if (prep.object_hash(rebuilt_context) != prep.object_hash(prep.read(folder / 'input.json'))
            or prep.object_hash(rebuilt_roles) != prep.object_hash(prep.read(folder / 'roles.json'))):
        raise ValueError('保存的人工复核输入或角色与可重建结果不一致')
    prep.require_ready(rebuilt_context, rebuilt_roles)
    return rebuilt_context, rebuilt_roles, authorization
