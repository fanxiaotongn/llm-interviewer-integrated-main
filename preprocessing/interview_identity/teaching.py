import copy,re
from . import support as prep
VERSION = 'agent7_defense_only_roles_v3_20261119'


def teaching_scope(context, record):
    """No model classification of teaching. Preserve explicit source annotations."""
    context, record = copy.deepcopy(context), copy.deepcopy(record)
    records = {r['id']: r for r in record['segments']}
    stage = context['teaching_stage']
    notes = []
    for row in context['teaching']:
        saved = records[row['id']]
        if row.get('role') in prep.ROLES:
            # Explicit facts/source-transcript tags take precedence over a stage default.
            continue
        compact = re.sub(r'[\s，。！？、,.!?：:；;]', '', row['text'])
        at_start = row['start'] <= stage['start'] + 30
        at_end = row['start'] >= stage['end'] - 12
        start_marker = at_start and ('考生' in compact and '试讲' in compact and '开始' in compact)
        end_marker = at_end and compact in {'时间', '时间到', '时间到了', '好时间到', '好时间到了', '试讲时间到'}
        role = 'interviewer' if start_marker or end_marker else 'candidate'
        reason = ('试讲首尾明确流程提示；仅按边界规则隔离，不调用身份模型'
                  if role == 'interviewer' else '按用户确认的阶段定义：试讲正文为考生发言，不做逐句模型身份识别')
        row['role'] = role
        saved.update(role=role, source='teaching_boundary_rule' if role == 'interviewer' else 'teaching_stage_default',
                     reason=reason, preparation_version=VERSION)
        if role == 'interviewer':
            notes.append({'id': row['id'], 'text': row['text'], 'reason': reason})
    record['identity_scope'] = {'version': VERSION, 'model_classified_stage': 'defense',
                                'teaching_model_calls': 0, 'teaching_boundary_notes': notes}
    return context, record

def seed_defense(context, record, cached):
    """Reuse previous defense attribution only; never import old T decisions."""
    prep.restore_draft(context, record, {
        **cached,
        # The shared draft validator compares explicit source roles. Restore
        # source T roles for that validation; the saved T model decision is ignored.
        'segments': [next(r for r in record['segments'] if r['id'] == saved['id'])
                     if saved['id'].startswith('T') else saved for saved in cached['segments']],
    })
    by_id = {r['id']: r for r in cached['segments']}
    current = {r['id']: r for r in record['segments']}
    for row in context['defense']:
        old, target = by_id[row['id']], current[row['id']]
        # Keep original explicit roles. Unknown/low-confidence model decisions
        # are not transformed into trustworthy labels or non-evidence exclusions.
        if row.get('role') in prep.ROLES:
            continue
        if old.get('role') in prep.ROLES:
            target.clear()
            target.update(copy.deepcopy(old))
            row['role'] = old['role']
        elif prep.verified_exclusion(row, old):
            target.clear()
            target.update(copy.deepcopy(old))
            row['role'] = old.get('role')
        # Unresolved defense rows keep source='missing' so the same original
        # two-pass text-only procedure as candidate 2 handles them.
    return context, record
