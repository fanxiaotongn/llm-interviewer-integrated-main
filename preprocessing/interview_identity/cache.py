from agents.agent7_seven.shared_input import ROLE_VERSION,ROLES,verified_exclusion,require_ready,object_hash

def reuse_roles(context, record, cached):
    if (cached.get('version') != ROLE_VERSION or cached.get('input_sha256') != record['input_sha256']
            or cached.get('manual_sha256') != record['manual_sha256'] or cached.get('status') != 'resolved'):
        raise ValueError('身份缓存版本、输入或人工修正已变化；须重新核验身份')
    rows = cached.get('segments', [])
    by_id = {r['id']: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {r['id'] for r in record['segments']}:
        raise ValueError('身份缓存片段集合不匹配')
    for row in context['teaching'] + context['defense']:
        saved = by_id[row['id']]
        excluded = verified_exclusion(row, saved)
        if saved.get('evidence_policy') == 'excluded_non_evidential' and not excluded:
            raise ValueError('身份缓存缺少有效的非证据片段核验：' + row['id'])
        if (saved.get('text_sha256') != object_hash(row['text']) or (saved.get('role') not in ROLES and not excluded)
                or (row.get('role') in ROLES and row['role'] != saved['role'])):
            raise ValueError('身份缓存原话或可信标注不匹配：' + row['id'])
        row['role'] = saved['role']
    excluded = {sid for sid, saved in by_id.items() if saved.get('evidence_policy') == 'excluded_non_evidential'}
    if excluded:
        context['excluded_segments'] = [dict(r, usable_for_scoring=False) for r in context['teaching'] + context['defense'] if r['id'] in excluded]
        for key in ('teaching', 'defense'):
            context[key] = [r for r in context[key] if r['id'] not in excluded]
    else:
        context['excluded_segments'] = []
    require_ready(context, cached)
    return context, cached
