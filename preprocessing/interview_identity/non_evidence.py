import copy,re
from pathlib import Path
from . import support as prep
from . import defense as evidence
VERSION = 'agent7_context_non_evidence_v5_20261119'
AUTHORITY = '用户明确要求：语气词及不影响识别考官问题和考生答案的话语可以忽略，不得因此阻断评分。'


def rebuild_source(folder):
    """Validate an unresolved v4 bundle without claiming its roles are ready."""
    folder = Path(folder)
    a = prep.read(folder / 'authorization.json')
    if a.get('version') != evidence.VERSION:
        raise ValueError('V5只接续可重建的V4答辩输入')
    context, _, record = prep.load_fresh(a['facts'], a['data_root'])
    if prep.object_hash(context) != a['source_context_sha256']:
        raise ValueError('V4原始输入已改变')
    if a.get('identity_seed_sha256'):
        seed = prep.read(folder / 'source_roles.json')
        if prep.object_hash(seed) != a['identity_seed_sha256']:
            raise ValueError('V4身份来源已改变')
        context, record = evidence.seed_defense(context, record, seed)
    context, record = evidence.teaching_scope(context, record)
    ids = [r['id'] for r in record['segments'] if r['id'].startswith('D') and r['role'] not in prep.ROLES]
    answers = [prep.read(folder / 'model_responses' / f'evidence_roles_{i}.json')['response'] for i in (1, 2)]
    if [prep.object_hash(r) for r in answers] != a['identity_response_sha256']:
        raise ValueError('V4独立身份响应已变化')
    context, record = evidence.combine(context, record, *answers, ids)
    if (prep.object_hash(context) != prep.object_hash(prep.read(folder / 'input.json')) or
            prep.object_hash(record) != prep.object_hash(prep.read(folder / 'roles.json'))):
        raise ValueError('V4待核验输入不能重建')
    return context, record, a

def apply(context, record):
    context, record = copy.deepcopy(context), copy.deepcopy(record)
    rows = context['defense']
    by_id = {r['id']: r for r in record['segments']}
    pending = set(record['unresolved_ids'])
    decisions = []
    role_decisions = []
    compact = lambda s: re.sub(r'[\s，。！？、,.!?：:；;]', '', s)
    for i, row in enumerate(rows):
        sid = row['id']
        if sid not in pending:
            continue
        saved = by_id[sid]
        a, b = saved.get('classification', {}), saved.get('independent_defense_audit', {})
        text = compact(row['text'])
        classes = [a.get('evidence_class'), b.get('evidence_class')]
        reason, anchor_ids = None, [sid]
        role, role_reason, role_anchors = None, None, []
        if text == '第' and i + 1 < len(rows):
            after = rows[i + 1]
            if (a.get('role') == b.get('role') == after.get('role') == 'interviewer' and
                re.match(r'^[一二三四五六七八九十]+个问题', compact(after['text'])) and
                0 <= after['start'] - row['end'] <= 1):
                role, role_reason, role_anchors = 'interviewer', '逐字连成“第…个问题”，两次角色一致，保留完整问题编号原话。', [after['id']]
        elif text == '与' and 0 < i < len(rows) - 1:
            before, after = rows[i - 1], rows[i + 1]
            prior_candidates = [r for r in rows[:i] if r.get('role') == 'candidate']
            if (a.get('role') == b.get('role') == 'candidate' and
                before.get('role') == after.get('role') == 'interviewer' and '与字' in compact(before['text']) and
                '如何把握' in after['text'] and prior_candidates and
                row.get('speaker') is not None and row['speaker'] == prior_candidates[-1].get('speaker') and
                0 <= row['start'] - before['end'] <= 1 and 0 <= after['start'] - row['end'] <= 1):
                role, role_reason, role_anchors = 'candidate', '考官明确“与字”后考生复述确认，考官随后继续问“如何把握”；两次角色一致，保留关键词。', [before['id'], after['id'], prior_candidates[-1]['id']]
        elif text in {'因为就是呃', '是的话'} and 0 < i < len(rows) - 1:
            before, after = rows[i - 1], rows[i + 1]
            if (a.get('role') == b.get('role') == before.get('role') == after.get('role') == 'candidate' and
                row.get('speaker') is not None and row['speaker'] == before.get('speaker') == after.get('speaker') and
                0 <= row['start'] - before['end'] <= 3 and 0 <= after['start'] - row['end'] <= 3):
                role, role_reason, role_anchors = 'candidate', '同一考生时间连续且语法相接的回答片段，两次角色一致；保留连接含义，不删除。', [before['id'], after['id']]
        if role:
            row['role'] = role
            saved.update(role=role, source='verified_text_boundary_v5', context_role_reason=role_reason)
            role_decisions.append({'id': sid, 'role': role, 'reason': role_reason, 'anchor_ids': role_anchors,
                                   'text_sha256': prep.object_hash(row['text'])})
            continue
        if (text in evidence.FILLER_ONLY and classes == ['filler_only', 'filler_only']):
            reason = '原话仅为孤立语气词，两次文字核验均确认无问答含义；身份置信度不阻断非证据排除。'
        elif (text == '是' and classes == ['filler_only', 'filler_only'] and 0 < i < len(rows) - 1 and
              a.get('role') == b.get('role') == 'interviewer'):
            before, after = rows[i - 1], rows[i + 1]
            if (before.get('role') == after.get('role') == 'candidate' and '什么' in before['text'] and
                '是不是' not in before['text'] and by_id[after['id']].get('evidence_class') == 'substantive' and
                len(compact(after['text'])) >= 8 and 0 <= row['start'] - before['end'] <= 1 and
                0 <= after['start'] - row['end'] <= 1):
                reason = '考生连续举例的“什么”问句与完整内容回答之间的单字，两次均认定无独立含义；保留前后完整表述，不猜测该字说话者。'
                anchor_ids += [before['id'], after['id']]
        elif text == '好' and classes == ['filler_only', 'filler_only'] and i + 1 < len(rows):
            after = rows[i + 1]
            if (after.get('role') == 'interviewer' and by_id[after['id']].get('evidence_class') == 'substantive' and
                after['start'] - row['end'] <= 3 and ('问题' in after['text'] or '？' in after['text'])):
                reason = '两次核验均确认“好”只是正式问题开始前的过渡语；完整考官问题紧随其后，不猜测短句身份。'
                anchor_ids.append(after['id'])
        elif (text in {'然后', '那么', '这个', '那个', '就是', '嗯然后', '啊然后'} and
              classes == ['filler_only', 'filler_only'] and i > 0 and i + 1 < len(rows)):
            before, after = rows[i - 1], rows[i + 1]
            if (before.get('role') == after.get('role') == 'candidate' and
                all(by_id[r['id']].get('evidence_class') == 'substantive' for r in (before, after)) and
                row['start'] - before['end'] <= 3 and after['start'] - row['end'] <= 3):
                reason = '同一考生连续实质回答之间的孤立填充连接词，两次核验均认为无独立问答含义；前后原话和顺序完整保留。'
                anchor_ids += [before['id'], after['id']]
        elif text in {'好', '好的', '好谢谢老师', '好的谢谢老师', '谢谢老师'}:
            following = rows[i + 1:i + 4]
            actual = next((r for r in following if r.get('role') == 'candidate' and
                len(compact(r['text'])) >= 8 and
                by_id[r['id']].get('evidence_class') == 'substantive'), None)
            if (actual and actual['start'] - row['end'] <= 5 and
                a.get('role') == b.get('role') == 'candidate' and
                all(c in {'filler_only', 'procedural_only', 'substantive'} for c in classes)):
                reason = '仅为回答起始应答语；紧随其后已有明确考生的完整实质回答，不改变问题或答案。'
                anchor_ids.append(actual['id'])
        elif text in {'这是问题', '回答完毕', '我的回答完毕', '回答结束'} and i > 0:
            all_rows = sorted(rows + context.get('excluded_segments', []), key=lambda r: r['start'])
            end = next((r for r in all_rows if r['id'].startswith('D') and r['start'] >= row['end'] and
                        ('面试结束' in compact(r['text']) or '答辩结束' in compact(r['text']))), None)
            before = rows[i - 1]
            if (end and end['start'] - row['end'] <= 2 and
                before.get('role') == 'candidate' and by_id[before['id']].get('evidence_class') == 'substantive' and
                len(compact(before['text'])) >= 8 and row['start'] - before['end'] <= 3):
                reason = '完整实质回答后、明确面试结束前的孤立结束短句，不含具体知识或新问题；不改写为其他话，不猜测身份。'
                anchor_ids += [before['id'], end['id']]
        elif all(c in {'unrelated', 'procedural_only'} for c in classes):
            prior = sorted([r for r in rows + context.get('excluded_segments', [])
                            if r['id'].startswith('D') and r['end'] <= row['start']],
                           key=lambda r: r['start'])
            end = next((r for r in reversed(prior) if
                '面试结束' in compact(r['text']) or '答辩结束' in compact(r['text'])), None)
            if end and all(by_id[r['id']].get('evidence_class') in
                           {'unrelated', 'procedural_only', 'filler_only'} for r in rows[i:]):
                reason = '明确面试结束提示之后的插话，两次核验均认定与实质问答无关；保留结束前全部问题与回答。'
                anchor_ids.append(end['id'])
        if (reason is None and classes == ['filler_only', 'filler_only'] and
              re.fullmatch(r'(?:然后|那么|就是|这样|嗯|呃|啊|额|唔|噢|哦|好|的|呢|吧)+', text) and len(text) <= 12):
            original_rows = sorted(rows + context.get('excluded_segments', []), key=lambda r: r['start'])
            closing = next((r for r in original_rows if r['id'].startswith('D') and r['start'] >= row['end'] and
                ('面试结束' in compact(r['text']) or '答辩结束' in compact(r['text']))), None)
            remaining = rows[i:]
            prior_answers = [r for r in rows[:i] if r.get('role') == 'candidate' and
                             by_id[r['id']].get('evidence_class') == 'substantive']
            tail_only = all(by_id[r['id']].get('classification', {}).get('evidence_class') == 'filler_only' and
                by_id[r['id']].get('independent_defense_audit', {}).get('evidence_class') == 'filler_only' and
                re.fullmatch(r'(?:然后|那么|就是|这样|嗯|呃|啊|额|唔|噢|哦|好|的|呢|吧)+', compact(r['text']))
                for r in remaining)
            if (closing and closing['start'] - row['end'] <= 10 and prior_answers and tail_only and
                0 <= row['start'] - prior_answers[-1]['end'] <= 6):
                reason = '完整实质回答与面试结束之间只剩两次均确认的口头填充结束语，不含新知识、否定或问题；实质答案保留。'
                anchor_ids += [prior_answers[-1]['id'], closing['id']]
        if reason:
            decisions.append({'id': sid, 'text_sha256': prep.object_hash(row['text']),
                              'reason': reason, 'anchor_ids': anchor_ids})
            saved.update(evidence_policy='excluded_by_context_non_evidence_v5',
                         exclusion_reason=reason, exclusion_authority=AUTHORITY)
    excluded = {d['id'] for d in decisions}
    context.setdefault('excluded_segments', []).extend(dict(r, usable_for_scoring=False,
        exclusion_reason=by_id[r['id']]['exclusion_reason'], exclusion_authority=AUTHORITY)
        for r in rows if r['id'] in excluded)
    context['defense'] = [r for r in rows if r['id'] not in excluded]
    record['excluded_non_evidential_ids'] = sorted(set(record.get('excluded_non_evidential_ids', [])) | excluded)
    attributed = {d['id'] for d in role_decisions}
    record['unresolved_ids'] = [sid for sid in record['unresolved_ids'] if sid not in excluded | attributed]
    record['status'] = 'needs_review' if record['unresolved_ids'] else 'resolved'
    record['context_non_evidence_version'] = VERSION
    record['context_non_evidence_decisions'] = decisions
    if role_decisions:
        record['context_role_decisions'] = role_decisions
    record['resolved_context_sha256'] = prep.object_hash(context)
    return context, record

def validate_bundle(folder, *, facts=None, data_root=None):
    folder = Path(folder)
    a = prep.read(folder / 'authorization.json')
    if a.get('version') != VERSION or a.get('user_authority') != AUTHORITY:
        raise ValueError('V5非证据排除授权不匹配')
    for value, name in ((facts, 'facts'), (data_root, 'data_root')):
        if value is not None and Path(value).resolve() != Path(a[name]).resolve():
            raise ValueError('V5来源路径不匹配')
    context, record, original = rebuild_source(a['source_bundle'])
    if (Path(original['facts']).resolve() != Path(a['facts']).resolve() or
        Path(original['data_root']).resolve() != Path(a['data_root']).resolve() or
        prep.object_hash(context) != a['source_context_sha256'] or
        prep.object_hash(record) != a['source_roles_sha256']):
        raise ValueError('V5排除所依据的V4输入已改变')
    context, record = apply(context, record)
    if (prep.object_hash(context) != prep.object_hash(prep.read(folder / 'input.json')) or
        prep.object_hash(record) != prep.object_hash(prep.read(folder / 'roles.json'))):
        raise ValueError('V5非证据排除结果不能重建')
    prep.require_ready(context, record)
    return context, record, a
