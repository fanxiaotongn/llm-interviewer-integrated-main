"""Fail closed on invalid sources/structures; semantic judgments remain reviewable model output."""
import math
from .inputs import reference_index
from .decision_validation import validate_decision

class ContractError(ValueError):
    pass

def require(test, message):
    if not test:
        raise ContractError(message)

def explanation(row, key):
    require(isinstance(row.get(key), str) and bool(row[key].strip()), key+' requires explanation')

def qualified_missing(task, rows):
    parts = {p['id']:p for t in task['content_tasks'] for p in t['essential_parts']}
    return [p for t in rows for p in t['parts']
            if parts[p['part_id']]['importance']=='core' and p['status'] in ('absent','mentioned')
            and p.get('whole_transcript_checked') is True and bool(p.get('missing_function','').strip())]

def enum(value, options, label):
    require(value in options.split('|'), f'{label} invalid enum: {value}')

def ids(values, allowed, label, nonempty=False):
    require(isinstance(values, list), f'{label} must be array')
    require(not nonempty or bool(values), f'{label} needs source IDs')
    require(len(values) == len(set(values)), f'{label} repeated ID')
    require(all(v in allowed for v in values), f'{label} unknown IDs: {set(values)-set(allowed)}')

def indexed(rows, key='id'):
    require(isinstance(rows, list), 'expected array')
    require(all(isinstance(r, dict) and isinstance(r.get(key), str) for r in rows), f'missing {key}')
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), f'duplicate {key}')
    return result

def selected_band(rules, key, score):
    criterion = next(r for r in rules['criteria'] if r['id'] == key)
    require(type(score) in (int, float) and math.isfinite(score), f'{key} nonfinite score')
    require(abs(score*10-round(score*10)) < 1e-6, f'{key} requires one decimal')
    bands = [b for b in criterion['bands'] if b['range'][0] <= score <= b['range'][1]]
    require(bool(bands), f'{key} score outside bands: {score}')
    return bands[0]

def grade(row, key, rules, sources, board=False):
    if board and row.get('score') is None:
        require(row.get('band_id') is None, 'unobservable board band must be null')
        return
    band = selected_band(rules, key, row.get('score'))
    require(row.get('band_id') == band['id'], f'{key} score/band mismatch; expected {band["id"]}')
    ids(row.get('evidence_ids'), sources, key, nonempty=True)
    for field in ('basis', 'limitation', 'why_not_lower', 'why_not_higher'):
        require(isinstance(row.get(field), str) and bool(row[field].strip()), f'{key}.{field} required')

def coverage(rows, task, tids):
    got = indexed(rows, 'task_id')
    require(set(got) == {r['id'] for r in task['content_tasks']}, 'task_coverage must cover all content tasks')
    for target in task['content_tasks']:
        parts = indexed(got[target['id']]['parts'], 'part_id')
        require(set(parts) == {p['id'] for p in target['essential_parts']}, 'coverage missing/unknown essential part')
        for p in parts.values():
            enum(p['status'], 'fulfilled|partial|mentioned|absent', 'part.status')
            ids(p['segment_ids'], tids, 'coverage.segment_ids', p['status'] != 'absent')
            require(bool(p.get('reason')), 'coverage needs reason')
            require(type(p.get('whole_transcript_checked')) is bool, 'whole_transcript_checked must be boolean')
            if p['status'] in ('absent','mentioned'):
                require(p['whole_transcript_checked'], 'absence/mention requires full transcript check')
                definition = next(x for x in target['essential_parts'] if x['id']==p['part_id'])
                if definition['importance']=='core': explanation(p,'missing_function')

def interaction(value, tids):
    enum(value['response_handling'], 'none|formulaic|simple|substantive', 'interaction')
    for k in ('question_segment_ids', 'feedback_segment_ids'):
        ids(value[k], tids, k)
    if value['response_handling'] == 'substantive':
        require(bool(value['feedback_segment_ids']), 'substantive interaction requires actual feedback T IDs')
    require(isinstance(value.get('chains'),list), 'interaction chains required')
    for chain in value['chains']:
        ids(chain['question_segment_ids'],tids,'chain questions',True)
        ids(chain['answer_segment_ids'],tids,'chain answers')
        ids(chain['feedback_segment_ids'],tids,'chain feedback')
        enum(chain['function'],'none|formulaic|simple|explanation|followup|correction|synthesis','chain function')
        explanation(chain,'reason')
        if chain['function'] in ('explanation','followup','correction','synthesis'):
            require(bool(chain['feedback_segment_ids']),'substantive chain needs feedback')
    if value['response_handling']=='substantive':
        require(any(c['function'] in ('explanation','followup','correction','synthesis') for c in value['chains']),
                'substantive interaction needs substantive chain')

def organization(value, tids):
    enum(value['activity_status'], 'not_required|absent|announced|misaligned|partial|implemented', 'activity')
    enum(value['summary_status'], 'absent|label_only|partial|effective', 'summary')
    enum(value['time_impact'], 'none|local|major', 'time impact')
    for k in ('activity_segment_ids', 'summary_segment_ids'):
        ids(value[k], tids, k)
    if value['activity_status'] in ('partial', 'implemented', 'announced', 'misaligned'):
        require(bool(value['activity_segment_ids']), 'claimed activity needs classroom source')
    if value['summary_status'] != 'absent':
        require(bool(value['summary_segment_ids']), 'claimed summary needs classroom source')
    chains = value.get('activity_chains', [])
    indexed(chains)
    for chain in chains:
        explanation(chain, 'task'); explanation(chain, 'theme_link_reason'); explanation(chain, 'reason')
        for field in ('task_segment_ids', 'process_segment_ids', 'output_segment_ids',
                      'feedback_segment_ids', 'closure_segment_ids'):
            ids(chain.get(field), tids, 'activity chain ' + field, field == 'task_segment_ids')

def queries(rows):
    require(isinstance(rows, list) and len(rows) <= 6, 'lookup_queries maximum 6')
    for row in rows:
        require(isinstance(row.get('query'), str) and 0 < len(row['query']) <= 400, 'invalid query')
        require(isinstance(row.get('topic'), str) and bool(row['topic']), 'invalid query topic')
        require(isinstance(row.get('keywords'), list) and 1 <= len(row['keywords']) <= 16, 'query keywords 1..16')
        require(all(isinstance(k, str) and k.strip() for k in row['keywords']), 'invalid keywords')

def claims(rows, sources):
    indexed(rows)
    for row in rows:
        ids(row.get('segment_ids'), sources, 'claim.segment_ids', True)
        require(bool(row.get('proposition')) and bool(row.get('topic')), 'claim requires proposition/topic')

def verdicts(rows, scan, refs, corrections):
    got = indexed(rows, 'claim_id')
    require(set(got) == set(indexed(scan)), 'verdicts must cover every claim exactly once')
    for row in rows:
        enum(row['status'], 'supported|confirmed_error|uncertain', 'verdict')
        enum(row['scope'], 'core|local', 'scope')
        enum(row['impact'], 'minor|substantial|fundamental', 'impact')
        ids(row['reference_ids'], refs, 'verdict.reference_ids', row['status'] != 'uncertain')
        if row.get('transcript_support_ids'):
            ids(row['transcript_support_ids'], corrections, 'transcript support IDs')
        ids(row['correction_segment_ids'], corrections, 'correction IDs')
        require(bool(row.get('reason')), 'verdict reason required')
        for key in ('candidate_meaning','reference_meaning','context_check'): explanation(row,key)
        enum(row.get('evidence_relation'),'direct_support|direct_conflict|insufficient|transcription_ambiguous','evidence relation')
        if row['status']=='confirmed_error':
            require(row['evidence_relation']=='direct_conflict','confirmed error needs direct conflict, not absence from source')
            explanation(row,'conflict')
            if row['scope']=='core': explanation(row,'core_impact')
        if row['status']=='supported':
            require(row['evidence_relation']=='direct_support',
                    str(row['claim_id']) + ': supported needs direct support；当前evidence_relation=' + str(row['evidence_relation'])
                    + '，请依据原话及参考材料判断支持还是不充分，不得仅因未发现反证就判supported')

def validate(stage, value, context, knowledge, images, stages, rules):
    require(isinstance(value, dict), 'output must be object')
    tids = {r['id']: r for r in context['teaching']}
    dids = {r['id']: r for r in context['defense']}
    refs = reference_index(context, knowledge)
    if stage == 'task':
        indexed(value['content_tasks']); indexed(value['performance_requirements'])
        rids = {r['id'] for r in context['question']['requirements']}
        covered, pids = set(), set()
        for r in value['content_tasks'] + value['performance_requirements']:
            ids(r['requirement_ids'], rids, 'requirement_ids', True)
            covered.update(r['requirement_ids'])
        require(covered == rids, 'each basic requirement must be routed')
        for row in value['content_tasks']:
            enum(row['kind'], 'process|concept|explanation', 'task.kind')
            parts = indexed(row['essential_parts'])
            require(bool(parts) and not (pids & parts.keys()), 'essential part IDs must be unique')
            pids.update(parts)
            for p in parts.values():
                ids([p['source_ref']], {'QTEXT', 'QSIDEBAR'}, 'part.source_ref')
                enum(p.get('importance'),'core|support|detail','part importance')
                explanation(p,'requirement_link'); explanation(p,'missing_consequence')
            require(any(p['importance']=='core' for p in parts.values()),'each content task needs a core part')
        for row in value['performance_requirements']:
            enum(row['dimension'], 'A|I|B|O', 'requirement dimension')
            enum(row['kind'], 'activity|questions|summary|duration|introduction|board', 'requirement kind')
            if row['kind'] in ('activity', 'summary', 'duration'):
                require(row['dimension'] == 'O', 'activity/summary/duration must route O')
            if row['kind'] == 'questions':
                require(row['dimension'] == 'I', 'questions must route I')
        return
    if stage == 'fact_scan':
        claims(value['claims'], tids); queries(value['lookup_queries']); return
    if stage == 'fact_verify':
        verdicts(value['verdicts'], stages['fact_scan']['claims'], refs, tids); return
    if stage == 'teaching':
        require(set(value['grades']) == {'A', 'C2', 'C3', 'I', 'O'}, 'exactly five non-C1 classroom grades')
        for k, row in value['grades'].items():
            grade(row, k, rules, tids)
        coverage(value['task_coverage'], stages['task'], tids)
        enum(value['core_delivery'], 'absent|fragmentary|mainline|complete', 'core delivery')
        transform = value['transformation']
        enum(transform['predominant'], 'reading|mixed|processed', 'transformation predominant')
        enum(transform['coverage'], 'none|isolated|some_key|most_key|comprehensive', 'transformation coverage')
        for row in transform['examples']:
            ids(row['segment_ids'], tids, 'transformation IDs', True)
            if row.get('material_ref') is not None:
                ids([row['material_ref']], refs, 'material_ref')
            ids(row['claim_ids'], indexed(stages['fact_scan']['claims']), 'transformation claim IDs')
            enum(row['kind'], 'verbatim|paraphrase|explanation|analysis', 'transformation kind')
        analyses = indexed(transform['core_task_analysis'],'task_id')
        require(set(analyses)=={t['id'] for t in stages['task']['content_tasks']},'processing analysis must cover all tasks')
        for row in analyses.values():
            enum(row['mode'],'reading|mixed|processed|unimplemented','task processing mode')
            ids(row['segment_ids'],tids,'task processing source',row['mode']!='unimplemented')
            explanation(row,'reason')
        interaction(value['interaction'], tids); organization(value['organization'], tids); return
    if stage == 'defense_analysis':
        qas = indexed(value['qa'])
        require(bool(qas), 'defense present but no QA analyzed')
        for q in qas.values():
            ids(q['question_segment_ids'], dids, 'question IDs', True)
            ids(q['answer_segment_ids'], dids, 'answer IDs')
            require(not (set(q['question_segment_ids']) & set(q['answer_segment_ids'])), 'question cannot be its own answer')
            for sid in q['question_segment_ids']:
                require(dids[sid]['role'] != 'candidate', 'candidate segment used as examiner question')
            for sid in q['answer_segment_ids']:
                require(dids[sid]['role'] != 'interviewer', 'interviewer segment used as candidate answer')
            enum(q['relevance'], 'direct|partial_core|related_only|off_topic|unjudgeable', 'QA relevance')
            enum(q['assessment'], 'correct|partly_correct|incorrect|off_topic|unjudgeable', 'QA assessment')
            require(bool(q['intent']) and bool(q['required_points']), 'QA intent/core points required')
            ids(q['related_dimensions'], {'C1','C2','C3','I','O'}, 'QA dimensions')
            require(isinstance(q.get('enrichment_points'),list),'enrichment points must be separate')
            ids(q['final_answer_segment_ids'],q['answer_segment_ids'],'final answer IDs',bool(q['answer_segment_ids']))
            enum(q['self_correction'],'none|explicit|implicit','self correction')
            if q['self_correction']!='none': explanation(q,'self_correction_reason')
        claims(value['claims'], dids); queries(value['lookup_queries']); return
    if stage == 'defense_review':
        analysis = stages['defense_analysis']; qa = indexed(analysis['qa'])
        verdicts(value['verdicts'], analysis['claims'], refs, dids)
        updates = indexed(value['issue_updates'], 'claim_id')
        expected = {v['claim_id'] for v in stages['fact_verify']['verdicts'] if v['status'] == 'confirmed_error'}
        require(set(updates) == expected, 'issue_updates must cover all confirmed classroom errors')
        for update in updates.values():
            enum(update['status'], 'resolved|partly_resolved|unresolved|not_asked', 'issue status')
            ids(update['qa_ids'], qa, 'update QA IDs', update['status'] != 'not_asked')
            ids(update['answer_segment_ids'], dids, 'update answer IDs', update['status'] == 'resolved')
            enum(update.get('question_relation'),'direct|same_relation|none','question relation')
            explanation(update,'relation_reason')
            question_ids = {sid for key in update['qa_ids'] for sid in qa[key]['question_segment_ids']}
            answer_ids = {sid for key in update['qa_ids'] for sid in qa[key]['answer_segment_ids']}
            ids(update['question_segment_ids'],question_ids,'linked question IDs',update['status']!='not_asked')
            ids(update['answer_segment_ids'],answer_ids,'linked answer IDs')
            if update['status']=='not_asked':
                require(update['question_relation']=='none' and not update['qa_ids'] and not update['question_segment_ids']
                        and not update['answer_segment_ids'],'not asked cannot be linked to unrelated QA')
            else:
                require(update['question_relation']!='none','unrelated QA cannot imply failed remedy')
            if update['status'] == 'resolved':
                require(any(qa[k]['relevance'] in ('direct','partial_core') for k in update['qa_ids']), 'off-core answer cannot resolve issue')
        grade(value['c3_review'], 'C3', rules, set(tids)|set(dids)|set(refs))
        require(bool(set(value['c3_review']['evidence_ids']) & (set(tids)|set(dids))), 'C3 must cite actual classroom/defense observation in addition to references')
        recovery = value['c2_recovery']
        require(type(recovery['increase']) in (float,int) and 0 <= recovery['increase'] <= 1, 'C2 recovery 0..1')
        require(stages['teaching']['grades']['C2']['score'] + recovery['increase'] <= 6, 'C2 cannot exceed 6')
        ids(recovery['qa_ids'], qa, 'C2 QA IDs', recovery['increase'] > 0)
        ids(recovery['segment_ids'], dids, 'C2 answer IDs', recovery['increase'] > 0)
        if recovery['increase']:
            require(all(qa[k]['relevance'] in ('direct','partial_core') and qa[k]['assessment'] == 'correct' for k in recovery['qa_ids']), 'C2 recovery needs correct direct explanation')
        rechecks = indexed(value['classroom_rechecks'], 'criterion')
        for key, r in rechecks.items():
            require(key in ('I','O'), 'C1 uses independent v3 review; rechecks only I/O')
            ids(r['qa_ids'], qa, 'recheck QA IDs', True)
            ids(r['classroom_segment_ids'], tids, 'recheck classroom IDs', True)
            grade(r['replacement_grade'], key, rules, tids)
            if key == 'C1': coverage(r['revised_task_coverage'], stages['task'], tids)
            if key == 'I': interaction(r['revised_interaction'], tids)
            if key == 'O': organization(r['revised_organization'], tids)
        return
    if stage == 'decision_review':
        validate_decision(value,context,knowledge,stages,rules)
        return
    if stage == 'board':
        observations = indexed(value['observations'])
        iids = {i['id'] for i in images}
        enum(value['content_level'], 'unobservable|generic_titles|discipline_labels|substantive_points|substantive_relations', 'board content')
        grade(value['grade'], 'B', rules, iids|observations.keys(), board=True)
        require((value['content_level'] == 'unobservable') == (value['grade']['score'] is None), 'board observability/score mismatch')
        for row in observations.values():
            ids([row['image_id']], iids, 'board image ID')
            enum(row['correctness'], 'correct|incorrect|ambiguous|unknown', 'board correctness')
            enum(row['scope'], 'core|local', 'board scope')
            # A cautious unclassified relation is semantically valid. Keep the original
            # one-shot multimodal output; do not request a new board score for this label.
            enum(row['relation'], 'none|temporal|causal|inclusion|definition|association|comparison|unknown', 'board relation')
            ids(row['reference_ids'], refs, 'board reference IDs', row['correctness'] == 'incorrect')
            ids(row['correction_image_ids'], iids, 'board correction images')
            require(bool(row['visible_text']), 'board observation must include visible text')
        return
    raise ContractError('unknown stage')
