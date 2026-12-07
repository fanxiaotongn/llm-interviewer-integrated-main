"""Present existing analytical findings with deterministic event/source links."""
from .event_context import source_events


def collect_findings(result, event_context):
    stages = result.get('stages', {})
    mapping = source_events(event_context)
    findings = []

    def add(criterion, kind, title, analysis, ids, **details):
        ids = list(dict.fromkeys(s for s in ids if isinstance(s, str)))
        findings.append({'id': f'FND{len(findings)+1:03d}', 'criterion_id': criterion,
            'kind': kind, 'title': title, 'analysis': analysis,
            'source_ids': ids, 'event_ids': list(dict.fromkeys(e for s in ids for e in mapping.get(s, []))),
            **details})

    c1 = result.get('reviewed_c1_goals', {})
    blueprint = stages.get('c1_task', {})
    goals = {g['id']: g for g in blueprint.get('goals', [])}
    for goal_index, goal in enumerate(c1.get('goals', [])):
        task = goals.get(goal['goal_id'], {})
        parts = {p['id']: p for p in task.get('parts', [])}
        for part_index, part in enumerate(goal.get('parts', [])):
            scope = part.get('meaning_scope', {})
            add('C1', 'content_goal', parts.get(part['part_id'], {}).get('description', part['part_id']),
                part.get('reason', ''), part.get('segment_ids', []), goal_id=goal['goal_id'],
                part_id=part['part_id'], status=part.get('status'),
                covered_meanings=[m.get('meaning', '') for m in scope.get('covered_meanings', [])],
                missing_required_meanings=scope.get('missing_required_meanings', []),
                whole_transcript_checked=c1.get('whole_transcript_checked'),
                analysis_paths=[f'reviewed_c1_goals.goals[{goal_index}].parts[{part_index}]'])
    classroom = result.get('reviewed_classroom_features', {})
    for index, row in enumerate(classroom.get('transformation', {}).get('examples', [])):
        add('C2', 'transformation', row.get('kind', '教材转化'), row.get('reason', ''),
            row.get('segment_ids', []), material_ref=row.get('material_ref'), claim_ids=row.get('claim_ids', []),
            analysis_paths=[f'reviewed_classroom_features.transformation.examples[{index}]'])
    for index, row in enumerate(stages.get('decision_review', {}).get('issue_groups', [])):
        add('C3', 'knowledge_review', '知识问题组 ' + row.get('id', ''),
            row.get('conflict') or row.get('severity_reason', ''),
            row.get('evidence_segment_ids', []) + row.get('question_segment_ids', []) + row.get('answer_segment_ids', []),
            issue_group_id=row.get('id'), status=row.get('status'), severity=row.get('severity'),
            reference_ids=row.get('reference_ids', []), defense_state=row.get('defense_state'),
            core_impact=row.get('core_impact'), severity_reason=row.get('severity_reason'),
            analysis_paths=[f'stages.decision_review.issue_groups[{index}]'])
    defense = stages.get('defense_analysis', {})
    claims = {r['id']: r for r in defense.get('claims', [])}
    final_verdicts = stages.get('defense_review', {}).get('verdicts', [])
    final_groups = stages.get('decision_review', {}).get('issue_groups', [])
    for index, row in enumerate(defense.get('qa', [])):
        answer_ids = set(row.get('answer_segment_ids', []))
        verdicts = [(i, v) for i, v in enumerate(final_verdicts)
                    if answer_ids.intersection(claims.get(v['claim_id'], {}).get('segment_ids', []))]
        conclusions, statuses, group_paths = [], [], []
        for _, verdict in verdicts:
            latest = [(i, g) for i, g in enumerate(final_groups) if verdict['claim_id'] in g.get('claim_ids', [])]
            if latest:
                for i, group in latest:
                    conclusions.append(f"该命题最终结论见知识问题组{group['id']}，状态为{group['status']}")
                    statuses.append(group['status'])
                    group_paths.append(f'stages.decision_review.issue_groups[{i}]')
            else:
                conclusions.append(verdict['reason'])
                statuses.append(verdict['status'])
        add('C3', 'defense_review', row.get('intent', '答辩问题意图'),
            _sentences(conclusions) or '现有最终记录未提供该题的独立核查结论。',
            row.get('question_segment_ids', []) + row.get('answer_segment_ids', []),
            qa_id=row.get('id'), required_points=row.get('required_points', []),
            reviewed_meanings=[v.get('candidate_meaning', '') for _, v in verdicts],
            final_verdict_statuses=statuses,
            reference_ids=list(dict.fromkeys(r for _, v in verdicts for r in v.get('reference_ids', []))),
            analysis_paths=[f'stages.defense_analysis.qa[{index}].intent'] +
                           [f'stages.defense_review.verdicts[{i}]' for i, _ in verdicts] + group_paths)
    for index, row in enumerate(classroom.get('interaction', {}).get('chains', [])):
        add('I', 'interaction_chain', '提问—回应—反馈', row.get('reason', ''),
            row.get('question_segment_ids', []) + row.get('answer_segment_ids', []) + row.get('feedback_segment_ids', []),
            function=row.get('function'), chain_sources={k: row.get(k, []) for k in
                ('question_segment_ids', 'answer_segment_ids', 'feedback_segment_ids')},
            analysis_paths=[f'reviewed_classroom_features.interaction.chains[{index}]'])
    organization = classroom.get('organization', {})
    for index, row in enumerate(organization.get('activity_chains', [])):
        fields = ('task_segment_ids', 'process_segment_ids', 'output_segment_ids', 'feedback_segment_ids', 'closure_segment_ids')
        activity_sources = {s for key in fields for s in row.get(key, [])}
        related = [(i, chain) for i, chain in enumerate(classroom.get('interaction', {}).get('chains', []))
                   if set(chain.get('question_segment_ids', [])).intersection(row.get('task_segment_ids', []) + row.get('process_segment_ids', []))
                   and set(chain.get('feedback_segment_ids', [])).intersection(activity_sources)]
        add('O', 'activity_chain', row.get('task', '课堂任务'), row.get('reason', ''),
            [s for key in fields for s in row.get(key, [])] +
            [s for _, chain in related for key in ('question_segment_ids', 'answer_segment_ids', 'feedback_segment_ids') for s in chain.get(key, [])],
            activity_id=row.get('id'), process_observations=[chain.get('reason', '') for _, chain in related],
            theme_link_reason=row.get('theme_link_reason'), chain_sources={key: row.get(key, []) for key in fields},
            analysis_paths=[f'reviewed_classroom_features.organization.activity_chains[{index}]'] +
                           [f'reviewed_classroom_features.interaction.chains[{i}]' for i, _ in related])
    if organization:
        add('O', 'summary', '课堂小结', organization.get('summary_reason', ''),
            organization.get('summary_segment_ids', []), status=organization.get('summary_status'),
            analysis_paths=['reviewed_classroom_features.organization.summary_reason'])
        add('O', 'organization', '活动组织与时间安排', organization.get('reason', ''),
            organization.get('activity_segment_ids', []), activity_status=organization.get('activity_status'),
            time_impact=organization.get('time_impact'),
            analysis_paths=['reviewed_classroom_features.organization.reason'])
    for index, row in enumerate(stages.get('board', {}).get('observations', [])):
        add('B', 'board_observation', row.get('visible_text', '板书观察'), row.get('reason', ''),
            [row['image_id']] if row.get('image_id') else [], correctness=row.get('correctness'),
            observed_description=row.get('description', ''),
            analysis_paths=[f'stages.board.observations[{index}]'])
    for index, row in enumerate(result.get('criteria', [])):
        if row['id'] == 'A':
            add('A', 'introduction', '导入及后续任务承接', row.get('basis', ''), row.get('evidence_ids', []),
                limitation=row.get('limitation', ''), analysis_paths=[f'criteria[{index}].basis'])
    return findings


def _sentences(values):
    """Join existing statements; no rewriting, inference or length truncation."""
    parts = []
    for value in values:
        if isinstance(value, str) and value.strip():
            text = value.strip().rstrip('。；;')
            if text and text not in parts:
                parts.append(text)
    return '；'.join(parts) + ('。' if parts else '')


def summarize_findings(findings, event_context, context, images):
    """Make unit-based evidence. T/D/IMG IDs remain trace links, never E IDs."""
    events = {e['event_id']: e for e in event_context.get('events', [])}
    units = {u['unit_id']: u for u in event_context.get('units', [])}
    image_map = {r['id']: r for r in images}
    available_sources = {r['id'] for stage in ('teaching', 'defense') for r in context.get(stage, [])} | set(image_map)
    summaries = []
    for finding in findings:
        if any(s not in available_sources for s in finding['source_ids']):
            raise ValueError('摘要引用了当前输入中不存在的来源：' + finding['id'])
        kind = finding['kind']
        unit_ids = list(dict.fromkeys(events[e]['unit_id'] for e in finding['event_ids'] if e in events))
        located_units = [{'id': uid, 'title': units.get(uid, {}).get('title', uid)} for uid in unit_ids]
        image_ids = [s for s in finding['source_ids'] if s in image_map]
        observation, interpretation = finding['analysis'], ''
        if kind == 'content_goal':
            observation = _sentences(finding.get('covered_meanings', []))
            interpretation = _sentences([finding['analysis']] + finding.get('missing_required_meanings', []))
        elif kind == 'activity_chain':
            observation = _sentences(['教学任务：' + finding['title'], finding.get('theme_link_reason', '')] +
                                     ['相关互动记录：' + s for s in finding.get('process_observations', []) if s])
            interpretation = finding['analysis']
        elif kind == 'knowledge_review':
            interpretation = _sentences([finding.get('severity_reason', '')])
        elif kind == 'defense_review':
            observation = _sentences(finding.get('reviewed_meanings', []))
            interpretation = finding['analysis']
        elif kind == 'board_observation':
            observation = _sentences([finding['title'], finding.get('observed_description', '')])
            interpretation = finding['analysis']
        elif kind == 'introduction':
            interpretation = finding.get('limitation', '')
        # Only exact duplicate findings, or observations of the same board image,
        # are combined. Sharing a unit alone never proves two findings identical.
        merge_key = (finding['criterion_id'], kind, tuple(unit_ids),
                     tuple(image_ids) if kind == 'board_observation' else
                     (finding['title'], observation, interpretation, tuple(finding['source_ids'])))
        existing = next((r for key, r in summaries if key == merge_key), None)
        if existing:
            existing['observation'] = _sentences([existing['observation'], observation])
            existing['interpretation'] = _sentences([existing['interpretation'], interpretation])
            for field, values in (('source_ids', finding['source_ids']),
                                  ('event_ids', finding['event_ids']), ('reference_ids', finding.get('reference_ids', [])),
                                  ('analysis_paths', finding.get('analysis_paths', []))):
                existing['trace'][field] = list(dict.fromkeys(existing['trace'][field] + values))
            continue
        record = {'id': f'E{len(summaries)+1:03d}', 'criterion_id': finding['criterion_id'],
            'kind': kind, 'title': '板书内容与关系观察' if kind == 'board_observation' else finding['title'],
            'units': located_units, 'observation': observation, 'interpretation': interpretation,
            'trace': {'source_ids': list(finding['source_ids']),
                'event_ids': list(finding['event_ids']), 'reference_ids': list(finding.get('reference_ids', [])),
                'analysis_paths': list(finding.get('analysis_paths', [])),
                'analysis_catalog': 'agent7_seven/evaluation.json',
                'source_catalog': 'agent7_seven/evaluation.json#/source_index'}}
        if kind == 'defense_review':
            record['location'] = {'stage': 'defense', 'question_id': finding.get('qa_id')}
            record['review_statuses'] = list(finding.get('final_verdict_statuses', []))
        elif image_ids:
            record['location'] = {'stage': 'teaching', 'modality': 'image', 'images': [
                {'id': i, 'timestamp': image_map[i].get('timestamp')} for i in image_ids]}
        elif not unit_ids:
            record['location'] = {'scope': 'whole_lesson', 'label': '全课范围，未指定局部unit定位'}
        if finding.get('whole_transcript_checked') is not None:
            record['trace']['whole_transcript_checked'] = finding['whole_transcript_checked']
        if finding.get('status') is not None:
            record['status'] = finding['status']
        summaries.append((merge_key, record))
    order = {key: i for i, key in enumerate(('A', 'C1', 'C2', 'C3', 'I', 'B', 'O'))}
    ordered = sorted((record for _, record in summaries), key=lambda row: order.get(row['criterion_id'], 99))
    for index, record in enumerate(ordered, 1):
        record['id'] = f'E{index:03d}'
    return ordered
