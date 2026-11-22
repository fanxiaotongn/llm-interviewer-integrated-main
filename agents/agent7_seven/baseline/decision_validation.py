"""Semantic review contracts: proofs are inspectable, never assumed correct by field count."""
from .inputs import reference_index


def validate_decision(value,context,knowledge,stages,rules):
    from .validation import require,ids,indexed,enum,explanation,grade,qualified_missing
    tids={r['id'] for r in context['teaching']}; dids={r['id'] for r in context['defense']}
    refs=reference_index(context,knowledge); sources=tids|dids
    expected={v['claim_id'] for name in ('fact_verify','defense_review')
              for v in stages.get(name,{}).get('verdicts',[]) if v['status']=='confirmed_error'}
    groups=indexed(value['issue_groups']); claimed=[]
    qa=indexed(stages.get('defense_analysis',{}).get('qa',[]))
    for group in groups.values():
        ids(group['claim_ids'],expected,'group claims',True); claimed+=group['claim_ids']
        enum(group['status'],'confirmed_error|resolved|uncertain|not_error','group status')
        enum(group['scope'],'core|local','group scope')
        enum(group['severity'],'minor|material|severe|fundamental','severity')
        enum(group['defense_state'],'not_asked|resolved|partly_resolved|unresolved|new_error','defense state')
        ids(group['reference_ids'],refs,'group references',group['status']=='confirmed_error')
        ids(group['evidence_segment_ids'],sources,'group evidence',True)
        explanation(group,'independence_reason'); explanation(group,'severity_reason'); explanation(group,'relation_reason')
        if group['status']=='confirmed_error':
            require(group['defense_state']!='resolved','resolved issue cannot remain confirmed unresolved error')
            explanation(group,'conflict')
            if group['scope']=='core': explanation(group,'core_impact')
        ids(group['persistence_segment_ids'],sources,'persistence evidence',group['status']=='confirmed_error' and group['severity'] in ('severe','fundamental'))
        ids(group['qa_ids'],qa,'group QA')
        qids={sid for key in group['qa_ids'] for sid in qa[key]['question_segment_ids']}
        aids={sid for key in group['qa_ids'] for sid in qa[key]['answer_segment_ids']}
        ids(group['question_segment_ids'],qids,'group question source')
        ids(group['answer_segment_ids'],aids,'group answer source')
        if group['defense_state']=='not_asked':
            require(not group['qa_ids'] and not group['question_segment_ids'] and not group['answer_segment_ids'],
                    'not asked cannot imply remedy failed')
        if group['defense_state'] in ('unresolved','partly_resolved','new_error'):
            require(bool(group['qa_ids']) and bool(group['question_segment_ids']), 'failed/new remedy requires actual question')
        if group['defense_state']=='new_error':
            require(any(c.startswith('DF') for c in group['claim_ids']) and bool(group['answer_segment_ids']),
                    'new error must be an actual defense claim')
        if group['status']=='resolved':
            classroom_correction=any(v.get('correction_segment_ids') for v in stages['fact_verify']['verdicts'] if v['claim_id'] in group['claim_ids'])
            require(classroom_correction or bool(group['answer_segment_ids']),'resolved group requires actual correction')
    require(set(claimed)==expected and len(claimed)==len(expected),'every confirmed claim must occur in exactly one issue group')
    grade(value['c3_review'],'C3',rules,sources|set(refs))
    require(bool(set(value['c3_review']['evidence_ids'])&sources),'C3 review needs actual observation')
    cap=value['content_cap_review']; enum(cap['status'],'confirmed|not_applicable|needs_review','cap review')
    require(type(cap['overall_core_distorted']) is bool,'overall core impact must be boolean')
    ids(cap['issue_group_ids'],groups,'cap groups'); explanation(cap,'reason')
    if cap['status']=='confirmed':
        require(len(cap['issue_group_ids'])>=2 and cap['overall_core_distorted'],'cap requires independent overall core damage')
        for key in cap['issue_group_ids']:
            g=groups[key]
            require(g['status']=='confirmed_error' and g['scope']=='core' and g['severity']!='minor',
                    'cap cannot use unconfirmed/resolved/local/minor errors')
    checks=indexed(value['cross_dimension_checks'],'issue_group_id')
    require(set(checks)==set(groups),'cross dimension review must cover every issue group')
    for row in checks.values():
        ids(row['affected_criteria'],{'C1','C2','C3','I','O'},'affected criteria')
        effects=indexed(row['independent_effects'],'criterion')
        require(set(effects)==set(row['affected_criteria']),'each affected criterion needs its own effect')
        for effect in effects.values():
            explanation(effect,'reason'); ids(effect['segment_ids'],sources,'independent effect source',True)
    consistency=indexed(value['consistency_checks'],'criterion')
    require(set(consistency)=={'C2','C3','I','O'},'consistency review must cover the four non-C1 criteria')
    for row in consistency.values():
        enum(row['status'],'consistent|needs_review','consistency status'); explanation(row,'reason')
        require(row['status'] == 'consistent',
                '终审必须同次修正观察与分数后裁决；不能将普通档内犹豫转交人工')
    require(cap['status'] != 'needs_review', '整体失真须依据已核准问题当场裁决，不恢复已取消封顶')
    enum(value.get('reviewed_core_delivery'), 'absent|fragmentary|mainline|complete', 'final core delivery')
    c1 = stages['c1_review']
    if c1['overall_impact'] == 'core_absent':
        require(value['reviewed_core_delivery'] == 'absent', '终审主体实施状态与C1核心未实施矛盾')
    elif c1['overall_impact'] in ('none', 'local_gaps'):
        require(value['reviewed_core_delivery'] in ('mainline', 'complete'), '终审主体实施状态与C1主线建立矛盾')
    else:
        require(value['reviewed_core_delivery'] != 'complete', '主要目标未完成不能声称全部实施')
    revisions = indexed(value.get('final_classroom_revisions'), 'criterion')
    from .validation import validate
    import copy
    for key, revision in revisions.items():
        require(key in ('C2', 'I', 'O'), '终审课堂修正仅允许C2/I/O；C1/C3专用复核，A/B不改')
        explanation(revision, 'reason')
        ids(revision['classroom_segment_ids'], tids, 'final classroom recheck', True)
        grade(revision['replacement_grade'], key, rules, tids)
        fields = {'C2': ('revised_transformation', 'transformation'),
                  'I': ('revised_interaction', 'interaction'), 'O': ('revised_organization', 'organization')}
        field, target = fields[key]
        require(isinstance(revision.get(field), dict), '修正分数必须同时给出对应完整课堂观察')
        for other, _ in fields.values():
            if other != field:
                require(revision.get(other) is None, '无关修正字段必须为null')
        updated = copy.deepcopy(stages['teaching'])
        updated['grades'][key] = revision['replacement_grade']
        updated[target] = revision[field]
        validate('teaching', updated, context, knowledge, [], stages, rules)
        if key == 'C2':
            recovery = stages.get('defense_review', {}).get('c2_recovery', {}).get('increase', 0)
            require(revision['replacement_grade']['score'] + recovery <= 6, '修正课堂C2加答辩恢复不能超过6')
