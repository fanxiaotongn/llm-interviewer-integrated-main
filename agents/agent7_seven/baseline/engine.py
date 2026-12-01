"""Independent v2 staged assessment and published deterministic band boundaries."""
import copy
import json
from .clients import call_model
from .inputs import reference_index
from .prompts import BOARD_RULES, build_prompt, build_merged_prompt, merged_parts
from .validation import ContractError, selected_band, validate, qualified_missing
from .contracts import SCHEMAS

def normalize_contract(stage, value, stages, knowledge, context=None):
    """Non-scoring compatibility fixes. Preserve raw output and list every operation.

    Source-only support is downgraded to uncertainty, never promoted to fact truth.
    Confirmed errors without textbook evidence still fail closed.
    """
    from .verdict_transport import canonicalize
    value = copy.deepcopy(value)
    refs={r['ref_id'] for r in knowledge['references']}|{'QTEXT','QSIDEBAR'}
    notes=[]
    if stage in ('fact_verify','defense_review'):
        for row in value.get('verdicts',[]):
            if row.get('status') in ('supported','confirmed_error') and not row.get('reference_ids'):
                row['status'] = 'uncertain'
                row['evidence_relation'] = 'insufficient'
                row['reason'] += '【来源校验：没有可核验教材来源编号，降为待核实，不作为已证实支持或错误。】'
                notes.append({'type':'unreferenced_fact_verdict_downgraded','claim_id':row.get('claim_id'),
                              'new_status':'uncertain','scores_changed':False})
    result, canonical_notes = canonicalize(stage, value)
    notes.extend(canonical_notes)
    if stage == 'board' and isinstance(result.get('grade'), dict):
        grade = result['grade']
        score = grade.get('score')
        if type(score) in (int, float) and grade.get('band_id') is not None:
            expected_band = selected_band(BOARD_RULES, 'B', score)['id']
            if grade.get('band_id') != expected_band:
                notes.append({'type': 'align_board_band_to_published_score_range',
                              'before': grade.get('band_id'), 'after': expected_band,
                              'score': score, 'scores_changed': False})
                grade['band_id'] = expected_band
    if stage=='task':
        routes={'activity':'O','summary':'O','duration':'O','questions':'I','introduction':'A','board':'B'}
        for row in result.get('performance_requirements',[]):
            destination=routes.get(row.get('kind'))
            if destination and row.get('dimension')!=destination:
                notes.append({'type':'apply_published_requirement_route','requirement_id':row['id'],
                              'before':row.get('dimension'),'after':destination,'scores_changed':False})
                row['dimension']=destination
    if stage == 'teaching':
        tasks = stages['task']['content_tasks']
        known = {task['id'] for task in tasks}
        sidebar = (context or {}).get('question', {}).get('sidebar', {})
        if isinstance(sidebar, dict) and str(sidebar.get('text') or '').strip():
            for example in result.get('transformation', {}).get('examples', []):
                if example.get('material_ref') == 'SIDEBAR':
                    example['material_ref'] = 'QSIDEBAR'
                    notes.append({'type':'canonicalize_sidebar_reference',
                                  'claim_ids':example.get('claim_ids',[]),
                                  'text_or_scores_changed':False})
        for example in result.get('transformation', {}).get('examples', []):
            material_ref = example.get('material_ref')
            if isinstance(material_ref, str) and material_ref not in refs:
                example['material_ref'] = None
                notes.append({'type':'drop_unlisted_material_reference','original_reference':material_ref,
                              'claim_ids':example.get('claim_ids',[]),'scores_changed':False})
        aliases = {}
        for row in result.get('task_coverage', []):
            old = row.get('task_id')
            if old in known:
                continue
            parts = row.get('parts', [])
            actual = [p.get('part_id') for p in parts]
            matches = [task for task in tasks if len(actual) == len(set(actual))
                       and set(actual) == {p['id'] for p in task['essential_parts']}]
            if len(matches) == 1 and old not in aliases:
                row['task_id'] = matches[0]['id']
                aliases[old] = row['task_id']
                notes.append({'type': 'align_task_namespace_by_exact_unique_part_set',
                              'before': old, 'after': row['task_id'], 'scores_changed': False})
        for row in result.get('transformation', {}).get('core_task_analysis', []):
            if row.get('task_id') in aliases:
                row['task_id'] = aliases[row['task_id']]
    if stage in ('fact_verify','defense_review'):
        for row in result.get('verdicts',[]):
            cited=row.get('reference_ids',[])
            transcript=[r for r in cited if isinstance(r,str) and (r.startswith('T') or r.startswith('D'))]
            if row.get('status')=='supported' and transcript and all(r in refs or r in transcript for r in cited):
                row['transcript_support_ids']=transcript
                row['reference_ids']=[r for r in cited if r in refs]
                if not row['reference_ids']:
                    row['status']='uncertain'
                    row['evidence_relation']='insufficient'
                    row['reason'] += '【来源校验：原模型只引用转写自证，未提供独立教材依据；程序降为待核实，不当作史实已核准。】'
                notes.append({'type':'transcript_is_not_textbook_evidence','claim_id':row['claim_id'],'transcript_ids':transcript,'new_status':row['status']})
    if stage=='defense_review':
        expected={v['claim_id'] for v in stages['fact_verify']['verdicts'] if v['status']=='confirmed_error'}
        actual={v['id'] for v in stages['fact_scan']['claims']}
        extras=[u for u in result.get('issue_updates',[]) if u.get('claim_id') not in expected and u.get('claim_id') in actual]
        if extras:
            result['non_error_reaffirmations']=extras
            result['issue_updates']=[u for u in result['issue_updates'] if u not in extras]
            notes.append({'type':'separate_reviews_of_non_confirmed_claims','claim_ids':[u['claim_id'] for u in extras],'scores_changed':False})
        defense_ids={c['id'] for c in stages.get('defense_analysis',{}).get('claims',[])}
        misplaced=[u for u in result.get('issue_updates',[]) if u.get('claim_id') in defense_ids]
        if misplaced:
            result['defense_claim_reaffirmations']=misplaced
            result['issue_updates']=[u for u in result['issue_updates'] if u not in misplaced]
            notes.append({'type':'defense_claims_are_reviewed_in_verdicts_not_classroom_updates',
                          'claim_ids':[u['claim_id'] for u in misplaced],'scores_changed':False})
        for update in result.get('issue_updates',[]):
            if update.get('status')=='unresolved' and update.get('qa_ids')==[]:
                update['status']='not_asked'
                update['question_relation']='none'
                update['question_segment_ids']=[]
                update['answer_segment_ids']=[]
                notes.append({'type':'no_question_source_cannot_claim_failed_defense_remedy','claim_id':update['claim_id'],'new_status':'not_asked'})
        features={'C1':('revised_task_coverage','task_coverage'),'I':('revised_interaction','interaction'),'O':('revised_organization','organization')}
        reaffirmations=[]
        for r in result.get('classroom_rechecks',[]):
            key=r.get('criterion')
            if key not in features: continue
            destination,original=features[key]
            initial=stages['teaching']['grades'][key]
            if key=='C1' and isinstance(r.get(destination),dict):
                r[destination]=[{'task_id':task_id,'parts':parts} for task_id,parts in r[destination].items()]
                notes.append({'type':'task_coverage_map_to_array','scores_changed':False})
            if r.get('qa_ids')==[] and r.get('replacement_grade',{}).get('score')==initial['score']:
                reaffirmations.append(r)
                notes.append({'type':'separate_unchanged_classroom_reaffirmation_without_QA','criterion':key,'scores_changed':False})
                continue
            if r.get(destination) is None and r.get('replacement_grade',{}).get('score')==initial['score']:
                r[destination]=copy.deepcopy(stages['teaching'][original])
                notes.append({'type':'unchanged_grade_retains_original_classroom_features','criterion':key,'scores_changed':False})
        if reaffirmations:
            result['classroom_reaffirmations']=reaffirmations
            result['classroom_rechecks']=[r for r in result['classroom_rechecks'] if r not in reaffirmations]
    if stage=='defense_analysis':
        for row in result.get('qa',[]):
            unscored=[d for d in row.get('related_dimensions',[]) if d in ('A','B')]
            if unscored:
                row['unscored_related_dimensions']=unscored
                row['related_dimensions']=[d for d in row['related_dimensions'] if d not in unscored]
                notes.append({'type':'retain_unscored_QA_dimensions_separately','qa_id':row['id'],'dimensions':unscored,'scores_changed':False})
    if stage=='decision_review':
        expected={v['claim_id'] for name in ('fact_verify','defense_review')
                  for v in stages.get(name,{}).get('verdicts',[]) if v['status']=='confirmed_error'}
        stale_confirmed = [group for group in result.get('issue_groups', [])
                           if group.get('status') == 'confirmed_error'
                           and not (set(group.get('claim_ids', [])) & expected)]
        if stale_confirmed:
            raise ValueError('事实名单中的来源不足问题已降为uncertain；须重新计算相关C3与decision_review，不能保留confirmed_error')
        extras=[g for g in result.get('issue_groups',[]) if not (set(g.get('claim_ids',[]))&expected)
                and g.get('status') in ('resolved','uncertain','not_error')]
        if extras:
            result['non_confirmed_reviews']=extras
            result['issue_groups']=[g for g in result['issue_groups'] if g not in extras]
            extra_ids={g['id'] for g in extras}
            result['non_confirmed_cross_dimension_reviews']=[c for c in result.get('cross_dimension_checks',[]) if c['issue_group_id'] in extra_ids]
            result['cross_dimension_checks']=[c for c in result.get('cross_dimension_checks',[]) if c['issue_group_id'] not in extra_ids]
            notes.append({'type':'retain_non_confirmed_reviews_outside_confirmed_issue_groups','group_ids':sorted(extra_ids),'scores_changed':False})
    return result,notes

def score_values(value, path=()):
    if isinstance(value, dict):
        return {p:v for k,x in value.items() for p,v in
                ([(path+(k,),x)] if k in ('score','increase') else score_values(x,path+(k,)).items())}
    if isinstance(value, list):
        return {p:v for i,x in enumerate(value) for p,v in score_values(x,path+(i,)).items()}
    return {}

def apply_repairs(original, response, stage=None):
    value = copy.deepcopy(original)
    ops = response.get('repairs')
    if not isinstance(ops, list) or not ops:
        raise ContractError('repair must return nonempty repairs list')
    for op in ops:
        path = op['path']
        if not isinstance(path, list) or not path:
            raise ContractError('repair path must be nonempty array')
        node = value
        for key in path[:-1]:
            node = node[key]
        key = path[-1]
        if isinstance(node, list):
            if type(key) is not int or not 0 <= key < len(node):
                raise ContractError('repair cannot add arbitrary array indices')
        elif not isinstance(node, dict):
            raise ContractError('invalid repair destination')
        elif key not in node:
            template=copy.deepcopy(SCHEMAS.get(stage,{}))
            # Nullable schema examples for rechecks mean "not applicable";
            # applicable rechecks use exactly the existing classroom contract.
            if stage=='defense_review':
                template['classroom_rechecks'][0].update(
                    revised_task_coverage=SCHEMAS['teaching']['task_coverage'],
                    revised_interaction=SCHEMAS['teaching']['interaction'],
                    revised_organization=SCHEMAS['teaching']['organization'])
            for part in path:
                if isinstance(template,list) and type(part) is int and template:
                    template=template[0]
                elif isinstance(template,dict) and part in template:
                    template=template[part]
                else:
                    raise ContractError('repair can add only schema-defined missing fields')
        node[key] = op['value']
    previous=score_values(original); after=score_values(value)
    if any(after.get(p)!=v for p,v in previous.items()):
        raise ContractError('format repair cannot change or remove an existing score/increase')
    return value

def calculate(rules, stages):
    teaching = copy.deepcopy(stages['teaching'])
    grades = copy.deepcopy(teaching['grades'])
    initial = copy.deepcopy(grades)
    initial['C1'] = copy.deepcopy(stages['integrated_c1_initial'])
    grades['C1'] = copy.deepcopy(stages['integrated_c1']['grade'])
    changes, applied = [], []
    review = stages.get('defense_review')
    if review:
        for r in review['classroom_rechecks']:
            k = r['criterion']
            changes.append({'criterion': k, 'before': grades[k]['score'], 'after': r['replacement_grade']['score'],
                            'type': 'classroom_recheck', 'reason': r['finding'], 'evidence_ids': r['classroom_segment_ids'], 'qa_ids': r['qa_ids']})
            grades[k] = copy.deepcopy(r['replacement_grade'])
            if k == 'I': teaching['interaction'] = r['revised_interaction']
            if k == 'O': teaching['organization'] = r['revised_organization']
        increase = review['c2_recovery']['increase']
        if increase:
            before = grades['C2']['score']
            grades['C2']['score'] = round(before + increase, 1)
            grades['C2']['band_id'] = selected_band(rules,'C2',grades['C2']['score'])['id']
            changes.append({'criterion':'C2','before':before,'after':grades['C2']['score'],'type':'defense_recovery', **review['c2_recovery']})
        changes.append({'criterion':'C3','before':grades['C3']['score'],'after':review['c3_review']['score'], 'type':'knowledge_review','reason':review['c3_review']['basis']})
        grades['C3'] = copy.deepcopy(review['c3_review'])
    decision=stages['decision_review']
    review_adjustments=[]
    teaching['core_delivery'] = decision['reviewed_core_delivery']
    for revision in decision['final_classroom_revisions']:
        key = revision['criterion']
        before = grades[key]['score']
        grades[key] = copy.deepcopy(revision['replacement_grade'])
        teaching['grades'][key] = copy.deepcopy(revision['replacement_grade'])
        if key == 'C2':
            teaching['transformation'] = copy.deepcopy(revision['revised_transformation'])
            # The revision is a classroom base. Add the single verified defense
            # recovery once; the existing classroom-boundary route still applies.
            increase = review['c2_recovery']['increase'] if review else 0
            grades[key]['score'] = round(grades[key]['score'] + increase, 1)
            grades[key]['band_id'] = selected_band(rules, key, grades[key]['score'])['id']
        elif key == 'I':
            teaching['interaction'] = copy.deepcopy(revision['revised_interaction'])
        else:
            teaching['organization'] = copy.deepcopy(revision['revised_organization'])
        review_adjustments.append({'criterion': key, 'before': before, 'after': grades[key]['score'],
            'type': 'same_call_final_classroom_revision', 'reason': revision['reason'],
            'evidence_ids': revision['classroom_segment_ids']})
    for key,replacement in [('C3',decision['c3_review'])]:
        review_adjustments.append({'criterion':key,'before':grades[key]['score'],'after':replacement['score'],
                                   'type':'final_semantic_review','reason':replacement['basis']})
        grades[key]=copy.deepcopy(replacement)
    grades['B'] = copy.deepcopy(stages['board']['grade'])
    before_boundaries = copy.deepcopy(grades)
    def boundary(k, rule, reason, evidence=None):
        limit = rules['v2_boundaries'][rule]
        prior = grades[k]['score']
        record = {'criterion':k,'rule':rule,'ceiling':limit,'before':prior,'after':min(prior,limit) if prior is not None else None,
                  'reason':reason,'evidence_ids':evidence or [],'changed_score':prior is not None and prior > limit}
        applied.append(record)
        if prior is not None and prior > limit:
            grades[k]['score'] = limit
            grades[k]['band_id'] = selected_band(rules,k,limit)['id']
            grades[k].setdefault('boundary_notes',[]).append(reason)
    # C1 is finalized by the independent v3 component. No legacy C1 point cap.
    transform = teaching['transformation']
    weak_transform = transform['predominant'] == 'reading' or transform['coverage'] in ('none','isolated')
    if weak_transform:
        boundary('C2','C2_isolated_or_reading_dominant','课堂主体复述或有效加工仅零散，答辩不能使课堂加工覆盖变为充分')
        # A genuine correct defense explanation may recover at most one point above the classroom boundary.
        if review and review['c2_recovery']['increase']:
            recovered = round(min(before_boundaries['C2']['score'], grades['C2']['score'] + review['c2_recovery']['increase']),1)
            grades['C2']['score'] = recovered
            grades['C2']['band_id'] = selected_band(rules,'C2',recovered)['id']
            applied[-1]['after'] = recovered
            applied[-1]['defense_recovery_after_classroom_boundary'] = review['c2_recovery']['increase']
    unresolved = [copy.deepcopy(g) for g in decision['issue_groups'] if g['status']=='confirmed_error']
    core = [v for v in unresolved if v['scope'] == 'core']
    local = [v for v in unresolved if v['scope']=='local' and v['severity']!='minor']
    if core: boundary('C3','C3_core_error','最终复核确认未解决核心问题',[v['id'] for v in core])
    if len(local)>=2: boundary('C3','C3_multiple_local','复核确认至少两个独立实质局部问题组',[v['id'] for v in local])
    major = [v for v in core if v['severity'] in ('severe','fundamental') and v['persistence_segment_ids']
             and v['defense_state'] in ('unresolved','partly_resolved','new_error') and v['question_segment_ids']]
    if major: boundary('C3','C3_major_unresolved','有持续误导证据的严重核心问题在实际相关答辩中未解决',[v['id'] for v in major])
    fundamental = [v for v in core if v['severity']=='fundamental']
    if fundamental and decision['content_cap_review']['overall_core_distorted']:
        boundary('C3','C3_fundamental','复核确认主要理解整体失真，具体证据见问题组',[v['id'] for v in fundamental])
    response = teaching['interaction']['response_handling']
    if response in ('none','formulaic'): boundary('I','I_formulaic','无实质承接或仅套语反馈',teaching['interaction']['question_segment_ids'])
    elif response == 'simple': boundary('I','I_simple','只有简单回应，缺乏实质反馈延伸',teaching['interaction']['feedback_segment_ids'])
    org = teaching['organization']
    activity_required = any(p['kind']=='activity' for p in stages['task']['performance_requirements'])
    if activity_required and org['activity_status'] in ('absent','announced','misaligned','not_required'):
        boundary('O','O_required_activity_unimplemented','基本要求指定的活动未完成或偏离主题',org['activity_segment_ids'])
    if org['activity_status'] == 'partial' or org['summary_status'] in ('absent','label_only'):
        boundary('O','O_partial_activity_or_no_summary','活动仅部分完成或缺乏实际归纳小结',org['activity_segment_ids']+org['summary_segment_ids'])
    board = stages['board']
    if board['content_level'] in ('generic_titles','discipline_labels'):
        boundary('B','B_titles_or_labels','可见板书只有标题/标签/孤立提纲，缺乏足够实质内容')
    board_errors = [o for o in board['observations'] if o['correctness']=='incorrect' and o['scope']=='core' and not o['correction_image_ids']]
    if board_errors: boundary('B','B_core_relation_error','可见板书有未纠正的重要知识关系错误',[o['id'] for o in board_errors])
    for adjustment in review_adjustments:
        criterion = adjustment['criterion']
        adjustment['final_after_boundaries'] = grades[criterion]['score']
        adjustment['final_band_after_boundaries'] = grades[criterion]['band_id']
    caps, policy = [], rules['content_caps']
    if policy['enabled']:
        if teaching['core_delivery']=='absent': caps.append({'rule':'off_topic_or_core_not_implemented','max_score':policy['off_topic_or_core_not_implemented']})
        if transform['predominant']=='reading' and transform['coverage'] in ('none','isolated'):
            caps.append({'rule':'reading_dominant_without_transformation','max_score':policy['reading_dominant_without_transformation']})
        # Final aggregation only: no multiple-core-error section cap.
    sections = []
    for s in rules['sections']:
        values = [grades[k]['score'] for k in s['criteria']]
        raw = round(sum(values),1) if all(v is not None for v in values) else None
        final = min([raw]+[c['max_score'] for c in caps]) if s['id']=='content' and raw is not None else raw
        sections.append({**s,'before_section_caps':raw,'score':final})
    total = round(sum(s['score'] for s in sections),1) if all(s['score'] is not None for s in sections) else None
    # The merged audit has already made a terminal decision. Never publish a
    # contradiction just by clearing a review queue.
    if any(c['status'] != 'consistent' for c in decision['consistency_checks']):
        raise ContractError('终审仍存在未决矛盾，未生成有效完整成绩')
    for key,row in grades.items():
        row['model_basis']=row['basis']
        limits=[a for a in applied if a['criterion']==key]
        row['final_basis']=row['basis']+'；最终得分'+str(row['score'])+'。'+''.join(
            a['reason']+'，上限'+str(a['ceiling'])+'，执行后'+str(a['after'])+'。' for a in limits)
    return {'status':'scored' if total is not None else 'incomplete',
            'score':{'value':total,'max':35},'provisional_score':None,'pending_reviews':[],'sections':sections,
            'criteria':[{'id':k,**grades[k]} for k in ('A','C1','C2','C3','I','B','O')], 'classroom_initial':initial,
            'before_boundaries':before_boundaries,'defense_adjustments':changes,'review_adjustments':review_adjustments,'boundaries':applied,'content_caps':caps,
            'unresolved_errors':unresolved,'reviewed_classroom_features':teaching}

def attach_sources(result, context, knowledge, images):
    sources = {r['id']:{'kind':'classroom' if r['id'].startswith('T') else 'defense',**r} for r in context['teaching']+context['defense']}
    for key,text in reference_index(context,knowledge).items():
        sources[key] = {'kind':'reference','text':text}
    for r in images: sources[r['id']] = {'kind':'image',**r}
    result['source_index'] = sources
    result['citation_policy'] = '片段/教材引用由程序按ID附加未经清理的原文；proposition与reason是模型解释，非原话；来源存在不证明解释正确。'

def single_execute(stage, rules, context, knowledge, images, stages, model_call, persist, calls):
    """Run a standalone stage with one targeted retry after contract failure."""
    history = calls.setdefault(stage, [])
    validation_error = None
    for attempt in range(1, 3):
        system, user = build_prompt(stage, rules, context, knowledge, images, stages)
        if validation_error:
            payload = json.loads(user)
            payload['repair_errors'] = {stage: validation_error}
            payload['repair_scope'] = ('Correct only the failed stage contract. Re-check every score/band pair '
                                       'against the rubric and use only listed source IDs. Re-evaluate the image '
                                       'if the previous score or citation was invalid.')
            user = json.dumps(payload, ensure_ascii=False)
        if persist: persist('prompts', f'{stage}_{attempt+1}', {'system': system, 'user': user})
        response, usage = model_call(stage, system, user, images if stage == 'board' else None)
        entry = {'response': response, 'usage': usage, 'attempt': attempt+1}
        history.append(entry)
        try:
            result, normalizations = normalize_contract(stage, response, stages, knowledge, context)
            if normalizations: entry['contract_normalizations'] = normalizations
            validate(stage, result, context, knowledge, images, stages, rules)
            entry['validation'] = 'passed'
            if persist: persist('model_responses', f'{stage}_{attempt+1}', entry)
            return result
        except (ContractError, KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            entry.update(validation='failed', validation_error=str(error))
            if persist: persist('model_responses', f'{stage}_{attempt+1}', entry)
            validation_error = str(error)
            if attempt == 2:
                raise ContractError(f'{stage}: {error}') from error
    raise AssertionError('unreachable')

def execute_merged(transport, rules, context, knowledge, images, stages, model_call, persist, c1, calls):
    """One normal call; one exceptional repair retains already-validated parts."""
    from .merged_transport import execute
    return execute(transport, rules, context, knowledge, images, stages, model_call, persist, c1, calls)

def evaluate(context, rules, images, knowledge, *, model_call=None, retrieve=None, persist=None, c1=None):
    """Four calls per lesson: c1_task -> assess(text) -> board(visual) -> audit(text)."""
    model_call = model_call or call_model
    stages, calls = {'c1_task': copy.deepcopy(c1['task']), 'task': copy.deepcopy(c1['fixed_task'])}, {}
    current = 'assess'
    try:
        assessed = execute_merged('assess', rules, context, knowledge, images, stages,
                                  model_call, persist, c1, calls)
        stages.update(assessed)
        if persist:
            for name, value in assessed.items(): persist('stages', name, value)
        if retrieve:
            retrieve('fact_scan', stages['fact_scan']['lookup_queries'], knowledge)
            if 'defense_analysis' in stages:
                retrieve('defense_analysis', stages['defense_analysis']['lookup_queries'], knowledge)
            if persist: persist('', 'knowledge', knowledge)
        current = 'board'
        if images:
            stages['board'] = single_execute('board', rules, context, knowledge, images,
                                             stages, model_call, persist, calls)
        else:
            stages['board'] = {'grade': {'score': None, 'band_id': None, 'evidence_ids': [],
                                         'basis': '缺少可观察板书帧', 'limitation': '', 'why_not_lower': '', 'why_not_higher': ''},
                               'content_level': 'unobservable', 'observations': [], 'limitations': []}
        if persist: persist('stages', 'board', stages['board'])
        current = 'audit'
        audited = execute_merged('audit', rules, context, knowledge, images, stages,
                                 model_call, persist, c1, calls)
        stages.update(audited)
        if persist:
            for name, value in audited.items(): persist('stages', name, value)
        stages['integrated_c1'] = copy.deepcopy(stages['c1_review'])
        stages['integrated_c1_initial'] = copy.deepcopy(stages['c1_assess']['grade'])
        result = calculate(rules, stages)
    except Exception as error:
        if hasattr(error, 'partial_response') and persist: persist('model_responses', current+'_partial', error.partial_response)
        result = {'status':'failed','score':{'value':None,'max':35},'errors':[{'stage':current,'type':type(error).__name__,'message':str(error) if isinstance(error,(ContractError,RuntimeError,ValueError)) else '输入/返回结构异常'}]}
    result.update(stages=stages, calls=calls)
    attach_sources(result,context,knowledge,images)
    return result
