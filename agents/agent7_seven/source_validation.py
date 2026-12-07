"""Role checks run inside the bounded sub-contract validator, not in transport."""


def validate_role_sources(stage, value, context):
    by_id = {r['id']: r for r in context['teaching'] + context['defense']}
    notes = []
    for claim in value.get('claims', []):
        for sid in claim.get('segment_ids', []):
            if sid not in by_id or by_id[sid]['role'] != 'candidate':
                raise ValueError('历史命题引用了非考生原话：' + str(sid))

    def walk(node):
        if isinstance(node, dict):
            for key, child in node.items():
                if key in ('question_segment_ids', 'answer_segment_ids', 'final_answer_segment_ids', 'correction_segment_ids',
                           'task_segment_ids', 'process_segment_ids', 'output_segment_ids',
                           'feedback_segment_ids', 'closure_segment_ids') and isinstance(child, list):
                    invalid = []
                    valid_questions = []
                    for sid in child:
                        if sid not in by_id:
                            continue
                        expected = 'interviewer' if key == 'question_segment_ids' and sid.startswith('D') else 'candidate'
                        if by_id[sid]['role'] != expected:
                            if key == 'question_segment_ids':
                                invalid.append(sid)
                            else:
                                raise ValueError(f'{stage}.{key}身份不符：{sid}')
                        elif key == 'question_segment_ids':
                            valid_questions.append(sid)
                    if invalid:
                        if not valid_questions:
                            raise ValueError(f'{stage}.{key}没有可用的{("考官" if child and child[0].startswith("D") else "考生")}提问来源；错误角色编号：{invalid}')
                        node[key] = [sid for sid in child if sid not in invalid]
                        notes.append({'type': 'remove_wrong_role_question_citations', 'stage': stage,
                                      'field': key, 'removed_ids': invalid,
                                      'retained_ids': [sid for sid in child if sid not in invalid],
                                      'score_changed': False})
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)
    walk(value)
    return notes
