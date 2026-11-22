"""Attach original T text to model-selected IDs without inferring meanings."""
import copy


def evidence_transport(value):
    """The model selects source IDs; quotations are program-derived fields."""
    result = copy.deepcopy(value)
    def walk(node):
        if isinstance(node, dict):
            scope = node.get('meaning_scope')
            if isinstance(scope, dict):
                for meaning in scope.get('covered_meanings', []):
                    meaning.pop('quotes', None)
                    if 'segment_ids' in meaning:
                        original = dict(meaning)
                        meaning.clear()
                        meaning['segment_ids'] = original.pop('segment_ids')
                        meaning.update(original)
            for child in node.values(): walk(child)
        elif isinstance(node, list):
            for child in node: walk(child)
    walk(result)
    return result


def attach_source_quotes(value, context):
    result = copy.deepcopy(value)
    text = {r['id']: r['text'] for r in context['teaching'] if r.get('role') == 'candidate'}
    notes = []
    for goal in result.get('goals', []):
        for part in goal.get('parts', []):
            for index, meaning in enumerate(part.get('meaning_scope', {}).get('covered_meanings', [])):
                target = f"{goal.get('goal_id')}/{part.get('part_id')}/covered_meanings[{index}]"
                ids = meaning.get('segment_ids')
                if (not isinstance(ids, list) or not ids or any(not isinstance(sid, str) for sid in ids)
                        or len(ids) != len(set(ids)) or any(sid not in text for sid in ids)):
                    raise ValueError(target + ': 只允许非空、唯一、真实的考生课堂T编号，不可用D或未知编号')
                # A model-supplied quote is not evidence in this transport. Keep
                # its raw response on disk but never use it to support a claim.
                # The only scored quote is derived from the original input.
                if 'quotes' in meaning:
                    notes.append({'type': 'model_quote_field_not_used_as_evidence', 'target': target,
                                  'original_model_quotes': copy.deepcopy(meaning['quotes']),
                                  'reason': 'quotes为派生字段，评分证据只取当前原始输入，原模型字段不作为依据'})
                meaning['quotes'] = [{'segment_id': sid, 'quote': text[sid]} for sid in ids]
                notes.append({'type': 'attach_original_text_for_selected_T_ids', 'target': target,
                              'segment_ids': list(ids), 'text_source': 'current_identity_verified_input',
                              'meaning_or_grade_changed': False, 'source_ids_changed': False})
    return result, notes
