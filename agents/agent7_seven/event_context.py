"""Read-only event/source alignment, separate from verified identity hashes."""
import copy
from .shared_input import object_hash

VERSION = 'agent7_event_evidence_v1_20261207'


def build_event_context(facts, context):
    rows = facts.get('events', {}).get('items', [])
    if not rows:
        return None
    sources = {r['index']: r for r in facts.get('transcript', {}).get('items', [])}
    teaching = {r['source_index']: r for r in context['teaching']}
    units = copy.deepcopy(facts.get('teaching_units', {}).get('items', []))
    unit_ids = {u['unit_id'] for u in units}
    events, seen, warnings = [], set(), []
    for row in rows:
        eid = row['event_id']
        if eid in seen or row['unit_id'] not in unit_ids:
            raise ValueError('事件重复或没有对应教学单元：' + eid)
        seen.add(eid)
        indices = row.get('transcript_item_indices', [])
        if any(i not in sources for i in indices):
            raise ValueError('事件引用了当前facts中不存在的原文索引：' + eid)
        mapped, outside = [], []
        for index in indices:
            if index not in teaching:
                outside.append(index)
                continue
            original, current = sources[index], teaching[index]
            if original['text'] != current['text']:
                raise ValueError('事件与已确认身份的原话不一致：' + eid)
            if current['start'] < row['start'] - 0.2 or current['end'] > row['end'] + 0.2:
                raise ValueError('事件范围不包含其引用的课堂来源：' + eid)
            mapped.append(current)
        event = {k: copy.deepcopy(row.get(k)) for k in
                 ('event_id', 'unit_id', 'type', 'title', 'start', 'end', 'duration', 'scope', 'notes')}
        event.update(source_indices=list(indices), segment_ids=[r['id'] for r in mapped],
            candidate_segment_ids=[r['id'] for r in mapped if r['role'] == 'candidate'],
            interviewer_segment_ids=[r['id'] for r in mapped if r['role'] == 'interviewer'],
            outside_teaching_source_indices=outside, phases=[])
        for phase in row.get('phases', []):
            p = copy.deepcopy(phase)
            selected = p.get('item_indices', [])
            if any(i not in indices for i in selected):
                raise ValueError('阶段来源不属于当前事件：' + eid)
            p['segment_ids'] = [teaching[i]['id'] for i in selected if i in teaching]
            event['phases'].append(p)
        if outside:
            warnings.append({'event_id': eid, 'source_indices': outside,
                             'reason': '该原文片段在三阶段转写中不归试讲或已排除；不冒充考生课堂证据。'})
        if event['interviewer_segment_ids']:
            warnings.append({'event_id': eid, 'segment_ids': event['interviewer_segment_ids'],
                             'reason': '事件含已确认考官话语；scope不能覆盖角色，不计为考生表现。'})
        events.append(event)
    payload = {'version': VERSION, 'candidate_id': context['candidate_id'],
        'segmentation': copy.deepcopy(facts.get('events', {}).get('metadata', {}).get('prompt', {})),
        'units': [{k: copy.deepcopy(u.get(k)) for k in
                   ('unit_id', 'title', 'unit_type', 'start', 'end', 'duration', 'event_ids')} for u in units],
        'events': events, 'warnings': warnings,
        'policy': '事件和阶段为过程定位，不证明质量；全部判断回到candidate原话；阶段范围不是精确行为时长。'}
    payload['sha256'] = object_hash(payload)
    return payload


def source_events(event_context):
    mapping = {}
    for event in (event_context or {}).get('events', []):
        for sid in event['segment_ids']:
            mapping.setdefault(sid, []).append(event['event_id'])
    return mapping
