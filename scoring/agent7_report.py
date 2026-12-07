"""Seven-part report adapter. The engine owns capped /35 totals."""
import copy
from agents.agent7_seven.engine import RULES
from agents.agent7_seven.evidence_findings import collect_findings, summarize_findings


def _reason(row):
    """Consolidate existing explanations without generating new judgments."""
    basis = next((row.get(key) for key in ('final_basis', 'basis', 'model_basis')
                  if isinstance(row.get(key), str) and row[key].strip()), '')
    parts = []
    for label, value in (
        ('', basis),
        ('区间依据：', row.get('why_not_lower')),
        ('未进入更高区间：', row.get('why_not_higher')),
        ('评价局限：', row.get('limitation')),
    ):
        if not isinstance(value, str) or not value.strip():
            continue
        text = value.strip()
        if any(text in part for part in parts):
            continue
        parts.append(label + text)
    return '；'.join(part.rstrip('。；;') for part in parts) + ('。' if parts else '')


def _legacy_sources(source, context):
    """Preserve the older report contract when there is no event context."""
    evidence, source_map = [], {}
    for stage in ('teaching', 'defense'):
        for row in context.get(stage, []):
            eid = f'E{len(evidence)+1:03d}'; source_map[row['id']] = eid
            evidence.append({'id': eid, 'source_id': row['id'], 'criterion_id': None,
                'criterion_name': None, 'direction': None, 'status': 'observed',
                'source': {'stage': stage, 'modality': 'transcript', 'start': row['start'], 'end': row['end'],
                           'asset': None, 'assets': [], 'ranges': []}, 'quote': row['text'], 'observation': None,
                'interpretation': None, 'notes': [f"role={row.get('role')}"], 'confidence': None})
    for row in source.get('board_images', []):
        eid = f'E{len(evidence)+1:03d}'; source_map[row['id']] = eid
        evidence.append({'id': eid, 'source_id': row['id'], 'criterion_id': 'B', 'criterion_name': '板书',
            'direction': None, 'status': 'observed', 'source': {'stage': 'teaching', 'modality': 'image',
                'start': row['timestamp'], 'end': None, 'asset': row['path'], 'assets': [row['path']], 'ranges': []},
            'quote': None, 'observation': None, 'interpretation': None, 'notes': [], 'confidence': None})
    return evidence, source_map


def populate(target, raw):
    details = raw.get('score_details') or {}
    source = raw.get('evidence') or {}
    context = source.get('context') or {}
    result = source.get('engine_result') or details
    status = raw.get('status', 'incomplete')
    event_context = source.get('teaching_process') or result.get('teaching_process')
    findings = collect_findings(result, event_context) if event_context else []
    specs = {r['id']: r for r in RULES['criteria']}
    source_map = {}
    if event_context:
        evidence = summarize_findings(findings, event_context, context, source.get('board_images', []))
        for entry in evidence:
            entry['criterion_name'] = specs[entry['criterion_id']]['name']
    else:
        evidence, source_map = _legacy_sources(source, context)
    criteria = []
    for row in result.get('criteria', []):
        spec = specs[row['id']]
        band = next((b for b in spec['bands'] if b['id'] == row.get('band_id')), {})
        criteria.append({'id': row['id'], 'name': spec['name'], 'score': row['score'],
            'max_score': spec['max_score'], 'level': row.get('band_id'), 'score_range': band.get('range'),
            'reason': _reason(row),
            'evidence_ids': [source_map[sid] for sid in row.get('evidence_ids', []) if sid in source_map],
            'original_evidence_ids': row.get('evidence_ids', [])})
        if event_context:
            linked = [e for e in evidence if e['criterion_id'] == row['id']]
            criteria[-1]['evidence_ids'] = [e['id'] for e in linked]
            criteria[-1]['related_unit_ids'] = list(dict.fromkeys(u['id'] for e in linked for u in e['units']))
            if row['id'] == 'C3':
                errors = [f['analysis'] for f in findings if f['kind'] == 'knowledge_review' and f.get('status') == 'confirmed_error']
                if errors:
                    criteria[-1]['reason'] += '具体知识核查：' + '；'.join(errors) + '。'
    value = details.get('score')
    if isinstance(value, dict): value = value.get('value')
    if status != 'scored': value = None
    target.update(status='evidence_only' if status == 'evidence_extracted' else status,
        score={'value': value, 'max': 35, 'level': None, 'method': 'section_caps', 'weights': {},
               'note': '七项评分按内容段边界合成，采用引擎最终总分，不直接重加分项'},
        criteria=criteria, evidence=evidence, rubric_version=RULES['version'],
        sections=copy.deepcopy(result.get('sections', [])), boundaries=copy.deepcopy(result.get('boundaries', [])),
        content_caps=copy.deepcopy(result.get('content_caps', [])),
        defense_adjustments=copy.deepcopy(result.get('defense_adjustments', [])),
        review_adjustments=copy.deepcopy(result.get('review_adjustments', [])),
        input_coverage={'stages': {k: len(context.get(k, [])) for k in ('teaching', 'defense')},
                        'units': {'board_images': len(source.get('board_images', []))},
                        'identity': {'status': source.get('roles', {}).get('status'),
                                     'excluded_ids': source.get('roles', {}).get('excluded_non_evidential_ids', [])}},
        assessment={'summary': '；'.join(f"{r['id']} {r['score']}：{r['reason']}" for r in criteria) or str(result.get('errors', '')),
                    'strengths': [], 'observations': [], 'limitations': [r['limitation'] for r in result.get('criteria', []) if r.get('limitation')],
                    'improvements': [], 'confidence': None}, warnings=[])
    if status in ('error', 'failed', 'incomplete'):
        target['warnings'] = [str(error.get('message', error)) if isinstance(error, dict) else str(error)
                              for error in result.get('errors', [])]
    if event_context:
        target.pop('evidence_findings', None)
        target['evidence_format'] = 'unit_observation_summary_v1'
        target['teaching_process'] = {key: copy.deepcopy(event_context.get(key)) for key in ('version', 'sha256', 'units')}
        target['teaching_process'].update(event_count=len(event_context['events']), artifact='agent7_seven/teaching_process.json')
        target['input_coverage']['events'] = {'units': len(event_context['units']), 'events': len(event_context['events']),
            'sha256': event_context['sha256'], 'version': event_context['version'],
            'source_catalog': 'agent7_seven/evaluation.json#/source_index', 'evidence_display': 'unit_observation_summary_v1'}
    if source.get('textbook_retrieval'):
        target['input_coverage']['textbook'] = {'status': source['textbook_retrieval']['status'],
            'collection': source['textbook_retrieval']['collection'],
            'reference_ids': [r['ref_id'] for r in source['textbook_retrieval']['references']]}
