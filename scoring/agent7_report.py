"""Seven-part report adapter. The engine owns capped /35 totals."""
import copy
from agents.agent7_seven.engine import RULES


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


def populate(target, raw):
    details = raw.get('score_details') or {}
    source = raw.get('evidence') or {}
    context = source.get('context') or {}
    result = source.get('engine_result') or details
    status = raw.get('status', 'incomplete')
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
    specs = {r['id']: r for r in RULES['criteria']}
    criteria = []
    for row in result.get('criteria', []):
        spec = specs[row['id']]
        band = next((b for b in spec['bands'] if b['id'] == row.get('band_id')), {})
        criteria.append({'id': row['id'], 'name': spec['name'], 'score': row['score'],
            'max_score': spec['max_score'], 'level': row.get('band_id'), 'score_range': band.get('range'),
            'reason': _reason(row),
            'evidence_ids': [source_map[sid] for sid in row.get('evidence_ids', []) if sid in source_map],
            'original_evidence_ids': row.get('evidence_ids', [])})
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
    if source.get('textbook_retrieval'):
        target['input_coverage']['textbook'] = {'status': source['textbook_retrieval']['status'],
            'collection': source['textbook_retrieval']['collection'],
            'reference_ids': [r['ref_id'] for r in source['textbook_retrieval']['references']]}
