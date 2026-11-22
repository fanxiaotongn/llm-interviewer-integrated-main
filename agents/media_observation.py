"""Deterministic shape adaptation; never invent a media observation or score."""
import copy
import re


def _absolute_time(value, unit):
    if not isinstance(value, str) or ':' not in value:
        return value
    chunks = re.findall(r'\d+(?::\d+){1,2}(?:\.\d+)?', value)
    if not chunks:
        return value
    def seconds(text):
        total = 0.0
        for part in text.split(':'): total = total * 60 + float(part)
        return total
    times = [seconds(s) for s in chunks]
    start, end = float(unit['start']), float(unit['end'])
    if all(0 <= t <= end-start+1 for t in times):
        return ' - '.join(f'{start+t:.2f}' for t in times)
    return value


def normalize(module, observation, unit):
    if not isinstance(observation, dict) or observation.get('status') == 'error':
        return observation
    if module == 'appearance' and observation.get('evidence_list'):
        return observation
    if module == 'verbal' and observation.get('dimension_evidence'):
        return observation
    raw = copy.deepcopy(observation)
    if module == 'appearance':
        rows = []
        for dimension_id in ('appearance_dress_2', 'appearance_behavior_3'):
            group = raw.get(dimension_id)
            if not isinstance(group, dict): continue
            for item in group.get('evidence', []):
                if not isinstance(item, dict) or not item.get('observation'): continue
                rows.append({'dimension_id': dimension_id,
                             'absolute_time': _absolute_time(item.get('timestamp'), unit),
                             'observation': item['observation']})
        if rows:
            return {'evidence_list': rows, 'transport_normalization': 'named_dimensions_to_evidence_list',
                    'raw_observation': raw}
    elif module == 'verbal' and isinstance(raw.get('dimension_scores'), list):
        dims = []
        for row in raw['dimension_scores']:
            if not isinstance(row, dict) or row.get('dimension_id') not in (
                    'verbal_clarity_accuracy_speed_8', 'verbal_interaction_affinity_7'): continue
            items = []
            for item in row.get('evidence', []):
                if isinstance(item, dict) and item.get('description'):
                    items.append({'timestamp': _absolute_time(item.get('timestamp'), unit),
                                  'observation': item['description'], 'indicator': item.get('type')})
            if items: dims.append({'dimension_id': row['dimension_id'], 'evidence_items': items})
        if dims:
            return {'dimension_evidence': dims, 'transport_normalization': 'dimension_scores_evidence_to_observations',
                    'raw_observation': raw}
    return observation
