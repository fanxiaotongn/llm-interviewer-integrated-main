"""One question-only analysis; deterministic copies for every later stage."""
import copy
import math


def content_tasks(task):
    return [{
        'id': g['id'], 'requirement_ids': copy.deepcopy(g['requirement_ids']),
        'description': g['description'],
        'kind': 'process' if any(p['nature'] == 'stage' for p in g['parts']) else 'concept',
        'essential_parts': [{
            'id': p['id'], 'description': p['description'],
            'source_ref': 'QSIDEBAR' if p['source_zone'] == 'sidebar' else 'QTEXT',
            'importance': p['importance'], 'requirement_link': p['necessity'],
            'missing_consequence': p['necessity'],
        } for p in g['parts']],
    } for g in task['goals']]


def fixed_task(task):
    return {'content_tasks': content_tasks(task),
            'performance_requirements': copy.deepcopy(task['performance_requirements']),
            'constraints': copy.deepcopy(task['constraints'])}


def validate_routing(task, context):
    from .baseline.validation import validate, require
    routed = fixed_task(task)
    validate('task', routed, context, {'references': []}, [], {}, {})
    routes = {'activity': 'O', 'summary': 'O', 'duration': 'O',
              'questions': 'I', 'introduction': 'A', 'board': 'B'}
    for row in routed['performance_requirements']:
        require(row['dimension'] == routes[row['kind']], 'performance requirement route mismatch')
        require(isinstance(row.get('description'), str) and row['description'].strip(), 'requirement description required')
    actual = {rid for row in routed['performance_requirements'] for rid in row['requirement_ids']}
    require(actual == set(task['non_content_requirement_ids']), 'non-content IDs must match performance routing')
    require(set(task['constraints']) == {'expected_seconds', 'question_count'}, 'constraint keys mismatch')
    for field, value in task['constraints'].items():
        require(value is None or type(value) in (int, float) and math.isfinite(value) and value > 0,
                field + ' must be positive or null; only use published question requirements')
