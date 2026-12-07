"""Keyed wire format for every frozen goal in a single merged model call."""
import copy


VERSION = 'c1_keyed_json_v1_20261207'


def encode(value):
    """Separate goal metadata and parts; do not change assessment values."""
    source = copy.deepcopy(value)
    goals = source['goals']
    by_goal, by_part = {}, {}
    for goal in goals:
        parts = goal.pop('parts')
        gid = goal['goal_id']
        if gid in by_goal:
            raise ValueError('duplicate frozen goal: ' + gid)
        by_goal[gid] = goal
        for part in parts:
            pid = part['part_id']
            if pid in by_part:
                raise ValueError('duplicate frozen part: ' + pid)
            by_part[pid] = part
    result = {}
    for key, row in source.items():
        if key == 'goals':
            # Keep evidence ahead of the overall impact and grade in the wire
            # skeleton; changing nesting must not invite score-first output.
            result['goals_by_id'], result['parts_by_id'] = by_goal, by_part
        else:
            result[key] = row
    return result


def decode(value, task):
    """Reassemble only the question-defined membership, with no inferred IDs."""
    if not isinstance(value, dict):
        raise ValueError('C1 response must be an object')
    if 'goals_by_id' not in value and 'parts_by_id' not in value:
        # Existing stored responses retain their original contract/validation.
        return copy.deepcopy(value), []
    if 'goals' in value:
        raise ValueError('C1 cannot mix goals and keyed transport')
    goals, parts = value.get('goals_by_id'), value.get('parts_by_id')
    expected_goals = {g['id'] for g in task['goals']}
    expected_parts = {p['id'] for g in task['goals'] for p in g['parts']}
    if not isinstance(goals, dict) or set(goals) != expected_goals:
        raise ValueError('goals_by_id must contain exactly the frozen G IDs')
    if not isinstance(parts, dict) or set(parts) != expected_parts:
        raise ValueError('parts_by_id must contain exactly the frozen P IDs')
    result = copy.deepcopy(value)
    result.pop('goals_by_id'); result.pop('parts_by_id')
    result['goals'] = []
    for definition in task['goals']:
        gid = definition['id']
        goal = copy.deepcopy(goals[gid])
        if not isinstance(goal, dict) or goal.get('goal_id') != gid or 'parts' in goal:
            raise ValueError('keyed goal metadata must match frozen goal_id: ' + gid)
        goal['parts'] = []
        for definition_part in definition['parts']:
            pid = definition_part['id']
            part = parts[pid]
            if not isinstance(part, dict) or part.get('part_id') != pid:
                raise ValueError('keyed part must match frozen part_id: ' + pid)
            goal['parts'].append(copy.deepcopy(part))
        result['goals'].append(goal)
    return result, [{'type': 'decode_frozen_keyed_C1_transport', 'version': VERSION,
                     'text_or_scores_changed': False, 'goal_membership': 'frozen_question_blueprint'}]
