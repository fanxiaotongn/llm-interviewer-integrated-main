"""Source-bound identity reconstruction, without experiment/batch dependencies."""
import copy,json,time
from pathlib import Path
from agents.agent7_seven.shared_input import (ROLE_VERSION,ROLES,load_fresh,object_hash,require_ready,validate_role_response,verified_exclusion)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(6):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                # These files are per-case or coordinator-owned, with no concurrent writers.
                # Some Windows file monitors deny replace while permitting an ordinary write.
                path.write_text(temporary.read_text(encoding='utf-8'), encoding='utf-8')
                break
            time.sleep(.1 * (attempt + 1))

def restore_draft(context, record, draft):
    """Reuse only same-source identity decisions, never any historical scores."""
    if (draft.get('version') != ROLE_VERSION or draft.get('input_sha256') != record['input_sha256']
            or draft.get('manual_sha256') != record['manual_sha256']):
        raise ValueError('身份草稿与本次原始输入/人工修正不匹配')
    saved = draft.get('segments', [])
    by_id = {r['id']: r for r in saved}
    if len(saved) != len(by_id) or set(by_id) != {r['id'] for r in record['segments']}:
        raise ValueError('身份草稿片段集合不匹配')
    context = copy.deepcopy(context)
    for row in context['teaching'] + context['defense']:
        old = by_id[row['id']]
        if old.get('text_sha256') != object_hash(row['text']):
            raise ValueError('身份草稿原话已改变：' + row['id'])
        if row.get('role') in ROLES and old.get('role') != row['role']:
            raise ValueError('身份草稿不能覆盖来源中的明确role：' + row['id'])
        if old.get('role') not in ROLES | {'unknown', None}:
            raise ValueError('身份草稿角色无效')
        if old.get('evidence_policy') == 'excluded_non_evidential' and not verified_exclusion(row, old):
            raise ValueError('身份草稿非证据排除缺少有效核验')
        row['role'] = old.get('role')
    return context, copy.deepcopy(draft)
