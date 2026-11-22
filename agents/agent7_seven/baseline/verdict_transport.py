"""Error scope is distinct from C1's core/support/detail content importance."""
import copy


def output_schema(stage, value):
    result = copy.deepcopy(value)
    if stage in ('fact_verify', 'defense_review'):
        for verdict in result['verdicts']:
            verdict.pop('scope', None)
            verdict.pop('impact', None)
            verdict['error_scope'] = 'core|local|null：仅confirmed_error填写core/local，其他状态为null'
            verdict['error_impact'] = 'minor|substantial|fundamental|null：仅confirmed_error填写，其他状态为null'
    elif stage == 'decision_review':
        for group in result['issue_groups']:
            group.pop('scope', None)
            group['issue_scope'] = 'core|local；这是错误影响范围，不是内容重要性support/detail'
    return result


def canonicalize(stage, value):
    result = copy.deepcopy(value)
    notes = []
    if stage in ('fact_verify', 'defense_review'):
        for row in result.get('verdicts', []):
            original = {key: row.get(key) for key in ('scope', 'impact', 'error_scope', 'error_impact') if key in row}
            if row.get('status') in ('supported', 'uncertain'):
                # Downstream scoring consumes scope/impact only for confirmed
                # errors. Non-errors get explicit non-applicable placeholders;
                # this does not classify a potential error as local or minor.
                row.update(scope='local', impact='minor', error_classification_applicable=False)
                notes.append({'type': 'non_error_scope_not_applicable', 'claim_id': row.get('claim_id'),
                              'original_fields': original, 'truth_status_changed': False, 'scores_changed': False})
            else:
                for transport, canonical in (('error_scope', 'scope'), ('error_impact', 'impact')):
                    if transport in row:
                        if canonical in row and row[canonical] != row[transport]:
                            raise ValueError(str(row.get('claim_id')) + ': conflicting ' + canonical)
                        row[canonical] = row[transport]
                # Invalid confirmed-error labels are rejected, never guessed.
                if row.get('scope') not in ('core', 'local'):
                    raise ValueError(str(row.get('claim_id')) + ': confirmed_error.error_scope只能core/local，不能support/detail/null')
                if row.get('impact') not in ('minor', 'substantial', 'fundamental'):
                    raise ValueError(str(row.get('claim_id')) + ': confirmed_error.error_impact取值无效')
                row['error_classification_applicable'] = True
            row.pop('error_scope', None)
            row.pop('error_impact', None)
    elif stage == 'decision_review':
        for row in result.get('issue_groups', []):
            if 'issue_scope' in row:
                if 'scope' in row and row['scope'] != row['issue_scope']:
                    raise ValueError(str(row.get('id')) + ': conflicting issue_scope')
                row['scope'] = row.pop('issue_scope')
    return result, notes
