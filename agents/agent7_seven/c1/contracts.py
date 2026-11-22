"""C1-only contracts. No examiner labels or baseline scores are model inputs."""
def grade():
    return dict(score=0.0, band_id='C1_1', evidence_ids=[], basis='', limitation='',
                why_not_lower='', why_not_higher='')

TASK = {
    'goals': [{
        'id': 'G01', 'requirement_ids': ['R01'],
        'description': '基本要求中的主要内容目标，不为每个例子单建目标',
        'required_function': '本目标要求学生形成的内容认识',
        'parts': [{
            'id': 'P01', 'description': '', 'importance': 'core|support|detail',
            'nature': 'stage|concept_group|relation|background|example|datum|material|detail',
            'source_zone': 'body|sidebar',
            'necessity': '为何不可缺，或为何只是支撑/例证',
            'acceptable_alternatives': '同义、合并或替换证据的允许方式；不替考生补推理',
            'explicit_requirement_quote': '',
        }],
    }],
    'non_content_requirement_ids': ['R02'],
    'material_policy': '区分正文与附栏，混入正文的附栏仍不自动成为必用材料',
    'performance_requirements': [{
        'id': 'PR01', 'requirement_ids': ['R02'], 'dimension': 'A|I|B|O',
        'kind': 'activity|questions|summary|duration|introduction|board',
        'description': '只根据题目确定组织要求；复合要求允许同时关联内容目标与本路由',
    }],
    'constraints': {'expected_seconds': None, 'question_count': None},
}

ASSESSMENT = {
    'whole_transcript_checked': True,
    'goals': [{
        'goal_id': 'G01', 'status': 'fulfilled|partial|mentioned|absent',
        'parts': [{
            'part_id': 'P01', 'status': 'fulfilled|partial|mentioned|absent',
            'segment_ids': [],
            'equivalence_check': {
                'direct': '直接讲述核查', 'synonym': '同义概括核查',
                'merged': '跨片段合并核查', 'material': '材料分析是否实际体现',
            },
            'meaning_scope': {
                'covered_meanings': [{
                    'meaning': '仅概括以下原话实际表达的含义，不复制教材完整答案',
                    'segment_ids': ['T0001'],
                    'quotes': [{'segment_id': 'T0001', 'quote': '该T片段中的连续原话，不改字、不用省略号拼接'}],
                    'reason': '原话如何支持该含义；不能添加动作、对象、时间精度、因果或转变',
                }],
                'uncovered_meanings': ['尚缺的不同实质含义，无则空数组'],
                'missing_required_meanings': ['上述缺口中妨碍本part主要内容功能完成的必要含义；仅辅助细节缺失时为空'],
                'inference_boundary': '不能从已有含义额外推定什么；不得用模型常识补齐',
            },
            'reason': '忠于实际课堂，不能仅因原句未出现判断absent',
        }],
        'segment_ids': [],
        'achieved_function': '已有讲述实际完成什么',
        'missing_function': '尚缺什么内容认识；没有则写无',
        'loss_level': 'none|local|major',
        'decisive_part_ids': [],
        'why_existing_evidence_insufficient': '已有其他讲述为何不足以完成本目标；不能只复述未出现某句',
        'loss_reason': '局部完整性不足还是主要目标未完成，不能按点数判断',
        'transition_check': {
            'gap_type': 'not_applicable|none|isolated_endpoint|transition_chain',
            'reason': '区分只少终点节点与关键转变、结果和结局共同缺失，不把后者统称次要终点遗漏',
            'segment_ids': [],
        },
    }],
    'overall_impact': 'none|local_gaps|major_goal_unmet|core_absent',
    'major_goal_ids': [],
    'impact_reason': '结合全课与基本要求说明，不因单个core遗漏自动封顶',
    'grade': grade(),
    'consistency': {'status': 'consistent|needs_review', 'reason': ''},
}

import copy
REVIEW = copy.deepcopy(ASSESSMENT)
REVIEW['goals'][0]['parts'][0]['evidence_audit'] = {
    'status': 'supported|corrected|needs_review',
    'removed_or_narrowed_claims': ['初评中删除或缩小的无原话支持内容；没有则为空数组'],
    'reason': '逐项重读原话；是否需要补入额外历史动作或关系才能得到覆盖结论',
}
REVIEW['review_changes'] = [{'target': 'G01/P01或grade', 'change': '维持或修正', 'reason': '课堂证据与规则依据'}]
REVIEW['defense_use'] = '答辩只用于回查T证据，不能把D内容算作课堂达成'
REVIEW['band_audit'] = {
    'remaining_gap_level': 'none|minor|substantial|major',
    'content_sufficiency': 'unimplemented|incomplete|basic|mostly|sufficient',
    'positive_evidence': [{'goal_id': 'G01', 'segment_ids': ['T0001'], 'reason': '当前档位需要的正向达成证据'}],
    'gap_reason': '遗漏的是例证还是必要内容/关系；为何只是次要或为何属实质不足',
    'why_above_adjacent_lower_band': '与紧邻下档比较；最低档写不适用并说明，不得跨两三档排除低分来证明高档',
    'why_not_adjacent_higher_band': '为何未达紧邻上档；最高档说明档内为何未到满分',
}
SCHEMAS = {'c1_task': TASK, 'c1_assess': ASSESSMENT, 'c1_review': REVIEW}
