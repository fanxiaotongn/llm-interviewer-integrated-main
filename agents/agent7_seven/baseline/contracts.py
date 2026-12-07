"""Lean v2 output contracts. Sources are anchored by IDs; full raw quotes are attached locally."""
def grade():
    return {"score": 0.0, "band_id": "实际区间ID", "evidence_ids": [], "basis": "", "limitation": "",
            "why_not_lower": "", "why_not_higher": ""}

CLAIM = {"id": "F01", "segment_ids": ["T0001"], "proposition": "考生实际表达的完整历史命题，不替考生纠错",
         "suspect_reason": "可为空", "topic": "独立命题主题"}
VERDICT = {"claim_id": "F01", "status": "supported|confirmed_error|uncertain", "scope": "core|local",
           "impact": "minor|substantial|fundamental", "reference_ids": ["QTEXT"], "reason": "具体一致或冲突",
           "correction_segment_ids": [],
           "candidate_meaning": "忠于上下文的实际命题，不强化语义",
           "reference_meaning": "教材明确支持的命题；未提及不等于否定",
           "evidence_relation": "direct_support|direct_conflict|insufficient|transcription_ambiguous",
           "context_check": "上下文限定、起点/持续时期、省略与纠正的核查",
           "conflict": "确认错误时说明为何不能同时成立；其他状态可空",
           "core_impact": "core错误对本课主要理解的具体影响，local可空"}
QUERY = {"topic": "具体疑点", "query": "核验原命题及冲突关系，不把错误改写成正确知识再检索", "keywords": ["实体"]}
SCHEMAS = {
"task": {"content_tasks": [{"id": "CT01", "requirement_ids": ["R01"], "kind": "process|concept|explanation",
    "description": "", "essential_parts": [{"id": "P01", "description": "教学内容部分，不是逐句清单", "source_ref": "QTEXT",
    "importance": "core|support|detail", "requirement_link": "与基本要求的关系",
    "missing_consequence": "缺失对教学目标的影响；细节不构成主线缺失"}]}],
    "performance_requirements": [{"id": "PR01", "requirement_ids": ["R02"], "dimension": "A|I|B|O", "kind": "activity|questions|summary|duration|introduction|board", "description": ""}],
    "constraints": {"expected_seconds": None, "question_count": None}},
"fact_scan": {"claims": [CLAIM], "lookup_queries": [QUERY], "scan_coverage": "已逐段检查了哪些人物、时代、因果和概念关系；不得宣称抽样即穷尽"},
"fact_verify": {"verdicts": [VERDICT], "coverage_notes": ""},
"teaching": {"grades": {k: grade() for k in ("A", "C1", "C2", "C3", "I", "O")},
    "task_coverage": [{"task_id": "CT01", "parts": [{"part_id": "P01", "status": "fulfilled|partial|mentioned|absent", "segment_ids": [], "reason": "未出现时写明完整试讲核查",
    "whole_transcript_checked": True, "missing_function": "核心缺失时具体说明哪个教学功能未完成"}]}],
    "core_delivery": "absent|fragmentary|mainline|complete",
    "transformation": {"predominant": "reading|mixed|processed", "coverage": "none|isolated|some_key|most_key|comprehensive",
        "examples": [{"segment_ids": ["T0001"], "material_ref": "allowed material ID or null", "claim_ids": ["F01"], "kind": "verbatim|paraphrase|explanation|analysis", "reason": "实际解释内容，而非方法名；无可引用材料时填null"}],
        "core_task_analysis": [{"task_id":"CT01", "mode":"reading|mixed|processed|unimplemented", "segment_ids":[], "reason":"该任务的实质加工覆盖；未讲不直接算照读"}], "reason": ""},
    "interaction": {"response_handling": "none|formulaic|simple|substantive", "question_segment_ids": [], "feedback_segment_ids": [],
        "chains":[{"question_segment_ids":[], "answer_segment_ids":[], "feedback_segment_ids":[], "function":"none|formulaic|simple|explanation|followup|correction|synthesis", "reason":"实际推进了什么"}], "reason": ""},
    "organization": {"activity_status": "not_required|absent|announced|misaligned|partial|implemented", "activity_segment_ids": [], "activity_reason": "",
        "summary_status": "absent|label_only|partial|effective", "summary_segment_ids": [], "summary_reason": "", "time_impact": "none|local|major", "reason": "",
        "activity_chains": [{"id":"ACT01", "task":"实际布置的任务，不补教材答案",
            "task_segment_ids":[], "process_segment_ids":[], "output_segment_ids":[],
            "feedback_segment_ids":[], "closure_segment_ids":[],
            "theme_link_reason":"是否对应题目指定主题或本课任务", "reason":"实际推进到哪里，仍缺什么"}]}},
"defense_analysis": {"qa": [{"id": "QA01", "question_segment_ids": [], "answer_segment_ids": [], "intent": "考官要核查什么",
    "required_points": ["回答必须触及的核心要点"], "covered_points": [], "missed_points": [],
    "relevance": "direct|partial_core|related_only|off_topic|unjudgeable", "assessment": "correct|partly_correct|incorrect|off_topic|unjudgeable",
    "reason": "", "related_dimensions": ["C3"], "enrichment_points":[],
    "final_answer_segment_ids":[], "self_correction":"none|explicit|implicit", "self_correction_reason":""}],
    "claims": [{**CLAIM, "id": "DF01", "segment_ids": ["D0002"]}], "lookup_queries": [QUERY]},
"defense_review": {"verdicts": [{**VERDICT, "claim_id": "DF01"}],
    "issue_updates": [{"claim_id": "F01", "status": "resolved|partly_resolved|unresolved|not_asked", "qa_ids": [], "answer_segment_ids": [], "reason": "仅承认或否认不是解决",
        "question_relation":"direct|same_relation|none", "question_segment_ids":[], "relation_reason":"考官原话如何核查了同一个错误关系；未问到不得加严"}],
    "c2_recovery": {"increase": 0.0, "qa_ids": [], "segment_ids": [], "reason": ""}, "c3_review": grade(),
    "classroom_rechecks": [{"criterion": "C1|I|O", "qa_ids": [], "classroom_segment_ids": [], "finding": "", "replacement_grade": grade(),
        "revised_task_coverage": None, "revised_interaction": None, "revised_organization": None}],
    "limitations": []},
"board": {"grade": grade(), "content_level": "unobservable|generic_titles|discipline_labels|substantive_points|substantive_relations",
    "observations": [{"id": "BE01", "image_id": "IMG01", "visible_text": "图中可见原文", "description": "位置及连接对象",
        "relation": "none|temporal|causal|inclusion|definition|association|comparison", "correctness": "correct|incorrect|ambiguous|unknown",
        "scope": "core|local", "reference_ids": [], "reason": "具体关系核查", "correction_image_ids": []}], "limitations": []}
}

# Board schema is deliberately identical to v2. The final review never grades B.
SCHEMAS['decision_review'] = {
    'issue_groups':[{'id':'IG01','claim_ids':['F01'], 'status':'confirmed_error|resolved|uncertain|not_error',
        'scope':'core|local', 'severity':'minor|material|severe|fundamental',
        'reference_ids':[], 'evidence_segment_ids':[], 'conflict':'具体直接反证，不是教材未提到',
        'core_impact':'损害哪项核心理解', 'independence_reason':'与其他问题独立或合并重复的理由',
        'defense_state':'not_asked|resolved|partly_resolved|unresolved|new_error',
        'qa_ids':[], 'question_segment_ids':[], 'answer_segment_ids':[],
        'relation_reason':'相关考官问题或未问到；新增答辩错误说明其回答语境',
        'persistence_segment_ids':[], 'severity_reason':'严重程度依据，不因涉及核心就判严重'}],
    'c1_review':{'grade':grade(), 'missing_part_ids':[], 'whole_transcript_checked':True,
        'reason':'仅核心功能缺失才能列missing_part_ids；支撑/细节遗漏不触发2.9边界'},
    'c3_review':grade(),
    'content_cap_review':{'status':'confirmed|not_applicable|needs_review','issue_group_ids':[],
        'overall_core_distorted':False,'reason':'两个独立已核实核心问题且损害整体教学，不能只数主题'},
    'cross_dimension_checks':[{'issue_group_id':'IG01','affected_criteria':['C3'],
        'independent_effects':[{'criterion':'C3','reason':'此项功能受到何种独立影响','segment_ids':[]}]}],
    'consistency_checks':[{'criterion':'C1|C2|C3|I|O','status':'consistent|needs_review','reason':'档位、理由与结构化观察是否冲突'}]
}

# C1 is supplied by the independent v3 component, never scored a second time.
SCHEMAS['teaching']['grades'].pop('C1')
SCHEMAS['decision_review'].pop('c1_review')
SCHEMAS['decision_review']['consistency_checks'][0]['criterion'] = 'C2|C3|I|O'
SCHEMAS['defense_review']['classroom_rechecks'][0]['criterion'] = 'I|O'
SCHEMAS['decision_review']['reviewed_core_delivery'] = 'absent|fragmentary|mainline|complete'
SCHEMAS['decision_review']['final_classroom_revisions'] = [{
    'criterion': 'C2|I|O', 'reason': '终审发现矛盾时同次修正；无修正填空数组',
    'classroom_segment_ids': [], 'replacement_grade': grade(),
    'revised_transformation': None, 'revised_interaction': None, 'revised_organization': None,
}]

# Combined transports: one text call carries several independent sub-contracts.
# The merged response is split back into the original stage names and each part
# is validated by its own existing validator, so no sub-contract changes shape.
import copy as _copy
from ..c1.contracts import SCHEMAS as _C1_SCHEMAS

SCHEMAS['assess'] = {
    'teaching': _copy.deepcopy(SCHEMAS['teaching']),
    'fact_scan': _copy.deepcopy(SCHEMAS['fact_scan']),
    'defense_analysis': _copy.deepcopy(SCHEMAS['defense_analysis']),
    'c1_assess': _copy.deepcopy(_C1_SCHEMAS['c1_assess']),
}
SCHEMAS['audit'] = {
    'fact_verify': _copy.deepcopy(SCHEMAS['fact_verify']),
    'defense_review': _copy.deepcopy(SCHEMAS['defense_review']),
    'decision_review': _copy.deepcopy(SCHEMAS['decision_review']),
    'c1_review': _copy.deepcopy(_C1_SCHEMAS['c1_review']),
}
