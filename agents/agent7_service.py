"""Main-workflow adapter; no experimental modules, prior grades or CLI replay."""
import copy
import hashlib
import json
from pathlib import Path

from agents.agent7_seven.engine import evaluate as score_seven, RULES
from agents.agent7_seven.baseline.clients import call_model, load_env, output_budget, ModelError
from agents.agent7_seven.c1.transport import VERSION as C1_TRANSPORT_VERSION
from agents.agent7_seven.baseline.frame_selection import select_board_frames
from agents.agent7_seven.baseline.retrieval import KnowledgeBase
from agents.agent7_seven.shared_input import require_ready, object_hash
from preprocessing.interview_identity.shared import prepare
from agents.agent7_seven.event_context import build_event_context


def _write(root, folder, name, value):
    if root:
        path = Path(root) / folder / (name + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def inputs(facts, env_file=None):
    if facts.get('_agent7_identity_error'):
        raise ValueError('共享身份准备失败：' + facts['_agent7_identity_error'])
    if '_agent7_context' not in facts:
        facts, _ = prepare(facts, env_file, bundle=facts.get('_identity_bundle'))
    context, roles = facts['_agent7_context'], facts['_agent7_roles']
    require_ready(context, roles)
    images = select_board_frames(facts.get('teaching_units', {}).get('items', []),
                                 asset_root=Path(facts.get('_asset_root', '.')))
    for index, image in enumerate(images, 1):
        image['id'] = f'IMG{index:02d}'
    return context, roles, images


def extract(facts, env_file=None):
    """Source preparation only. Extraction-only mode never secretly scores."""
    context, roles, images = inputs(facts, env_file)
    return {'format': 'agent7_seven_sources', 'context': context, 'roles': roles,
            'board_images': images, 'input_sha256': object_hash(context)}, {'generation_calls': 0}


def score(evidence, env_file=None, *, facts=None):
    if facts is None:
        raise ValueError('七分项评分需要当前facts及已核验身份；不能只凭旧证据目录评分')
    result, usage = evaluate(facts, env_file)
    return result['score_details'], usage


def evaluate(facts, env_file=None, *, model_call=None, knowledge_factory=None):
    load_env(env_file)
    context, roles, images = inputs(facts, env_file)
    event_context = build_event_context(facts, context)
    artifact = Path(facts['_agent_output_root']) / 'agent7_seven' if facts.get('_agent_output_root') else None
    if artifact and artifact.exists():
        raise ValueError('Agent7产物目录已存在；请指定新的输出目录，不覆盖旧成绩')
    persist = lambda folder, name, value: _write(artifact, folder, name, value)
    persist('', 'input', context); persist('', 'roles', roles); persist('', 'board_images', images)
    if event_context:
        persist('', 'teaching_process', event_context)
    runtime_root = Path(__file__).parent / 'agent7_seven'
    runtime_files = {str(p.relative_to(runtime_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in runtime_root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    persist('', 'runtime_manifest', {'version': RULES['version'], 'package': 'agents.agent7_seven',
                                   'files': runtime_files, 'main_workflow_connected': True})
    persist('', 'runtime_configuration', {'normal_generation_calls': 4,
        'output_budgets': {s: output_budget(s) for s in ('c1_task', 'assess', 'board', 'audit')},
        'identity_shared': True, 'historical_scores_used': False,
        'c1_transport_version': C1_TRANSPORT_VERSION, 'json_recovery': 'validated_complete_prefix_once'})
    if not images:
        raise ValueError('缺少可观察板书帧，不能生成完整35分成绩')
    requests = []
    def model(stage, system, user, submitted_images=None):
        print('Agent7', stage, 'calling', flush=True)
        persist('actual_prompts', f'{len(requests)+1:02d}_{stage}', {'system': system, 'user': user})
        requests.append({'stage': stage})
        try:
            value, usage = (model_call or call_model)(stage, system, user, submitted_images)
        except ModelError as error:
            partial = getattr(error, 'partial_response', None)
            usage = {key: partial[key] for key in ('model', 'max_output_tokens', 'usage') if key in (partial or {})}
            usage.update(status='error', error=str(error))
            requests[-1]['usage'] = usage
            persist('actual_responses', f'{len(requests):02d}_{stage}',
                    {'error': str(error), 'raw_response': partial, 'usage': usage})
            raise
        requests[-1]['usage'] = usage
        persist('actual_responses', f'{len(requests):02d}_{stage}', {'response': value, 'usage': usage})
        return value, usage
    with (knowledge_factory or KnowledgeBase)() as kb:
        title = context['question']['title']
        knowledge = {'status': 'retrieved', 'collection': kb.collection.name, 'references': [],
                     'queries': [], 'targeted_retrieval': [], 'base_retrieval': 'fresh title query'}
        for hit in kb.retrieve(title, [title], top_k=2):
            knowledge['references'].append({'ref_id': f'KB{len(knowledge["references"])+1:02d}',
                'chunk_id': hit['chunk_id'], 'content': hit['content'], 'metadata': hit['metadata'], 'topics': [title]})
        def retrieve(stage, queries, active):
            by_chunk = {r['chunk_id']: r for r in active['references']}
            for query in queries:
                ids = []
                for hit in kb.retrieve(query['query'], query['keywords'], top_k=2):
                    if hit['chunk_id'] not in by_chunk:
                        ref = {'ref_id': f'KB{len(active["references"])+1:02d}', 'chunk_id': hit['chunk_id'],
                               'content': hit['content'], 'metadata': hit['metadata'], 'topics': [query['topic']]}
                        active['references'].append(ref); by_chunk[hit['chunk_id']] = ref
                    ids.append(by_chunk[hit['chunk_id']]['ref_id'])
                active['targeted_retrieval'].append({'stage': stage, **query, 'reference_ids': ids})
            persist('', 'knowledge', active)
        persist('', 'knowledge', knowledge)
        result = score_seven(context, roles, images, knowledge, model_call=model, retrieve=retrieve,
                             persist=persist, event_context=event_context)
    result.setdefault('integration', {})['main_workflow_connected'] = True
    persist('', 'evaluation', result)
    persist('', 'calls', requests)
    usage = {'generation_calls': len(requests), 'requests': requests,
             'identity_generation_calls': 0, 'identity_policy': 'shared before scoring',
             'artifact_dir': str(artifact) if artifact else None}
    details = copy.deepcopy(result)
    details['score'] = result.get('score', {}).get('value')
    details['format'] = 'agent7_seven_v2'
    details['rubric_version'] = RULES['version']
    details['artifact_dir'] = str(artifact) if artifact else None
    return {'status': 'error' if result['status'] == 'failed' else result['status'], 'score_details': details,
            'evidence': {'format': 'agent7_seven_sources', 'context': context, 'roles': roles,
                         'board_images': images, 'textbook_retrieval': knowledge,
                         'teaching_process': event_context,
                         'engine_result': result}}, usage
