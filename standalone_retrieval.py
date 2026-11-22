"""独立教材检索：Qwen embedding + BM25 + RRF（不生成回答）。

环境：conda activate rag_test；依赖 chromadb requests jieba rank_bm25。
设置 QWEN_BASE_URL、QWEN_API_KEY；可选 CHROMA_HEADERS_JSON 为远程认证头JSON。
运行（在项目根目录）：
    python ragas/standalone_retrieval.py --query "洋务运动的主要内容是什么？"
    python ragas/standalone_retrieval.py --interactive
    python ragas/standalone_retrieval.py --chroma-host localhost --chroma-port 8000 --query "洋务运动"
远程TLS增加 --chroma-ssl；集合通过 --collection 指定。

复制本文件到业务目录后，可直接导入（无需其他项目文件）：
    from standalone_retrieval import RetrievalConfig, TextbookRetriever
    config = RetrievalConfig(db_path=r"D:\\WorkSpace\\Code\\python\\RAG_demo\\ragas\\chroma_db")
    with TextbookRetriever(config) as retriever:
        result = retriever.retrieve("洋务运动的主要内容是什么？")
        contexts = [row["content"] for row in result["retrieved"]]

默认数据库是本文件同目录的chroma_db，移动后请显式指定已有库路径。
初始化一次后可连续retrieve；知识库更新后须重新初始化以重建BM25。
只读取已有集合，不创建集合或写入语料；Chroma客户端自身可能维护本地运行文件。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter, sleep
from urllib.parse import urlsplit

MODEL = "qwen3.7-text-embedding"
DIMENSION = 1024


class RetrievalError(RuntimeError):
    """仅包含本地构造的安全诊断。"""


def environment(name, required=True):
    value = os.environ.get(name, "").strip()
    if not value and sys.platform == "win32":
        import winreg
        for hive, path in ((winreg.HKEY_CURRENT_USER, "Environment"),
                           (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(hive, path) as handle:
                    value = str(winreg.QueryValueEx(handle, name)[0]).strip()
            except OSError:
                continue
            if value:
                break
    if not value and required:
        raise RetrievalError(f"缺少环境变量 {name}")
    return value


def embedding_url(base):
    try:
        u = urlsplit(base)
        if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise ValueError
        u.port
    except (ValueError, TypeError):
        raise RetrievalError("嵌入地址必须为不含凭据、查询参数或片段的HTTPS地址") from None
    base = base.rstrip("/")
    if base.endswith("/embeddings"):
        return base
    return base + ("" if base.endswith("/v1") else "/v1") + "/embeddings"


@dataclass(frozen=True)
class RetrievalConfig:
    db_path: str | Path | None = None
    collection: str = "history_eval_72d537983128"
    chroma_host: str | None = None
    chroma_port: int = 8000
    chroma_ssl: bool = False
    tenant: str = "default_tenant"
    database: str = "default_database"
    headers: dict | None = field(default=None, repr=False)
    candidate_k: int = 20
    top_k: int = 10
    rrf_k: int = 60

    def validate(self):
        if any(type(v) is not int or v <= 0 for v in (self.candidate_k, self.top_k, self.rrf_k)):
            raise RetrievalError("候选数、返回数和RRF常数必须为正整数")
        if self.top_k > 2 * self.candidate_k:
            raise RetrievalError("返回数不能超过两路候选预算之和")
        if any(not isinstance(v, str) or not v.strip() for v in (self.collection, self.tenant, self.database)):
            raise RetrievalError("集合、tenant、database必须非空")
        if type(self.chroma_port) is not int or not 1 <= self.chroma_port <= 65535 or type(self.chroma_ssl) is not bool:
            raise RetrievalError("Chroma端口或TLS参数无效")
        if self.chroma_host is not None:
            if not isinstance(self.chroma_host, str) or not self.chroma_host.strip() or any(c in self.chroma_host for c in "/@?#"):
                raise RetrievalError("Chroma主机请仅填写主机名或IP")
            if self.db_path is not None:
                raise RetrievalError("不能同时指定本地目录和远程Chroma主机")


def tokenize(text):
    import jieba
    return [t.casefold() for t in jieba.lcut_for_search(text)
            if t.strip() and re.search(r"[\w\u4e00-\u9fff]", t)]


def rrf_fuse(vector_rows, bm25_rows, rrf_k=60):
    fused = {}
    for label, rows in (("vector_rank", vector_rows), ("bm25_rank", bm25_rows)):
        for rank, row in enumerate(rows, 1):
            item = fused.setdefault(row["id"], {"id": row["id"], "score": 0.,
                                               "vector_rank": None, "bm25_rank": None})
            item["score"] += 1 / (rrf_k + rank)
            item[label] = rank
            for key in ("vector_distance", "bm25_score"):
                if key in row:
                    item[key] = row[key]
    return sorted(fused.values(), key=lambda r: (-r["score"], r["id"]))


class TextbookRetriever:
    def __init__(self, config=None):
        import requests
        import chromadb
        from chromadb.config import Settings
        from rank_bm25 import BM25Okapi

        self.config = config or RetrievalConfig()
        self.config.validate()
        self.session = None
        self.closed = False
        self.url = embedding_url(environment("QWEN_BASE_URL"))
        self._key = environment("QWEN_API_KEY")
        c = self.config
        try:
            settings = Settings(anonymized_telemetry=False)
            common = dict(settings=settings, tenant=c.tenant, database=c.database)
            if c.chroma_host is not None:
                headers = c.headers
                if headers is None:
                    raw = environment("CHROMA_HEADERS_JSON", required=False)
                    try:
                        headers = json.loads(raw) if raw else None
                    except ValueError:
                        raise RetrievalError("CHROMA_HEADERS_JSON必须为JSON对象") from None
                if headers is not None and (not isinstance(headers, dict) or any(
                        not isinstance(k, str) or not k or not isinstance(v, str) for k, v in headers.items())):
                    raise RetrievalError("Chroma认证头必须为字符串键值对象")
                self.client = chromadb.HttpClient(host=c.chroma_host, port=c.chroma_port,
                                                 ssl=c.chroma_ssl, headers=headers, **common)
            else:
                path = Path(c.db_path) if c.db_path is not None else Path(__file__).resolve().parent / "chroma_db"
                if not (path / "chroma.sqlite3").is_file():
                    raise RetrievalError("已有本地知识库不存在，请指定正确的db_path")
                self.client = chromadb.PersistentClient(path=str(path.resolve()), **common)
            self.collection = self.client.get_collection(c.collection, embedding_function=None)
            self._validate_index()
            self._read_corpus()
            tokens = [tokenize(self.corpus[i]["content"]) for i in self.ids]
            if any(not row for row in tokens):
                raise RetrievalError("教材集合存在无法分词的分块")
            self.bm25 = BM25Okapi(tokens, k1=1.5, b=0.75, epsilon=0.25)
            self.session = requests.Session()
        except BaseException as exc:
            self.close()
            if isinstance(exc, (KeyboardInterrupt, SystemExit, RetrievalError)):
                raise
            raise RetrievalError("知识库连接、配置核验或语料初始化失败，请检查集合与连接参数") from None

    def _validate_index(self):
        metadata = self.collection.metadata or {}
        expected = {"embedding_model": MODEL, "embedding_dimension": DIMENSION,
                    "normalize_embeddings": True, "document_prompt": "", "query_prompt": "",
                    "distance_metric": "cosine", "distance": "cosine", "hnsw:space": "cosine"}
        for key, value in expected.items():
            if key in metadata and metadata[key] != value:
                raise RetrievalError(f"集合配置不匹配：{key}")
        configuration = self.collection.configuration
        spaces = [configuration[name]["space"] for name in ("hnsw", "spann")
                  if isinstance(configuration.get(name), dict) and "space" in configuration[name]]
        if not spaces or any(space != "cosine" for space in spaces):
            raise RetrievalError("集合实际距离配置必须可确认为cosine")
        probe = self.collection.get(limit=1, include=["embeddings"])
        vectors = probe.get("embeddings")
        if vectors is None or len(vectors) != 1 or len(vectors[0]) != DIMENSION:
            raise RetrievalError("集合为空或实际向量维度不是1024")

    def _read_corpus(self):
        count = self.collection.count()
        if type(count) is not int or count <= 0:
            raise RetrievalError("教材集合为空或数量无效")
        self.corpus = {}
        for offset in range(0, count, 500):
            response = self.collection.get(offset=offset, limit=500, include=["documents", "metadatas"])
            ids, texts, metas = (response.get(k) for k in ("ids", "documents", "metadatas"))
            if not all(isinstance(v, list) for v in (ids, texts, metas)) or not len(ids) == len(texts) == len(metas) == min(500, count-offset):
                raise RetrievalError("语料分页响应不完整")
            for cid, text, meta in zip(ids, texts, metas):
                if (not isinstance(cid, str) or not cid or cid in self.corpus or
                        not isinstance(text, str) or not text.strip() or (meta is not None and not isinstance(meta, dict))):
                    raise RetrievalError("语料包含重复标识、空正文或无效元数据")
                self.corpus[cid] = dict(id=cid, content=text, metadata=meta or {})
        if len(self.corpus) != count or self.collection.count() != count:
            raise RetrievalError("加载期间教材集合数量发生变化")
        self.ids = sorted(self.corpus)

    def _embed(self, question):
        import requests
        body = dict(model=MODEL, input=[question], dimensions=DIMENSION, encoding_format="float")
        for attempt in range(3):
            try:
                with self.session.post(self.url, json=body, headers={"Authorization": f"Bearer {self._key}"},
                                       timeout=(10, 120), allow_redirects=False) as response:
                    if response.status_code == 200:
                        try:
                            payload = response.json()
                            rows = payload["data"]
                            if payload["model"] != MODEL or not isinstance(rows, list) or len(rows) != 1 or type(rows[0]["index"]) is not int or rows[0]["index"] != 0:
                                raise ValueError
                            vector = rows[0]["embedding"]
                            if not isinstance(vector, list) or len(vector) != DIMENSION or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector):
                                raise ValueError
                            norm = math.hypot(*vector)
                            if not math.isfinite(norm) or norm == 0:
                                raise ValueError
                            return [v / norm for v in vector]
                        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
                            raise RetrievalError("嵌入响应的JSON、模型、index或向量无效") from None
                    if response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise RetrievalError(f"嵌入服务HTTP {response.status_code}，请检查权限、额度与配置")
            except (requests.ConnectionError, requests.Timeout):
                pass
            except requests.RequestException:
                raise RetrievalError("嵌入请求失败，请检查连接配置") from None
            if attempt < 2:
                sleep(2 ** attempt)
        raise RetrievalError("嵌入服务连接失败、超时或暂不可用，已达3次尝试上限")

    def retrieve(self, question, top_k=None, keywords=None):
        if self.closed:
            raise RetrievalError("检索器已关闭，请重新初始化")
        if not isinstance(question, str) or not question.strip():
            raise RetrievalError("问题必须为非空字符串")
        c = self.config
        k = c.top_k if top_k is None else top_k
        if type(k) is not int or not 1 <= k <= 2*c.candidate_k:
            raise RetrievalError("top_k必须为1至两路候选预算之和的整数")
        if keywords is not None and (
            not isinstance(keywords, list) or not 1 <= len(keywords) <= 8
            or any(not isinstance(word, str) or not 0 < len(word.strip()) <= 50 for word in keywords)
        ):
            raise RetrievalError("BM25关键词必须为1至8个非空短字符串")
        bm25_tokens = list(dict.fromkeys(
            token for phrase in (keywords if keywords is not None else [question])
            for token in tokenize(phrase)
        ))
        if not bm25_tokens:
            raise RetrievalError("BM25关键词无法分词")
        start = perf_counter()
        vector = self._embed(question)
        embedded = perf_counter()
        try:
            response = self.collection.query(query_embeddings=[vector], n_results=min(c.candidate_k, len(self.ids)), include=["distances"])
            groups, distance_groups = response["ids"], response["distances"]
            if len(groups) != 1 or len(distance_groups) != 1:
                raise ValueError
            ids, distances = groups[0], distance_groups[0]
            if (not isinstance(ids, list) or len(ids) > c.candidate_k or len(ids) != len(distances)
                    or len(set(ids)) != len(ids) or any(i not in self.corpus for i in ids)
                    or any(isinstance(d, bool) or not math.isfinite(float(d)) for d in distances)):
                raise ValueError
            vector_rows = [dict(id=cid, vector_distance=float(d)) for cid, d in zip(ids, distances)]
            scores = self.bm25.get_scores(bm25_tokens)
            if len(scores) != len(self.ids):
                raise ValueError
            indexes = sorted((i for i,s in enumerate(scores) if math.isfinite(float(s)) and s > 0),
                             key=lambda i: (-float(scores[i]), self.ids[i]))[:c.candidate_k]
            bm25_rows = [dict(id=self.ids[i], bm25_score=float(scores[i])) for i in indexes]
            ranked = rrf_fuse(vector_rows, bm25_rows, c.rrf_k)[:k]
        except Exception:
            raise RetrievalError("向量/BM25召回失败或返回无效候选，请检查知识库是否变化") from None
        results = [dict(row, rank=rank, content=self.corpus[row["id"]]["content"],
                        metadata=dict(self.corpus[row["id"]]["metadata"])) for rank, row in enumerate(ranked, 1)]
        end = perf_counter()
        return dict(query=question, bm25_keywords=keywords, collection_name=self.collection.name, retrieved=results,
                    settings=dict(candidate_k=c.candidate_k, top_k=k, rrf_k=c.rrf_k,
                                  embedding_model=MODEL, embedding_dimension=DIMENSION),
                    timing_ms=dict(embedding=(embedded-start)*1000, ranking=(end-embedded)*1000, total=(end-start)*1000))

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立教材混合检索：Qwen + BM25 + RRF")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query")
    mode.add_argument("--interactive", action="store_true")
    parser.add_argument("--keywords", nargs="+", help="可选：独立用于 BM25 的改写关键词")
    connection = parser.add_mutually_exclusive_group()
    connection.add_argument("--db-path")
    connection.add_argument("--chroma-host")
    parser.add_argument("--collection", default="history_eval_72d537983128")
    parser.add_argument("--chroma-port", type=int, default=8000)
    parser.add_argument("--chroma-ssl", action="store_true")
    parser.add_argument("--tenant", default="default_tenant")
    parser.add_argument("--database", default="default_database")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args(argv)
    if args.interactive and args.keywords:
        parser.error("--keywords 仅能与 --query 一起使用")
    config = RetrievalConfig(**{k: v for k, v in vars(args).items() if k not in ("query", "interactive", "keywords")})
    try:
        if args.query is not None and not args.query.strip():
            raise RetrievalError("问题必须为非空字符串")
        with TextbookRetriever(config) as retriever:
            if args.query is not None:
                print(json.dumps(retriever.retrieve(args.query, keywords=args.keywords), ensure_ascii=False, indent=2))
            else:
                print("输入问题，空行退出。", file=sys.stderr)
                while True:
                    try:
                        question = input()
                    except EOFError:
                        break
                    if not question.strip():
                        break
                    print(json.dumps(retriever.retrieve(question), ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        return 130
    except RetrievalError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print("检索发生未预期错误，请核查配置和依赖版本", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
