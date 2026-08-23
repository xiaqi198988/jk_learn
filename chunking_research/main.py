"""作业一：探索 LlamaIndex 中的句子切片检索及其参数影响分析。

流程：
    1. 从 data/ 读取 3 篇长文档；
    2. 用多种 NodeParser（句子切片 / Token 切片 / 句子窗口切片）将文档切分；
    3. 对每类切片构建 VectorStoreIndex，并用同一组问题做检索 + 生成；
    4. 从「检索命中、回答质量、上下文冗余」三个维度对比评估；
    5. 结果打印到控制台，供 report.md 引用。

运行方式（在项目根目录 week03-homework 下）：
    D:\\env_soft\\anaconda\\envs\\jk_03_01\\python.exe -m chunking_research.main
"""

import os
import re
from pathlib import Path

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import (
    MarkdownNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
    TokenTextSplitter,
)
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels
from llama_index.llms.openai_like import OpenAILike

PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = PKG_DIR / "data"

# 中文分句：按中文句末标点切分（nltk 默认分词器对中文无效）
_CHINESE_SENT_RE = re.compile(r"(?<=[。！？；])\s*")


def chinese_sentence_splitter(text: str) -> list:
    return [s.strip() for s in _CHINESE_SENT_RE.split(text) if s.strip()]


# ---------------------------------------------------------------------------
# 实验配置
# ---------------------------------------------------------------------------
SIMILARITY_TOP_K = 5

# 每篇文档 1 个问题；ground_truth_keywords 用于评估「检索到的上下文是否包含答案」
QUESTIONS = [
    {
        "question": "量子纠缠是什么？它在量子计算中有什么作用？",
        "keywords": ["纠缠", "幽灵", "叠加", "测量"],
        "doc": "quantum_computing.md",
    },
    {
        "question": "根据 IPCC 第六次评估报告，全球温度上升了多少？二氧化碳浓度达到多少？",
        "keywords": ["1.1", "420", "IPCC"],
        "doc": "climate_change.md",
    },
    {
        "question": "什么是检索增强生成（RAG）？它有什么作用？",
        "keywords": ["RAG", "检索增强生成", "知识库", "向量数据库"],
        "doc": "ai_industry.md",
    },
]

# 切片配置：每个配置是一个 (名称, 构建 splitter 的可调用对象)
SPLITTER_CONFIGS = [
    # ---- 句子切片：chunk_size / chunk_overlap 两个参数 ----
    ("Sentence cs=128 ov=0", lambda: SentenceSplitter(chunk_size=128, chunk_overlap=0)),
    ("Sentence cs=128 ov=50", lambda: SentenceSplitter(chunk_size=128, chunk_overlap=50)),
    ("Sentence cs=256 ov=0", lambda: SentenceSplitter(chunk_size=256, chunk_overlap=0)),
    ("Sentence cs=256 ov=50", lambda: SentenceSplitter(chunk_size=256, chunk_overlap=50)),
    ("Sentence cs=512 ov=50", lambda: SentenceSplitter(chunk_size=512, chunk_overlap=50)),
    ("Sentence cs=512 ov=200", lambda: SentenceSplitter(chunk_size=512, chunk_overlap=200)),
    # ---- Token 切片 ----
    ("Token cs=64 ov=8", lambda: TokenTextSplitter(chunk_size=64, chunk_overlap=8, separator="\n")),
    ("Token cs=128 ov=16", lambda: TokenTextSplitter(chunk_size=128, chunk_overlap=16, separator="\n")),
    ("Token cs=256 ov=32", lambda: TokenTextSplitter(chunk_size=256, chunk_overlap=32, separator="\n")),
    # ---- 句子窗口切片：window_size 参数（使用中文分句器） ----
    ("SentenceWindow ws=1", lambda: SentenceWindowNodeParser.from_defaults(
        sentence_splitter=chinese_sentence_splitter,
        window_size=1,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )),
    ("SentenceWindow ws=3", lambda: SentenceWindowNodeParser.from_defaults(
        sentence_splitter=chinese_sentence_splitter,
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )),
    ("SentenceWindow ws=5", lambda: SentenceWindowNodeParser.from_defaults(
        sentence_splitter=chinese_sentence_splitter,
        window_size=5,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )),
    # ---- Markdown 切片（按标题层级） ----
    ("Markdown", lambda: MarkdownNodeParser()),
]


def build_settings() -> None:
    """配置 qwen 系列大模型与 DashScope 嵌入模型（兼容 OpenAI 接口）。"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DASHSCOPE_API_KEY")
    Settings.llm = OpenAILike(
        model="qwen-plus",
        api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=api_key,
        is_chat_model=True,
    )
    Settings.embed_model = DashScopeEmbedding(
        model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3,
        embed_batch_size=6,
        embed_input_length=8192,
    )


def load_documents() -> list:
    """从 data/ 加载 3 篇长文档。"""
    docs = SimpleDirectoryReader(input_dir=str(DATA_DIR), recursive=True).load_data()
    print(f"[load] 共加载 {len(docs)} 篇文档")
    for d in docs:
        print(f"       - {d.metadata.get('file_name')}: {len(d.text)} 字符")
    return docs


def evaluate_splitter(splitter, documents: list, name: str) -> dict:
    """对某一切片配置构建索引、执行查询并返回评估指标。

    返回:
        {
            "name": 配置名,
            "num_nodes": 节点数,
            "avg_node_chars": 平均节点字符数,
            "retrieval_hit": 检索命中率(0~1),
            "answer_quality": 生成质量平均分(1~5),
            "context_redundancy": 检索上下文平均字符数(冗余度代理指标),
        }
    """
    nodes = splitter.get_nodes_from_documents(documents)
    num_nodes = len(nodes)
    avg_node_chars = sum(len(n.text) for n in nodes) / max(num_nodes, 1)
    print(f"\n[build] {name}: {num_nodes} 个节点, 平均 {avg_node_chars:.0f} 字符/节点")

    index = VectorStoreIndex(nodes, show_progress=False)

    # 句子窗口切片需要特殊的后处理器；其余配置直接构建查询引擎
    if isinstance(splitter, SentenceWindowNodeParser):
        query_engine = index.as_query_engine(
            similarity_top_k=SIMILARITY_TOP_K,
            node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key="window")],
        )
    else:
        query_engine = index.as_query_engine(similarity_top_k=SIMILARITY_TOP_K)

    hits, total = 0, 0
    quality_scores, redundancy_chars = [], []
    for item in QUESTIONS:
        total += 1
        resp = query_engine.query(item["question"])
        resp_text = str(resp)
        # 1) 检索到的上下文是否包含答案（关键词命中即视为包含）
        context = "\n".join(n.node.get_content() for n in resp.source_nodes)
        hit = any(kw in context for kw in item["keywords"])
        hits += int(hit)
        # 2) 上下文冗余度代理指标：检索到的 top-k 节点总字符数
        redundancy_chars.append(len(context))
        # 3) 生成质量：让 LLM 基于关键词给回答打分 1~5
        quality_scores.append(_score_answer(item, resp_text))
        print(f"     [Q] {item['question'][:40]}...  hit={hit}  "
              f"redundancy={len(context)} chars")

    return {
        "name": name,
        "num_nodes": num_nodes,
        "avg_node_chars": round(avg_node_chars, 1),
        "retrieval_hit": round(hits / total, 2),
        "answer_quality": round(sum(quality_scores) / len(quality_scores), 2),
        "context_redundancy": round(sum(redundancy_chars) / len(redundancy_chars), 0),
    }


def _score_answer(item: dict, answer: str) -> int:
    """让 qwen 根据 ground_truth 关键词对回答的准确性与完整性打分(1~5)。"""
    prompt = (
        "你是严格的评测员。给定问题与参考答案要点，以及 AI 的回答，"
        "请给回答的【准确性与完整性】打分(1~5 整数)。只输出数字。\n"
        f"问题：{item['question']}\n"
        f"参考答案要点：{'；'.join(item['keywords'])}\n"
        f"AI 回答：{answer[:800]}\n"
        "分数："
    )
    try:
        raw = Settings.llm.complete(prompt).text.strip()
        score = int("".join(ch for ch in raw if ch.isdigit())[:1] or 3)
        return max(1, min(5, score))
    except Exception as e:  # noqa: BLE001
        print(f"     [warn] 打分失败: {e}")
        return 3


def main() -> None:
    build_settings()
    documents = load_documents()

    results = []
    for name, factory in SPLITTER_CONFIGS:
        try:
            results.append(evaluate_splitter(factory(), documents, name))
        except Exception as e:  # noqa: BLE001
            print(f"[error] {name} 实验失败: {e}")

    # 汇总输出
    print("\n" + "=" * 100)
    print("实验结果汇总")
    print("=" * 100)
    header = f"{'配置':<24}{'节点数':>6}{'平均节点字符':>10}{'检索命中':>8}{'回答质量':>8}{'上下文冗余(字符)':>16}"
    print(header)
    print("-" * len(header))
    for r in sorted(results, key=lambda x: -x["answer_quality"]):
        print(
            f"{r['name']:<24}{r['num_nodes']:>6}{r['avg_node_chars']:>10.0f}"
            f"{r['retrieval_hit']:>8}{r['answer_quality']:>8}{r['context_redundancy']:>16.0f}"
        )


if __name__ == "__main__":
    main()
