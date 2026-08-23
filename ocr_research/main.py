"""作业入口：基于 PaddleOCR 的 LlamaIndex 多模态图像数据接入。

流程：
    1. 使用 ImageOCRReader（PP-OCRv5）把三类测试图像转换为 Document；
    2. 使用 DashScope(通义) 嵌入模型构建 VectorStoreIndex；
    3. 对索引进行简单查询验证（检索 + 大模型回答）。

运行方式（在 ocr_research 的父目录下执行）：
    python -m ocr_research.main
或直接：
    python main.py
"""

import os
import sys
from pathlib import Path

# ---- 路径引导：支持在包内直接 `python main.py` 运行 ----
_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR.parent))

from llama_index.core import Settings, VectorStoreIndex  # noqa: E402

from ocr_research.reader import ImageOCRReader  # noqa: E402

DATA_DIR = _PKG_DIR / "data"
INDEX_DIR = _PKG_DIR / "data" / "index_storage"

# 三类测试图像：扫描文档 / 屏幕截图 / 自然场景
TEST_IMAGES = [
    DATA_DIR / "scanned_document.png",
    DATA_DIR / "screenshot_ui.png",
    DATA_DIR / "natural_scene.png",
]

# 覆盖三类数据源的查询
QUERIES = [
    "PP-OCRv5 是什么？它在文本检测与识别上有什么特点？",
    "扫描文档中的实验表格列举了哪些模块和技术选型？",
    "屏幕截图里的文件管理器有哪些菜单、工具栏按钮和文件？",
    "自然场景图中路边的商店招牌上写了什么？",
]


def build_settings() -> None:
    """配置 LlamaIndex 的嵌入模型与大模型（DashScope / 通义千问）。"""
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DASHSCOPE_API_KEY")

    from llama_index.embeddings.dashscope import DashScopeEmbedding
    from llama_index.llms.dashscope import DashScope

    Settings.embed_model = DashScopeEmbedding(
        model="text-embedding-v3", dimension=1024, api_key=api_key
    )
    Settings.llm = DashScope(model="qwen-plus", api_key=api_key)


def step1_ocr_load() -> list:
    """使用 ImageOCRReader 将测试图像转换为 Document 列表。"""
    reader = ImageOCRReader(verbose=True)
    documents = []
    for img in TEST_IMAGES:
        if not img.is_file():
            print(f"[warn] 测试图像缺失，请先运行 "
                  f"python -m ocr_research.scripts.make_test_images: {img.name}")
            continue
        documents.extend(reader.load_data(img))

    print("\n" + "=" * 90)
    print("Step 1  图像 -> Document（ImageOCRReader / PP-OCRv5）")
    print("=" * 90)
    for doc in documents:
        meta = doc.metadata
        print(f"\n[doc] {meta['image_path']}")
        print(f"      ocr_model={meta['ocr_model']}  language={meta['language']}  "
              f"blocks={meta['num_text_blocks']}  avg_conf={meta['avg_confidence']}")
        preview = doc.text.replace("\n", " | ")
        print(f"      text: {preview[:120]}{'...' if len(preview) > 120 else ''}")
    return documents


def step2_build_index(documents: list) -> VectorStoreIndex:
    """将 Document 送入 LlamaIndex 构建向量索引。"""
    print("\n" + "=" * 90)
    print("Step 2  构建 LlamaIndex VectorStoreIndex")
    print("=" * 90)
    build_settings()
    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    index.storage_context.persist(persist_dir=str(INDEX_DIR))
    print(f"[ok] 索引已构建并持久化到 {INDEX_DIR}")
    return index


def step3_query(index: VectorStoreIndex) -> None:
    """对索引进行查询验证（检索 + 大模型回答）。"""
    print("\n" + "=" * 90)
    print("Step 3  查询验证")
    print("=" * 90)
    query_engine = index.as_query_engine(similarity_top_k=2)

    for q in QUERIES:
        print(f"\n[查询] {q}")
        response = query_engine.query(q)
        print(f"[回答] {response}")
        print("[来源]")
        for node in response.source_nodes:
            meta = node.node.metadata
            score = node.score if node.score is not None else -1
            print(f"  - {meta['image_path']} (score={score:.4f}, blocks={meta['num_text_blocks']})")


def main() -> None:
    documents = step1_ocr_load()
    if not documents:
        print("没有可加载的 Document，流程中止。")
        return
    index = step2_build_index(documents)
    step3_query(index)


if __name__ == "__main__":
    main()
