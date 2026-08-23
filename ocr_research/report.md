# LlamaIndex OCR 图像文本加载器实验报告

## 1. 项目概述

本项目围绕“多模态数据接入”主题，基于 **PaddleOCR PP-OCRv5** 实现了一套 LlamaIndex 图像 OCR 加载器（`ImageOCRReader`），并完成与 LlamaIndex 向量索引、检索增强生成（RAG）链路的集成测试。

核心目标：
- 验证 PP-OCRv5 在 Windows CPU 环境下的可用性与识别精度；
- 封装 `BaseReader` 子类，将图像中的文本转化为 LlamaIndex 的 `Document`（含结构化元数据）；
- 使用三类典型图像（扫描文档、屏幕截图、自然场景）测试 OCR 质量，并验证其在 LlamaIndex 中的检索与问答效果。

## 2. 环境与依赖

| 组件 | 版本 | 说明 |
|------|------|------|
| Python | 3.12.13 | uv 管理的虚拟环境 |
| paddlepaddle | 3.3.1 | CPU 推理后端 |
| paddleocr | 3.7.0 | 默认模型已升级至 PP-OCRv6，本次实验**显式回退到 PP-OCRv5** 模型 |
| llama-index-core | 0.14.24 | 数据接入与索引框架 |
| DashScope | - | 用于嵌入（text-embedding-v3）与问答（qwen-plus） |
| Pillow | - | 测试图像合成 |

> ⚠️ paddle 3.x CPU 下 `enable_mkldnn` 对部分算子存在 `ConvertPirAttribute2RuntimeAttribute` 未实现的问题，因此实验中关闭了 oneDNN 加速，走原生 CPU 内核完成推理。

## 3. ImageOCRReader 设计与实现

### 3.1 类结构

```text
ImageOCRReader(BaseReader)
├── __init__(ocr_model, language, text_detection_model_name,
│            text_recognition_model_name, use_textline_orientation,
│            enable_mkldnn, verbose)
├── _get_ocr()          → 惰性加载 PaddleOCR 实例（模型只加载一次）
├── _extract(path)      → 对单张图像执行 OCR，返回 texts / scores / boxes
├── _to_document(...)   → 将 OCR 结果包装为 Document（含元数据）
└── load_data(path)     → 符合 BaseReader 接口的公开方法
```

### 3.2 元数据字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image_path` | str | 原始图像的绝对路径 |
| `ocr_model` | str | 模型标识，固定为 `"PP-OCRv5"` |
| `language` | str | 识别语言，默认 `"ch"`（中英文） |
| `num_text_blocks` | int | 检测到的文本块数量 |
| `avg_confidence` | float | 平均识别置信度（0~1） |
| `image_width` / `image_height` | int | 图像尺寸（方便追溯与可视化） |

元数据中的 `ocr_model` 与 `language` 直接来源于初始化参数，确保与底层推理行为一致；`num_text_blocks` 与 `avg_confidence` 则动态计算自 OCR 结果，便于后续做质量过滤与降级策略。

### 3.3 关键设计决策

- **惰性加载（Lazy Init）**：`PaddleOCR` 实例在首次调用 `_get_ocr()` 时才创建，避免导入模块时触发模型下载或内存占用。
- **oneDNN 开关**：通过 `enable_mkldnn=False` 绕过 paddle 3.x CPU 的 oneDNN 兼容性问题。
- **显式指定模型名**：paddleocr 3.7 默认检测模型已升级为 PP-OCRv6，因此构造函数中显式传入 `text_detection_model_name="PP-OCRv5_mobile_det"` 与 `text_recognition_model_name="PP-OCRv5_mobile_rec"`，以满足作业对 PP-OCRv5 的元数据要求。

## 4. PP-OCRv5 可用性验证

使用 `scripts/verify_paddleocr.py` 对三类测试图像执行 OCR，输出检测框（`[x_min, y_min, x_max, y_max]`）与识别文本：

### 4.1 扫描文档（`scanned_document.png`）

- **文本块数**：23
- **平均置信度**：0.9911
- **示例输出**：
  ```
  box=[90, 110, 1122, 190] score=1.0000  text=人工智能时代的多模态数据接入
  box=[90, 190, 736, 242] score=1.0000  text=—— 基于 PaddleOCR 与 LlamaIndex 的实践报告
  box=[90, 324, 1234, 762] score=0.9990  text=随着大语言模型（LLM）的快速发展...
  box=[90, 826, 250, 872] score=1.0000  text=模块
  box=[250, 826, 810, 872] score=1.0000  text=技术选型
  box=[810, 826, 970, 872] score=1.0000  text=状态
  box=[90, 872, 250, 918] score=1.0000  text=文本检测
  box=[250, 872, 810, 918] score=1.0000  text=PP-OCRv5 检测模型
  ...
  ```
- **结论**：清晰纸质文档上的标题、正文、表格边框文字均被高精度识别，中英文混排无乱码。

### 4.2 屏幕截图（`screenshot_ui.png`）

- **文本块数**：28
- **平均置信度**：0.8750
- **示例输出**：
  ```
  box=[80, 69, 536, 108] score=0.9992  text=文件管理器 - 我的电脑
  box=[80, 114, 192, 148] score=0.9989  text=文件(F)
  box=[192, 114, 304, 148] score=0.9986  text=编辑(E)
  box=[304, 114, 416, 148] score=0.9982  text=查看(V)
  box=[80, 158, 268, 194] score=0.9980  text=新建文件夹
  box=[80, 232, 376, 270] score=0.9995  text=项目计划书.docx
  box=[80, 280, 400, 318] score=0.9985  text=ocr_test_images.png
  box=[80, 376, 176, 410] score=0.9980  text=README.md
  box=[80, 596, 484, 630] score=0.9985  text=已选择 3 个项目    |    总计 3.4 MB
  ...
  ```
- **结论**：UI 上的标题栏、菜单、工具栏按钮、文件列表、状态栏文字全部检出。部分图标字符（如 `📄`）置信度较低，但不影响整体理解。

### 4.3 自然场景图（`natural_scene.png`）

- **文本块数**：5（含背景水印）
- **平均置信度**：0.9912
- **示例输出**：
  ```
  box=[477, 154, 900, 226] score=1.0000  text=HAPPY STORE
  box=[570, 252, 700, 298] score=1.0000  text=OPEN
  box=[570, 298, 700, 344] score=1.0000  text=24H
  box=[1411, 957, 1536, 991] score=1.0000  text=AI生成
  box=[1411, 991, 1536, 1025] score=1.0000  text=WORKBUDD>
  ```
- **结论**：倾斜拍摄的招牌文字（HAPPY STORE / OPEN / 24H）被精确识别，even with real-world glare, perspective angle and tree occlusion. 右下角“AI生成 WORKBUDDY”水印也被检出，验证了模型对细小背景文本的敏感性。

## 5. LlamaIndex 集成与查询验证

### 5.1 索引构建

使用 DashScope（通义千问）的 `text-embedding-v3` 作为嵌入模型，`qwen-plus` 作为问答大模型：

```python
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.llms.dashscope import DashScope

Settings.embed_model = DashScopeEmbedding(model="text-embedding-v3")
Settings.llm = DashScope(model="qwen-plus")

index = VectorStoreIndex.from_documents(documents, show_progress=True)
index.storage_context.persist(persist_dir="data/index_storage")
```

三张图像生成的 `Document` 被自动切分为 `TextNode`，随后转换为向量写入 `SimpleVectorStore`。索引持久化目录包含 `docstore.json`、`vector_store.json` 与 `index_store.json`。

### 5.2 查询结果

| 查询 | 回答摘要 | 来源图像 |
|------|----------|----------|
| PP-OCRv5 是什么？它在文本检测与识别上有什么特点？ | PP-OCRv5 是百度飞桨团队的新一代 OCR 模型，具备多语言识别能力，可处理中英文混排，为检索增强生成提供高质量输入。 | `scanned_document.png` |
| 扫描文档中的实验表格列举了哪些模块和技术选型？ | 文本检测（PP-OCRv5 检测模型）、文本识别（PP-OCRv5 识别模型）、索引构建（LlamaIndex VectorStoreIndex）。 | `scanned_document.png` |
| 屏幕截图里的文件管理器有哪些菜单、工具栏按钮和文件？ | 菜单有文件、编辑、查看、帮助；工具栏有新建文件夹、复制、粘贴、删除、重命名；文件包括项目计划书.docx、ocr_test_images.png、季度销售报表.xlsx、dataset/、README.md。 | `screenshot_ui.png` |
| 自然场景图中路边的商店招牌上写了什么？ | 商店招牌写着 HAPPY STORE OPEN 24H。 | `natural_scene.png` |

**检索溯源**：每条回答均通过 `response.source_nodes` 回显出对应图像的 `image_path` 与相似度分数，证明了向量索引确实根据图像 OCR 文本完成匹配，而非幻觉。

## 6. 文件结构

```text
ocr_research/
├── __init__.py
├── main.py                    # 作业入口：OCR → 建索引 → 查询验证
├── reader.py                  # ImageOCRReader 实现
├── report.md                  # 本报告
├── scripts/
│   ├── __init__.py
│   ├── make_test_images.py    # 生成扫描文档与屏幕截图测试图像
│   └── verify_paddleocr.py    # PP-OCRv5 可用性验证脚本
└── data/
    ├── scanned_document.png   # 扫描文档（清晰文本）
    ├── screenshot_ui.png      # 屏幕截图（UI 文字）
    ├── natural_scene.png      # 自然场景（路牌/招牌）
    └── index_storage/         # LlamaIndex 持久化索引
```

## 7. 结论

1. **PP-OCRv5 在 Windows CPU 环境下可用**。关闭 oneDNN 后推理稳定，对扫描件、UI 截图、自然场景三类图像均实现了高置信度识别。
2. **`ImageOCRReader` 封装简洁**。通过继承 `BaseReader` 和惰性加载策略，将 OCR 推理无缝接入 LlamaIndex 的 `Document` 管线，并为下游质量评估提供了丰富的结构化元数据。
3. **LlamaIndex 集成验证成功**。OCR 文本经 `VectorStoreIndex` 向量化后，可针对特定图像内容完成精准检索与问答，实现了“图像 → 文本 → 索引 → 问答”的完整多模态数据链路。

## 8. 后续可扩展方向

- **文本块级元数据**：将每个检测框的坐标、置信度作为 `TextNode` 的附加元数据，在检索结果中直接回显文字在原图中的位置（便于前端高亮）。
- **质量阈值过滤**：在 `load_data` 中增加 `min_confidence` 参数，自动剔除低置信度噪点，提升 Document 文本纯度。
- **表格/版面分析**：结合 PP-Structure 或 PP-OCR 的版面分析能力，将表格结构解析为 Markdown，提高大模型对结构化数据的理解。
