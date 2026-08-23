"""基于 PaddleOCR (PP-OCRv5) 的 LlamaIndex 图像 OCR 加载器。

将任意图像文件中的文字抽取出来，包装为 LlamaIndex Document，
从而把图像这一"多模态"数据接入到向量检索 / RAG 链路中。

典型用法::

    from ocr_research.reader import ImageOCRReader

    reader = ImageOCRReader()
    docs = reader.load_data("data/natural_scene.png")
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, override

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


@dataclass
class _OCRResult:
    """单张图像一次 OCR 推理的结构化结果（texts / scores / boxes 三者对齐）。"""

    texts: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    boxes: list[list[int]] = field(default_factory=list)


class ImageOCRReader(BaseReader):
    """使用 PaddleOCR (PP-OCRv5) 将图像转换为 Document。

    Document 元数据字段:
        image_path: 原始图像路径
        ocr_model: 使用的 OCR 模型名称（默认 "PP-OCRv5"）
        language: 识别语言（默认 "ch"，即中英文）
        num_text_blocks: 检测到的文本块数量
        avg_confidence: 平均识别置信度（0~1）
        image_width / image_height: 图像像素尺寸（附加信息）
    """

    ocr_model: str
    language: str
    text_detection_model_name: str
    text_recognition_model_name: str
    use_textline_orientation: bool
    enable_mkldnn: bool
    verbose: bool
    # paddleocr 未提供类型存根，推理器实例的类型边界无法精确表达，故用 Any
    _ocr: Any

    def __init__(
        self,
        ocr_model: str = "PP-OCRv5",
        language: str = "ch",
        text_detection_model_name: str = "PP-OCRv5_mobile_det",
        text_recognition_model_name: str = "PP-OCRv5_mobile_rec",
        use_textline_orientation: bool = True,
        enable_mkldnn: bool = False,
        verbose: bool = False,
    ) -> None:
        """初始化加载器。

        Args:
            ocr_model: 元数据中记录的 OCR 模型标识。
            language: PaddleOCR 语言参数（"ch" 表示中英文混排）。
            text_detection_model_name: PP-OCRv5 文本检测模型。
            text_recognition_model_name: PP-OCRv5 文本识别模型。
            use_textline_orientation: 是否启用单行文本方向分类（对自然场景中的
                倾斜/竖排文字有帮助）。
            enable_mkldnn: 是否启用 oneDNN 加速（paddle 3.x CPU 下存在算子
                兼容性问题，默认关闭）。
            verbose: 是否打印处理日志。
        """
        super().__init__()
        self.ocr_model = ocr_model
        self.language = language
        self.text_detection_model_name = text_detection_model_name
        self.text_recognition_model_name = text_recognition_model_name
        self.use_textline_orientation = use_textline_orientation
        self.enable_mkldnn = enable_mkldnn
        self.verbose = verbose
        self._ocr = None  # PaddleOCR 实例

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _get_ocr(self) -> Any:
        """惰性创建 PaddleOCR 实例，模型只加载一次。"""
        if self._ocr is None:
            from paddleocr import PaddleOCR

            if self.verbose:
                print(f"[ImageOCRReader] 加载 PaddleOCR 模型 ({self.ocr_model}) ...")
            common_kwargs = dict(
                use_doc_orientation_classify=False,  # 文档方向分类
                use_doc_unwarping=False,             # 文档扭曲矫正
                use_textline_orientation=self.use_textline_orientation,
                enable_mkldnn=self.enable_mkldnn,
            )
            if self.text_detection_model_name or self.text_recognition_model_name:
                # 显式指定模型时，lang 参数会被 PaddleOCR 忽略（模型本身已含语言能力）
                self._ocr = PaddleOCR(
                    text_detection_model_name=self.text_detection_model_name or None,
                    text_recognition_model_name=self.text_recognition_model_name or None,
                    **common_kwargs,
                )
            else:
                self._ocr = PaddleOCR(lang=self.language, **common_kwargs)
        return self._ocr

    def _extract(self, image_path: str) -> _OCRResult:
        """执行 OCR，返回 texts / scores / boxes 三个对齐列表。

        box 为 [x_min, y_min, x_max, y_max] 的整数包围盒。
        """
        ocr = self._get_ocr()
        payload = ocr.predict(image_path)[0].json["res"]

        texts = [str(t) for t in payload.get("rec_texts", [])]
        scores = [float(s) for s in payload.get("rec_scores", [])]

        boxes: list[list[int]] = []
        for poly in payload.get("dt_polys", []):
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            boxes.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])

        return _OCRResult(texts=texts, scores=scores, boxes=boxes)

    def _to_document(
        self, image_path: Path, extracted: _OCRResult, extra_info: dict[str, Any] | None = None
    ) -> Document:
        """把 OCR 结果组装成一个 Document（含元数据）。"""
        texts, scores = extracted.texts, extracted.scores

        try:
            from PIL import Image

            with Image.open(image_path) as img:
                width, height = img.size
        except Exception:
            width = height = -1

        metadata: dict[str, Any] = {
            "image_path": str(image_path.resolve()),
            "ocr_model": self.ocr_model,
            "language": self.language,
            "num_text_blocks": len(texts),
            "avg_confidence": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "image_width": width,
            "image_height": height,
        }
        if extra_info:
            metadata.update(extra_info)

        # 文本块按检测顺序以换行拼接；低置信度过滤由上层自行决定
        doc_text = "\n".join(texts) if texts else ""
        return Document(text=doc_text, metadata=metadata)

    # ------------------------------------------------------------------
    # BaseReader 接口
    # ------------------------------------------------------------------
    @override
    def load_data(
        self,
        file_path: str | Path,
        extra_info: dict[str, Any] | None = None,
    ) -> list[Document]:
        """读取一张图像，返回包含 OCR 文本的 Document 列表。

        Args:
            file_path: 图像文件的路径（str 或 Path 均可）。
            extra_info: 需要合并进 metadata 的额外字段。
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"图像文件不存在: {path}")

        if self.verbose:
            print(f"[ImageOCRReader] 正在 OCR: {path.name}")
        extracted = self._extract(str(path))
        return [self._to_document(path, extracted, extra_info)]
