"""验证 PaddleOCR (PP-OCRv5) 在本机可用：输出文本检测框与识别文本。

用法：
    python -m ocr_research.scripts.verify_paddleocr [image_path ...]
默认对 data/ 下的三张测试图像执行 OCR。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# 默认测试图像：扫描文档 / 屏幕截图 / 自然场景
DEFAULT_IMAGES = [
    DATA_DIR / "scanned_document.png",
    DATA_DIR / "screenshot_ui.png",
    DATA_DIR / "natural_scene.png",
]


def build_ocr():
    """构建 PaddleOCR 推理器（PP-OCRv5，中文 + 英文）。

    返回单例对象以便复用（模型只加载一次）。
    """
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        # 显式指定 PP-OCRv5 模型（paddleocr>=3.2 默认模型可能已是更新的版本，
        # 为满足本作业"ocr_model: PP-OCRv5"的元数据要求，这里固定模型名）
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,  # 文档方向分类
        use_doc_unwarping=False,             # 文档扭曲矫正
        use_textline_orientation=True,       # 单行文本方向分类（应对自然场景中的横竖排）
        lang="ch",                           # 中英文
        # paddle 3.x CPU 下 oneDNN 对部分算子存在
        # ConvertPirAttribute2RuntimeAttribute 未实现问题，先关闭走原生内核
        enable_mkldnn=False,
    )
    return ocr


def run_ocr(ocr, image_path: Path) -> dict:
    """对单张图像执行 OCR，返回结构化结果。"""
    result = ocr.predict(str(image_path))[0]
    payload = result.json["res"]

    boxes = []
    texts = []
    scores = []

    # PP-OCRv5 检测框为多边形 dt_polys；此处统一转成 (x_min, y_min, x_max, y_max)
    for poly, text, score in zip(
        payload.get("dt_polys", []),
        payload.get("rec_texts", []),
        payload.get("rec_scores", []),
    ):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        boxes.append([round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))])
        texts.append(text)
        scores.append(round(float(score), 4))

    return {"image": image_path, "boxes": boxes, "texts": texts, "scores": scores}


def main() -> None:
    images = [Path(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_IMAGES
    for img in images:
        if not img.exists():
            print(f"[skip] 文件不存在: {img}")
            images.remove(img)
    if not images:
        print("没有可用的图像输入。")
        return

    ocr = build_ocr()
    print("=" * 90)
    print("PaddleOCR 可用性验证（PP-OCRv5, lang=ch）")
    print("=" * 90)

    for img in images:
        print(f"\n[图像] {img.name}  ({img.stat().st_size // 1024} KB)")
        print("-" * 90)
        res = run_ocr(ocr, img)
        n = len(res["texts"])
        avg = sum(res["scores"]) / n if n else 0.0
        for i, (box, text, score) in enumerate(
            zip(res["boxes"], res["texts"], res["scores"])
        ):
            print(f"  [{i:>2}] box={box} score={score:.4f}  text={text}")
        print(f"  -> 检测到 {n} 个文本块，平均置信度 {avg:.4f}")


if __name__ == "__main__":
    main()
