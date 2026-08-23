"""生成用于 OCR 测试的合成图像。

生成两类图像：
  1. 扫描文档（清晰文本，含中英文、标题与段落）
  2. 屏幕截图（UI 界面文字：标题栏、菜单、按钮、文件列表）

自然场景图由 AI 图像生成（见 data/natural_scene.png），不在本脚本中合成。

用法：
    python -m ocr_research.scripts.make_test_images
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

FONT_DIR = Path(r"C:\Windows\Fonts")


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """从 Windows 字体目录加载 TrueType 字体。"""
    return ImageFont.truetype(str(FONT_DIR / name), size)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    """按像素宽度对中文/英文文本做简单换行。"""
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) <= max_width:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def make_scanned_document(path: Path) -> None:
    """类 A4 扫描件：标题、作者、多段正文（中英混排）、一个表格。"""
    W, H = 1240, 1754  # 近似 A4 @150dpi
    img = Image.new("RGB", (W, H), (250, 248, 243))  # 略带纸色
    draw = ImageDraw.Draw(img)

    title_font = _font("msyhbd.ttc", 44)
    sub_font = _font("msyh.ttc", 22)
    body_font = _font("msyh.ttc", 26)
    table_font = _font("msyh.ttc", 22)

    margin = 90
    y = 110
    x = margin

    # 标题
    draw.text((x, y), "人工智能时代的多模态数据接入", font=title_font, fill=(20, 20, 20))
    y += 80
    draw.text((x, y), "—— 基于 PaddleOCR 与 LlamaIndex 的实践报告", font=sub_font, fill=(90, 90, 90))
    y += 70
    draw.line([(x, y), (W - margin, y)], fill=(180, 180, 180), width=2)
    y += 60

    paragraphs = [
        "随着大语言模型（LLM）的快速发展，如何把现实世界的图像、文档等非结构化数据",
        "高效地接入智能检索系统，成为多模态应用落地中的关键问题。本实验以光学字符识别",
        "（OCR）为切入点，探索将图像中的文字信息抽取出来，并送入向量索引的完整链路。",
        "",
        "PP-OCRv5 是百度飞桨团队推出的新一代 OCR 模型，在文本检测与识别两个环节都取得了",
        "显著的精度提升。其内置的多语言识别能力（Multi-language）可以同时处理中英文混排",
        "场景，为后续的检索增强生成（RAG）提供了高质量的文字输入。",
        "",
        "LlamaIndex 提供了统一的数据接入抽象（BaseReader），任何数据源只需要实现",
        "load_data 方法，即可与检索、问答等上层能力无缝衔接，这正是本实验设计",
        "ImageOCRReader 的出发点。",
    ]
    for para in paragraphs:
        if not para:
            y += 30
            continue
        for line in _wrap_text(draw, para, body_font, W - 2 * margin):
            draw.text((x, y), line, font=body_font, fill=(35, 35, 35))
            y += 46
        y += 20

    # 表格
    y += 30
    table_head = ["模块", "技术选型", "状态"]
    rows = [
        ["文本检测", "PP-OCRv5 检测模型", "已完成"],
        ["文本识别", "PP-OCRv5 识别模型", "已完成"],
        ["索引构建", "LlamaIndex VectorStoreIndex", "待验证"],
    ]
    col_widths = [160, 560, 160]
    table_x, table_w = x, sum(col_widths)
    # 表头
    cx = table_x
    for i, w in enumerate(col_widths):
        draw.rectangle([cx, y, cx + w, y + 46], fill=(225, 230, 235))
        draw.text((cx + 12, y + 9), table_head[i], font=table_font, fill=(20, 20, 20))
        cx += w
    y += 46
    for row in rows:
        cx = table_x
        for i, w in enumerate(col_widths):
            draw.rectangle([cx, y, cx + w, y + 46], outline=(190, 195, 200))
            draw.text((cx + 12, y + 9), row[i], font=table_font, fill=(40, 40, 40))
            cx += w
        y += 46
    draw.rectangle([table_x, y - len(rows) * 46, table_x + table_w, y], outline=(190, 195, 200), width=2)

    img.save(path)
    print(f"[ok] 扫描文档 -> {path}")


def make_screenshot_ui(path: Path) -> None:
    """模拟桌面软件截图：窗口标题栏、菜单栏、工具栏、文件列表、状态栏。"""
    W, H = 1100, 720
    img = Image.new("RGB", (W, H), (240, 242, 245))  # 桌面背景
    draw = ImageDraw.Draw(img)

    win_x, win_y, win_w, win_h = 60, 60, 980, 580

    # 窗口阴影
    draw.rectangle([win_x + 8, win_y + 8, win_x + win_w + 8, win_y + win_h + 8], fill=(200, 200, 200))
    # 窗口主体
    draw.rectangle([win_x, win_y, win_x + win_w, win_y + win_h], fill=(255, 255, 255), outline=(210, 210, 210))

    title_font = _font("msyh.ttc", 26)
    menu_font = _font("msyh.ttc", 20)
    tool_font = _font("msyh.ttc", 20)
    list_font = _font("msyh.ttc", 22)
    small_font = _font("msyh.ttc", 18)

    # 标题栏
    draw.rectangle([win_x, win_y, win_x + win_w, win_y + 48], fill=(46, 108, 196))
    draw.text((win_x + 20, win_y + 9), "文件管理器 - 我的电脑", font=title_font, fill=(255, 255, 255))
    draw.text((win_x + win_w - 120, win_y + 10), "—  □  ×", font=title_font, fill=(255, 255, 255))

    # 菜单栏
    my = win_y + 48
    draw.rectangle([win_x, my, win_x + win_w, my + 40], fill=(248, 249, 251), outline=(230, 230, 230))
    menus = ["文件(F)", "编辑(E)", "查看(V)", "工具(T)", "帮助(H)"]
    mx = win_x + 16
    for m in menus:
        draw.text((mx, my + 6), m, font=menu_font, fill=(30, 30, 30))
        mx += draw.textlength(m, font=menu_font) + 40

    # 工具栏
    ty = my + 40
    draw.rectangle([win_x, ty, win_x + win_w, ty + 52], fill=(255, 255, 255), outline=(235, 235, 235))
    tools = ["新建文件夹", "复制", "粘贴", "删除", "重命名"]
    tx = win_x + 16
    for t in tools:
        tw = draw.textlength(t, font=tool_font) + 36
        draw.rounded_rectangle([tx, ty + 8, tx + tw, ty + 44], radius=6, fill=(237, 241, 247))
        draw.text((tx + 14, ty + 11), t, font=tool_font, fill=(30, 60, 120))
        tx += tw + 14

    # 路径栏
    py = ty + 52
    draw.rectangle([win_x, py, win_x + win_w, py + 42], fill=(255, 255, 255), outline=(230, 230, 230))
    draw.rounded_rectangle([win_x + 16, py + 6, win_x + 420, py + 36], radius=5, outline=(180, 185, 190))
    draw.text((win_x + 26, py + 8), "C:\\Users\\Public\\Documents", font=small_font, fill=(60, 60, 60))

    # 文件列表
    ly = py + 42
    draw.rectangle([win_x, ly, win_x + win_w, win_y + win_h - 44], fill=(255, 255, 255))
    files = [
        ("📄  项目计划书.docx", "2026-08-20 09:30  124 KB"),
        ("📷  ocr_test_images.png", "2026-08-21 14:12   3.2 MB"),
        ("📊  季度销售报表.xlsx", "2026-08-22 10:05   86 KB"),
        ("📁  dataset/", "2026-08-23 08:00     -"),
        ("📄  README.md", "2026-08-23 08:15    2 KB"),
    ]
    fy = ly + 12
    for name, meta in files:
        draw.text((win_x + 24, fy), name, font=list_font, fill=(40, 40, 40))
        draw.text((win_x + 620, fy), meta, font=small_font, fill=(120, 120, 120))
        fy += 48
        if fy > win_y + win_h - 60:
            break

    # 状态栏
    sy = win_y + win_h - 44
    draw.rectangle([win_x, sy, win_x + win_w, win_y + win_h], fill=(248, 249, 251), outline=(230, 230, 230))
    draw.text((win_x + 16, sy + 10), "已选择 3 个项目    |    总计 3.4 MB", font=small_font, fill=(90, 90, 90))

    img.save(path)
    print(f"[ok] 屏幕截图 -> {path}")


def main() -> None:
    make_scanned_document(DATA_DIR / "scanned_document.png")
    make_screenshot_ui(DATA_DIR / "screenshot_ui.png")


if __name__ == "__main__":
    main()
