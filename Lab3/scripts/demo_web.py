"""Build a standalone read-only HTML demo from *real* Role E results.

No web server, Streamlit installation, or network connection required.
"""
from __future__ import annotations
from html import escape
from pathlib import Path
from urllib.parse import quote
import os
import pandas as pd


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, na_rep="N/A", border=0, classes="data-table", escape=True)


def build_demo(comparison: pd.DataFrame, profiles: dict[str, pd.DataFrame],
               output_dir: str | Path, image_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = Path(image_dir)
    # Only file extensions that browsers normally render as still images.
    image_files = sorted(p for p in image_dir.glob("*") if p.is_file() and p.suffix.lower() in
                         {".jpg", ".jpeg", ".png", ".webp"}) if image_dir.is_dir() else []
    content = ["<h1>Lab 3 – Customer & Image Segmentation</h1>",
               "<p>Evaluation từ nhãn cụm thực tế của B/C. Các chỉ số không phải kết quả huấn luyện của E.</p>",
               "<h2>1. Model comparison</h2>", _table(comparison),
               "<p><strong>Lưu ý:</strong> DBSCAN silhouette không bao gồm các điểm nhiễu. "
               "Cần so sánh kèm coverage và số điểm noise.</p>"]
    for model, profile in profiles.items():
        content += [f"<h2>2. Customer profiles – {escape(model)}</h2>", _table(profile)]
        figure = output_dir / f"{model}_scatter.png"
        if figure.is_file():
            content += [f'<img src="{quote(figure.name)}" alt="Scatter plot {escape(model)}">']
    sil = output_dir / "silhouette_comparison.png"
    if sil.is_file():
        content += ["<h2>3. Silhouette scores</h2>",
                    f'<img src="{quote(sil.name)}" alt="Silhouette comparison">']
    content.append("<h2>4. Image segmentation – Role D</h2>")
    if image_files:
        # Relative paths for portable demo under Lab3/report/eval_result/.
        for img in image_files:
            relative = Path(os.path.relpath(img, start=output_dir))
            src = "/".join(quote(part) for part in relative.parts)
            content += [f"<h3>{escape(img.name)}</h3>",
                        f'<img src="{src}" alt="Image segmentation {escape(img.name)}">']
    else:
        content.append("<p>Chưa tìm thấy ảnh kết quả của người D trong Lab3/images/output/.</p>")
    html_doc = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>Lab3 – Final demo</title><style>
body{font-family:system-ui,Arial,sans-serif;max-width:1100px;margin:35px auto;padding:0 22px;color:#253047;line-height:1.55}
h1{font-size:28px}h2{margin-top:38px;border-bottom:1px solid #ddd;padding-bottom:8px}
.data-table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow:auto}
th,td{padding:9px 12px;border:1px solid #ddd;text-align:left}th{background:#eff3f9}
img{max-width:800px;width:100%;height:auto;border:1px solid #eee;border-radius:8px;margin:12px 0}
</style></head><body>""" + "\n".join(content) + "</body></html>"
    dest = output_dir / "demo.html"
    dest.write_text(html_doc, encoding="utf-8")
    return dest
