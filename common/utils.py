"""Hàm dùng chung cho cả 2 project."""
import random
from pathlib import Path

import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = SEED) -> None:
    """Cố định ngẫu nhiên để kết quả tái lập được."""
    random.seed(seed)
    np.random.seed(seed)


def save_fig(fig, path) -> None:
    """Lưu hình, tự tạo thư mục nếu chưa có."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
