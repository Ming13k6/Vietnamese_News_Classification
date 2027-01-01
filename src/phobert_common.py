"""Đường dẫn và tiền xử lý dùng chung cho PhoBERT."""
from pathlib import Path
import os
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "phobert"
MODEL = ROOT / "models" / "phobert"
RESULTS = ROOT / "results" / "phobert"
VNCORE = Path(os.environ.get("VNCORE_DIR", ROOT / "models" / "vncorenlp")).resolve()
LOCAL_BASE = ROOT / "work" / "phobert_base"
MODEL_NAME = str(LOCAL_BASE) if (LOCAL_BASE / "config.json").exists() else "vinai/phobert-base"
MAX_LENGTH = 256
_segmenter = None


def normalize_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()


def segment_vietnamese(text):
    """Tách từ một lần bằng RDRSegmenter. Cần Java và model cục bộ."""
    global _segmenter
    text = normalize_text(text)
    if not text:
        return ""
    if _segmenter is None:
        import py_vncorenlp
        if not (VNCORE / "VnCoreNLP-1.2.jar").exists():
            raise RuntimeError("Thiếu VnCoreNLP. Xem hướng dẫn cài đặt trong README.")
        _segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORE))
    sentences = _segmenter.word_segment(text)
    return " ".join(sentences).strip()

