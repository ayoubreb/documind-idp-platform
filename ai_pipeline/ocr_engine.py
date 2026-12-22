"""Étape 2 du pipeline IA : Interface OCREngine duale (PaddleOCR PP-OCRv4 & Tesseract)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ai_pipeline.preprocessing import (
    extract_embedded_pdf_blocks,
    extract_embedded_pdf_text,
)


@dataclass
class OCRBlock:
    """Bloc de texte spatialisé (x_min, y_min, x_max, y_max) avec confiance token et bbox normalisée [0, 1]."""

    bbox: tuple[float, float, float, float]
    text: str
    confidence: float
    page: int = 0
    norm_bbox: Optional[tuple[float, float, float, float]] = None


@dataclass
class OCRResult:
    """Résultat agrégé d'extraction OCR trié topologiquement."""

    full_text: str
    blocks: list[OCRBlock] = field(default_factory=list)
    mean_confidence: float = 0.0
    engine_name: str = "unknown"


def sort_blocks_topologically(
    blocks: list[OCRBlock], y_tolerance: float = 14.0
) -> list[OCRBlock]:
    """Trie les blocs OCR dans l'ordre de lecture (ligne par ligne avec tolérance verticale Δy)."""
    if not blocks:
        return []

    by_y = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
    lines: list[list[OCRBlock]] = []
    current_line: list[OCRBlock] = [by_y[0]]
    current_y = by_y[0].bbox[1]

    for blk in by_y[1:]:
        if abs(blk.bbox[1] - current_y) <= y_tolerance:
            current_line.append(blk)
        else:
            lines.append(sorted(current_line, key=lambda b: b.bbox[0]))
            current_line = [blk]
            current_y = blk.bbox[1]

    lines.append(sorted(current_line, key=lambda b: b.bbox[0]))
    return [blk for line in lines for blk in line]


def assemble_lines_from_blocks(
    blocks: list[OCRBlock], y_tolerance: float = 14.0
) -> str:
    """Reconstitue le texte structuré ligne par ligne à partir des blocs triés."""
    if not blocks:
        return ""
    sorted_blocks = sort_blocks_topologically(blocks, y_tolerance=y_tolerance)
    lines: list[str] = []
    line_tokens: list[str] = [sorted_blocks[0].text]
    ref_y = sorted_blocks[0].bbox[1]

    for blk in sorted_blocks[1:]:
        if abs(blk.bbox[1] - ref_y) <= y_tolerance:
            line_tokens.append(blk.text)
        else:
            lines.append(" ".join(line_tokens))
            line_tokens = [blk.text]
            ref_y = blk.bbox[1]
    lines.append(" ".join(line_tokens))
    return "\n".join(lines).strip()


class OCREngine(ABC):
    """Contrat abstrait commun aux moteurs OCR principal et baseline."""

    engine_name: str = "abstract"

    @abstractmethod
    def extract(
        self, images: list[np.ndarray], file_path: Optional[str | Path] = None
    ) -> OCRResult:
        """Extrait le texte, les boîtes englobantes et la confiance moyenne S_OCR dans [0, 1]."""


class TesseractWrapper(OCREngine):
    """Implémentation Tesseract (--oem 3 --psm 6) avec repli PyMuPDF natif hors conteneur."""

    engine_name = "tesseract"

    def __init__(self, lang: str = "fra+eng", config: str = "--oem 3 --psm 6") -> None:
        self.lang = lang
        self.config = config

    def _run_pytesseract_on_page(
        self, img: np.ndarray, y_offset: float, page_idx: int = 0
    ) -> list[OCRBlock]:
        import pytesseract
        from pytesseract import Output

        try:
            data = pytesseract.image_to_data(
                img, lang=self.lang, config=self.config, output_type=Output.DICT
            )
        except pytesseract.TesseractError:
            data = pytesseract.image_to_data(
                img, lang="eng", config=self.config, output_type=Output.DICT
            )

        img_h = max(1.0, float(img.shape[0]))
        img_w = max(1.0, float(img.shape[1]))
        blocks: list[OCRBlock] = []
        n_boxes = len(data.get("text", []))
        for i in range(n_boxes):
            txt = (data["text"][i] or "").strip()
            conf_raw = float(data["conf"][i])
            if not txt or conf_raw < 0:
                continue
            x = float(data["left"][i])
            y_local = float(data["top"][i])
            y = y_local + y_offset
            w = float(data["width"][i])
            h = float(data["height"][i])
            conf = max(0.0, min(1.0, conf_raw / 100.0))
            norm_bbox = (
                round(max(0.0, min(1.0, x / img_w)), 4),
                round(max(0.0, min(1.0, y_local / img_h)), 4),
                round(max(0.0, min(1.0, (x + w) / img_w)), 4),
                round(max(0.0, min(1.0, (y_local + h) / img_h)), 4),
            )
            blocks.append(
                OCRBlock(
                    bbox=(x, y, x + w, y + h),
                    text=txt,
                    confidence=conf,
                    page=page_idx,
                    norm_bbox=norm_bbox,
                )
            )
        return blocks

    def extract(
        self, images: list[np.ndarray], file_path: Optional[str | Path] = None
    ) -> OCRResult:
        all_blocks: list[OCRBlock] = []
        y_offset = 0.0

        try:
            for page_idx, img in enumerate(images):
                page_blocks = self._run_pytesseract_on_page(
                    img, y_offset=y_offset, page_idx=page_idx
                )
                all_blocks.extend(page_blocks)
                y_offset += float(img.shape[0]) + 100.0
        except Exception:
            # Repli propre sur les blocs vectoriels PyMuPDF (avec vraies bbox normalisées) hors conteneur
            if file_path is not None:
                pdf_blocks = extract_embedded_pdf_blocks(file_path)
                if pdf_blocks:
                    fallback_blocks = [
                        OCRBlock(
                            bbox=abs_bbox,
                            text=ln_txt,
                            confidence=0.96,
                            page=p_idx,
                            norm_bbox=n_bbox,
                        )
                        for p_idx, abs_bbox, n_bbox, ln_txt in pdf_blocks
                    ]
                    full_txt = "\n".join(b.text for b in fallback_blocks)
                    return OCRResult(
                        full_text=full_txt,
                        blocks=fallback_blocks,
                        mean_confidence=0.96,
                        engine_name="pymupdf-fallback",
                    )
                native_text = extract_embedded_pdf_text(file_path)
                if native_text:
                    lines = [
                        ln.strip() for ln in native_text.splitlines() if ln.strip()
                    ]
                    n_lines = max(1, len(lines))
                    fallback_blocks = [
                        OCRBlock(
                            bbox=(0.0, idx * 24.0, 500.0, idx * 24.0 + 18.0),
                            text=ln,
                            confidence=0.96,
                            page=0,
                            norm_bbox=(
                                0.08,
                                round(idx / float(n_lines + 2), 4),
                                0.92,
                                round((idx + 0.8) / float(n_lines + 2), 4),
                            ),
                        )
                        for idx, ln in enumerate(lines)
                    ]
                    return OCRResult(
                        full_text="\n".join(lines),
                        blocks=fallback_blocks,
                        mean_confidence=0.96,
                        engine_name="pymupdf-fallback",
                    )
            return OCRResult(
                full_text="",
                blocks=[],
                mean_confidence=0.0,
                engine_name=self.engine_name,
            )

        sorted_blocks = sort_blocks_topologically(all_blocks)
        full_text = assemble_lines_from_blocks(sorted_blocks)
        mean_conf = (
            float(sum(b.confidence for b in sorted_blocks) / len(sorted_blocks))
            if sorted_blocks
            else 0.0
        )
        return OCRResult(
            full_text=full_text,
            blocks=sorted_blocks,
            mean_confidence=round(mean_conf, 4),
            engine_name=self.engine_name,
        )


class PaddleOCRWrapper(OCREngine):
    """Implémentation PaddleOCR PP-OCRv4 (lang='fr', use_angle_cls=True) avec bbox normalisées."""

    engine_name = "paddleocr-v4"

    def __init__(self, lang: str = "fr", allow_fallback: bool = True) -> None:
        self.lang = lang
        self.allow_fallback = allow_fallback
        self._ocr = None

    def _get_client(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
        return self._ocr

    def extract(
        self, images: list[np.ndarray], file_path: Optional[str | Path] = None
    ) -> OCRResult:
        try:
            ocr = self._get_client()
        except ImportError:
            if self.allow_fallback:
                fallback = TesseractWrapper().extract(images, file_path=file_path)
                return OCRResult(
                    full_text=fallback.full_text,
                    blocks=fallback.blocks,
                    mean_confidence=fallback.mean_confidence,
                    engine_name=f"paddle-fallback({fallback.engine_name})",
                )
            raise

        all_blocks: list[OCRBlock] = []
        y_offset = 0.0
        for page_idx, img in enumerate(images):
            img_h = max(1.0, float(img.shape[0]))
            img_w = max(1.0, float(img.shape[1]))
            raw = ocr.ocr(img, cls=True) or []
            for page_res in raw:
                if not page_res:
                    continue
                for item in page_res:
                    pts, (txt, score) = item
                    xs = [float(p[0]) for p in pts]
                    ys_local = [float(p[1]) for p in pts]
                    ys = [y_l + y_offset for y_l in ys_local]
                    norm_bbox = (
                        round(max(0.0, min(1.0, min(xs) / img_w)), 4),
                        round(max(0.0, min(1.0, min(ys_local) / img_h)), 4),
                        round(max(0.0, min(1.0, max(xs) / img_w)), 4),
                        round(max(0.0, min(1.0, max(ys_local) / img_h)), 4),
                    )
                    all_blocks.append(
                        OCRBlock(
                            bbox=(min(xs), min(ys), max(xs), max(ys)),
                            text=str(txt).strip(),
                            confidence=max(0.0, min(1.0, float(score))),
                            page=page_idx,
                            norm_bbox=norm_bbox,
                        )
                    )
            y_offset += float(img.shape[0]) + 100.0

        sorted_blocks = sort_blocks_topologically(all_blocks)
        full_text = assemble_lines_from_blocks(sorted_blocks)
        mean_conf = (
            float(sum(b.confidence for b in sorted_blocks) / len(sorted_blocks))
            if sorted_blocks
            else 0.0
        )
        return OCRResult(
            full_text=full_text,
            blocks=sorted_blocks,
            mean_confidence=round(mean_conf, 4),
            engine_name=self.engine_name,
        )


def get_ocr_engine(name: str = "tesseract") -> OCREngine:
    """Fabrique de moteur OCR commutable (?ocr=paddle|tesseract)."""
    normalized = (name or "tesseract").strip().lower()
    if normalized in {"paddle", "paddleocr", "paddleocr-v4"}:
        return PaddleOCRWrapper()
    return TesseractWrapper()
