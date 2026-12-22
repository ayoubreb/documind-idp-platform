"""Découpage intelligent page par page de liasses PDF multi-documents (Page-Level Document Splitting)."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from ai_pipeline.classifier import DocumentClassifier, get_default_classifier
from ai_pipeline.ocr_engine import OCREngine, get_ocr_engine
from ai_pipeline.preprocessing import preprocess_page, rasterize_document

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

_HEADER_DOC_ID_RE = re.compile(
    r"(?:Facture|Bon[ \t]{1,4}de[ \t]{1,4}Commande|Certificat)"
    r"(?:[ \t]{0,4}(?:N[°oº.]?|#))?"
    r"(?:[ \t]{0,4}[:\-])?"
    r"[ \t]{0,4}([A-Z0-9][A-Z0-9\-/]{2,25})",
    re.IGNORECASE,
)


@dataclass
class SplitSegment:
    """Segment continu de pages formant un sous-document logique unique extrait d'une liasse PDF."""

    segment_index: int
    start_page: int  # 0-based inclus
    end_page: int  # 0-based inclus
    predicted_doc_type: str
    mean_confidence: float
    output_filename: str
    output_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_header_doc_ref(page_text: str) -> Optional[str]:
    m = _HEADER_DOC_ID_RE.search(page_text[:600])
    return m.group(1).strip().upper() if m else None


def split_pdf_bundle(
    pdf_path: str | Path,
    output_dir: str | Path,
    classifier: Optional[DocumentClassifier] = None,
    ocr_engine: Optional[OCREngine] = None,
) -> list[SplitSegment]:
    """Analyse chaque page d'une liasse PDF, regroupe les pages consécutives d'une même pièce et découpe les sous-PDF."""
    src_path = Path(pdf_path)
    if not src_path.exists() or src_path.suffix.lower() != ".pdf":
        raise ValueError("Le découpage multi-documents requiert un fichier PDF valide.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clf = classifier or get_default_classifier()
    ocr = ocr_engine or get_ocr_engine("tesseract")

    page_classifications: list[tuple[str, float, Optional[str]]] = []

    with fitz.open(src_path) as doc:
        page_count = len(doc)
        if page_count == 0:
            return []

        raw_images: Optional[list] = None
        for p_idx in range(page_count):
            page_txt = doc[p_idx].get_text("text").strip()
            if len(page_txt) < 25:
                # Page scannée sans couche texte vectorielle : prétraitement + OCR ciblé sur la page
                if raw_images is None:
                    raw_images = rasterize_document(src_path, dpi=220)
                if p_idx < len(raw_images):
                    prep = preprocess_page(raw_images[p_idx], enable_opencv=True)
                    ocr_res = ocr.extract([prep], file_path=None)
                    page_txt = ocr_res.full_text

            pred = clf.predict(page_txt)
            doc_ref = _extract_header_doc_ref(page_txt)
            page_classifications.append((pred.doc_type, pred.confidence, doc_ref))

        # Regroupement séquentiel : nouvelle pièce si changement de classe (hors page annexe AUTRE rattachée)
        # ou si apparition d'un nouvel identifiant explicite de Facture/Commande/Certificat différent
        raw_groups: list[tuple[int, int, str, list[float], Optional[str]]] = []
        cur_start = 0
        cur_type, cur_conf, cur_ref = page_classifications[0]
        cur_confs = [cur_conf]

        for p_idx in range(1, page_count):
            p_type, p_conf, p_ref = page_classifications[p_idx]
            # Une page AUTRE (ex: conditions générales au verso) est rattachée à la pièce précédente
            if p_type == "AUTRE" and cur_type != "AUTRE":
                cur_confs.append(p_conf)
                continue

            same_type = p_type == cur_type
            distinct_new_ref = bool(p_ref and cur_ref and p_ref != cur_ref)
            # Deux RIB d'une page consécutifs sans référence commune ou changement de type -> coupure
            is_distinct_single_page_doc = p_type in {"RIB", "ATTESTATION"} and same_type

            if same_type and not distinct_new_ref and not is_distinct_single_page_doc:
                cur_confs.append(p_conf)
                if not cur_ref and p_ref:
                    cur_ref = p_ref
            else:
                raw_groups.append((cur_start, p_idx - 1, cur_type, cur_confs, cur_ref))
                cur_start = p_idx
                cur_type = p_type
                cur_confs = [p_conf]
                cur_ref = p_ref

        raw_groups.append((cur_start, page_count - 1, cur_type, cur_confs, cur_ref))

        stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", src_path.stem).strip("_") or "bundle"
        segments: list[SplitSegment] = []

        for seg_idx, (s_page, e_page, d_type, confs, _) in enumerate(
            raw_groups, start=1
        ):
            sub_doc = fitz.open()
            sub_doc.insert_pdf(doc, from_page=s_page, to_page=e_page)
            out_name = (
                f"{stem}_part{seg_idx:02d}_{d_type}_p{s_page + 1}-{e_page + 1}.pdf"
            )
            out_file = out_dir / out_name
            sub_doc.save(out_file)
            sub_doc.close()

            mean_c = round(sum(confs) / max(1, len(confs)), 4)
            segments.append(
                SplitSegment(
                    segment_index=seg_idx,
                    start_page=s_page,
                    end_page=e_page,
                    predicted_doc_type=d_type,
                    mean_confidence=mean_c,
                    output_filename=out_name,
                    output_path=str(out_file),
                )
            )

    return segments
