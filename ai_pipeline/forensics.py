"""Forensique documentaire : Error Level Analysis (ELA OpenCV), cohérence typographique & métadonnées PDF."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ai_pipeline.preprocessing import rasterize_document

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

SUSPICIOUS_PDF_SOFTWARE = (
    "photoshop",
    "gimp",
    "canva",
    "illustrator",
    "paint.net",
    "pdfescape",
    "ilovepdf",
    "sejda",
    "smallpdf",
    "foxit phantom",
    "inkscape",
    "coreldraw",
)


@dataclass
class ForensicReport:
    """Rapport forensique complet évaluant l'authenticité visuelle et structurelle d'un document."""

    tamper_score: float = 0.0
    is_suspicious: bool = False
    ela_anomaly_score: float = 0.0
    font_inconsistency_score: float = 0.0
    metadata_risk_score: float = 0.0
    metadata_flags: list[str] = field(default_factory=list)
    suspicious_regions: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_ela_map_and_score(
    bgr_image: np.ndarray, jpeg_quality: int = 90, grid_size: int = 16
) -> tuple[np.ndarray, float, list[list[float]]]:
    """Calcule la carte résiduelle ELA (Error Level Analysis) et détecte les patchs locaux retouchés."""
    h, w = bgr_image.shape[:2]
    if h < 64 or w < 64:
        return np.zeros((h, w), dtype=np.uint8), 0.0, []

    # Réduire légèrement si très haute résolution pour stabiliser la compression JPEG bloc 8x8
    max_dim = 1600
    work_img = bgr_image
    if max(h, w) > max_dim:
        scale = float(max_dim) / float(max(h, w))
        work_img = cv2.resize(
            bgr_image,
            (max(64, int(w * scale)), max(64, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    ok, enc = cv2.imencode(
        ".jpg", work_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )
    if not ok:
        return np.zeros((h, w), dtype=np.uint8), 0.0, []

    recompressed = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if recompressed is None:
        return np.zeros((h, w), dtype=np.uint8), 0.0, []

    diff = cv2.absdiff(work_img, recompressed).astype(np.float32)
    ela_gray = diff.mean(axis=2)

    # Masque des zones de contenu non-blanc (évite que les marges blanches faussent la médiane)
    gray_orig = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    wh, ww = gray_orig.shape[:2]
    cell_h = max(16, wh // grid_size)
    cell_w = max(16, ww // grid_size)

    patch_means: list[float] = []
    patch_coords: list[tuple[int, int, int, int]] = []
    patch_stds: list[float] = []

    # Estimer aussi l'hétérogénéité du bruit haute fréquence local (détecte un rectangle blanc/texte collé sur un scan)
    laplacian = np.abs(cv2.Laplacian(gray_orig.astype(np.float32), cv2.CV_32F))

    for y0 in range(0, wh - cell_h + 1, cell_h):
        for x0 in range(0, ww - cell_w + 1, cell_w):
            y1 = min(wh, y0 + cell_h)
            x1 = min(ww, x0 + cell_w)
            patch_orig = gray_orig[y0:y1, x0:x1]
            # Ignorer les patchs entièrement unis/blancs sans contenu ni bordure
            if float(patch_orig.std()) < 3.0 and float(patch_orig.mean()) > 248.0:
                continue
            p_ela = float(np.percentile(ela_gray[y0:y1, x0:x1], 90))
            p_noise = float(laplacian[y0:y1, x0:x1].mean())
            patch_means.append(p_ela)
            patch_stds.append(p_noise)
            patch_coords.append((x0, y0, x1, y1))

    suspicious_boxes: list[list[float]] = []
    ela_score = 0.0

    if len(patch_means) >= 6:
        arr_ela = np.array(patch_means, dtype=np.float32)
        med = float(np.median(arr_ela))
        mad = float(np.median(np.abs(arr_ela - med))) + 0.35
        robust_z = (arr_ela - med) / (1.4826 * mad)
        max_z = float(np.max(robust_z))
        max_abs_ela = float(np.max(arr_ela))

        # Un document vectoriel propre a un ELA homogène faible ; une retouche JPEG/copier-coller crée un pic local fort (z > 5.5 et delta > 7)
        if max_z > 5.5 and (max_abs_ela - med) > 7.0:
            ela_score = min(1.0, (max_z - 4.5) / 8.0)
            for idx, z_val in enumerate(robust_z):
                if float(z_val) > 5.5 and (float(arr_ela[idx]) - med) > 7.0:
                    px0, py0, px1, py1 = patch_coords[idx]
                    suspicious_boxes.append(
                        [
                            round(px0 / float(ww), 4),
                            round(py0 / float(wh), 4),
                            round(px1 / float(ww), 4),
                            round(py1 / float(wh), 4),
                        ]
                    )

        # Contrôle complémentaire : patch "trop lisse" incrusté au milieu d'un scan bruité (white-out tampering)
        arr_noise = np.array(patch_stds, dtype=np.float32)
        med_noise = float(np.median(arr_noise))
        if med_noise > 14.0:
            min_noise = float(np.min(arr_noise))
            if min_noise < 1.8:
                splice_score = min(0.85, (med_noise - min_noise) / 30.0)
                ela_score = max(ela_score, splice_score)
                for idx, n_val in enumerate(arr_noise):
                    if float(n_val) < 1.8 and len(suspicious_boxes) < 6:
                        px0, py0, px1, py1 = patch_coords[idx]
                        suspicious_boxes.append(
                            [
                                round(px0 / float(ww), 4),
                                round(py0 / float(wh), 4),
                                round(px1 / float(ww), 4),
                                round(py1 / float(wh), 4),
                            ]
                        )

    # Normaliser la carte ELA sur [0, 255] pour visualisation thermique
    amplified = np.clip(ela_gray * 14.0, 0, 255).astype(np.uint8)
    if (wh, ww) != (h, w):
        amplified = cv2.resize(amplified, (w, h), interpolation=cv2.INTER_LINEAR)

    return amplified, round(float(ela_score), 4), suspicious_boxes[:6]


def _analyze_pdf_structure(
    file_path: Path,
) -> tuple[float, float, list[str], list[list[float]]]:
    """Inspecte les métadonnées PDF, les calques d'images superposés et la cohérence des polices sur lignes financières."""
    meta_flags: list[str] = []
    meta_risk = 0.0
    font_risk = 0.0
    suspect_boxes: list[list[float]] = []

    with fitz.open(file_path) as doc:
        meta = doc.metadata or {}
        producer = str(meta.get("producer") or "").strip()
        creator = str(meta.get("creator") or "").strip()
        creation_date = str(meta.get("creationDate") or "").strip()
        mod_date = str(meta.get("modDate") or "").strip()

        combined_sw = f"{producer} {creator}".lower()
        for sw in SUSPICIOUS_PDF_SOFTWARE:
            if sw in combined_sw:
                meta_flags.append(
                    f"Logiciel d'édition graphique détecté dans les métadonnées PDF : '{producer or creator}'."
                )
                meta_risk = max(meta_risk, 0.72)
                break

        if creation_date and mod_date and creation_date != mod_date:
            meta_flags.append(
                f"Horodatage PDF modifié après création (creationDate={creation_date[:16]} != modDate={mod_date[:16]})."
            )
            meta_risk = max(meta_risk, 0.45)

        financial_keywords = (
            "total",
            "ttc",
            "ht",
            "tva",
            "iban",
            "net à payer",
            "montant",
        )
        for page_idx, page in enumerate(doc):
            if page_idx >= 3:
                break
            pw = max(1.0, float(page.rect.width))
            ph = max(1.0, float(page.rect.height))

            # 1. Vérifier les petites images incrustées (patch collé sur un PDF vectoriel)
            try:
                img_infos = page.get_image_info()
            except Exception:
                img_infos = []
            text_len = len(page.get_text("text").strip())
            if text_len > 60 and len(img_infos) >= 1:
                for info in img_infos:
                    bbox = info.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    ix0, iy0, ix1, iy1 = (float(v) for v in bbox)
                    area_ratio = ((ix1 - ix0) * (iy1 - iy0)) / (pw * ph)
                    # Une minuscule image (< 8% de la page, hors en-tête logo tout en haut y < 0.18) sur un PDF texte est suspecte
                    if 0.002 < area_ratio < 0.08 and (iy0 / ph) > 0.22:
                        meta_flags.append(
                            f"Calque image incrusté détecté en zone centrale/basse de la page {page_idx + 1} (ratio surface {area_ratio * 100:.1f}%)."
                        )
                        meta_risk = max(meta_risk, 0.65)
                        suspect_boxes.append(
                            [
                                round(max(0.0, ix0 / pw), 4),
                                round(max(0.0, iy0 / ph), 4),
                                round(min(1.0, ix1 / pw), 4),
                                round(min(1.0, iy1 / ph), 4),
                            ]
                        )

            # 2. Vérifier l'homogénéité des polices par bande visuelle horizontale (détecte les calques texte superposés/ajoutés)
            text_dict = page.get_text("dict")
            all_doc_fonts: dict[str, int] = {}
            page_spans: list[dict[str, Any]] = []

            for blk in text_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for sp in line.get("spans", []):
                        if not str(sp.get("text", "")).strip():
                            continue
                        f_name = str(sp.get("font") or "").split("+")[-1]
                        all_doc_fonts[f_name] = all_doc_fonts.get(f_name, 0) + 1
                        page_spans.append(sp)

            # Regrouper les spans situés sur la même ligne visuelle (tolérance verticale 6pt sur la baseline/bas de boîte)
            page_spans.sort(
                key=lambda s: (
                    float((s.get("bbox") or (0, 0, 0, 0))[3]),
                    float((s.get("bbox") or (0, 0, 0, 0))[0]),
                )
            )
            visual_rows: list[list[dict[str, Any]]] = []
            for sp in page_spans:
                sb = sp.get("bbox") or (0.0, 0.0, pw, ph)
                y_ref = float(sb[3])
                if (
                    visual_rows
                    and abs(
                        y_ref
                        - float((visual_rows[-1][0].get("bbox") or (0, 0, 0, 0))[3])
                    )
                    <= 6.0
                ):
                    visual_rows[-1].append(sp)
                else:
                    visual_rows.append([sp])

            financial_lines: list[
                tuple[list[dict[str, Any]], tuple[float, float, float, float]]
            ] = []
            for row_spans in visual_rows:
                joined_low = " ".join(
                    str(sp.get("text", "")) for sp in row_spans
                ).lower()
                if any(kw in joined_low for kw in financial_keywords):
                    xs0 = [
                        float((s.get("bbox") or (0, 0, pw, ph))[0]) for s in row_spans
                    ]
                    ys0 = [
                        float((s.get("bbox") or (0, 0, pw, ph))[1]) for s in row_spans
                    ]
                    xs1 = [
                        float((s.get("bbox") or (0, 0, pw, ph))[2]) for s in row_spans
                    ]
                    ys1 = [
                        float((s.get("bbox") or (0, 0, pw, ph))[3]) for s in row_spans
                    ]
                    financial_lines.append(
                        (row_spans, (min(xs0), min(ys0), max(xs1), max(ys1)))
                    )

            for spans, lb in financial_lines:
                line_fonts = {
                    str(sp.get("font") or "").split("+")[-1].split("-")[0].lower()
                    for sp in spans
                }
                line_sizes = [round(float(sp.get("size") or 10.0), 1) for sp in spans]
                # Si une même ligne "Total TTC : 14800.00" mélange 2 familles de polices distinctes ou un saut de taille > 2.5pt
                if len(line_fonts) >= 2 or (
                    len(line_sizes) >= 2 and (max(line_sizes) - min(line_sizes)) > 2.5
                ):
                    font_risk = max(font_risk, 0.78)
                    meta_flags.append(
                        f"Incohérence typographique détectée sur une ligne financière (polices={sorted(line_fonts)}, tailles={line_sizes})."
                    )
                    suspect_boxes.append(
                        [
                            round(max(0.0, lb[0] / pw), 4),
                            round(max(0.0, lb[1] / ph), 4),
                            round(min(1.0, lb[2] / pw), 4),
                            round(min(1.0, lb[3] / ph), 4),
                        ]
                    )

                # Vérifier aussi une police orpheline (utilisée une seule fois dans tout le document sur un montant/IBAN)
                for sp in spans:
                    f_clean = str(sp.get("font") or "").split("+")[-1]
                    sp_txt = str(sp.get("text") or "").strip()
                    if (
                        all_doc_fonts.get(f_clean, 0) == 1
                        and len(all_doc_fonts) >= 2
                        and any(ch.isdigit() for ch in sp_txt)
                    ):
                        # Ignorer si c'est simplement la variante Bold de la même famille principale
                        base_families = {
                            k.split("-")[0].lower()
                            for k, cnt in all_doc_fonts.items()
                            if cnt >= 2
                        }
                        if (
                            base_families
                            and f_clean.split("-")[0].lower() not in base_families
                        ):
                            font_risk = max(font_risk, 0.75)
                            meta_flags.append(
                                f"Police isolée '{f_clean}' utilisée uniquement sur la valeur '{sp_txt[:24]}'."
                            )

    return round(meta_risk, 4), round(font_risk, 4), meta_flags, suspect_boxes[:6]


def analyze_document_forensics(file_path: str | Path) -> ForensicReport:
    """Exécute l'analyse forensique complète (Métadonnées/Polices PDF + Error Level Analysis OpenCV)."""
    path = Path(file_path)
    if not path.exists():
        return ForensicReport()

    meta_risk = 0.0
    font_risk = 0.0
    flags: list[str] = []
    regions: list[list[float]] = []

    if path.suffix.lower() == ".pdf":
        try:
            meta_risk, font_risk, flags, pdf_boxes = _analyze_pdf_structure(path)
            regions.extend(pdf_boxes)
        except Exception:
            pass

    ela_score = 0.0
    try:
        pages = rasterize_document(path, dpi=180)
        if pages:
            _, ela_score, ela_boxes = _compute_ela_map_and_score(pages[0])
            if ela_score >= 0.45:
                flags.append(
                    f"Anomalie locale de compression/bruit détectée par Error Level Analysis (score ELA = {ela_score:.2f})."
                )
            regions.extend(ela_boxes)
    except Exception:
        pass

    # Combinaison non-linéaire privilégiant le signal forensique le plus fort tout en cumulant les indices concordants
    signals = sorted([meta_risk, font_risk, ela_score], reverse=True)
    tamper_score = round(
        min(1.0, signals[0] + 0.25 * signals[1] + 0.15 * signals[2]),
        4,
    )
    return ForensicReport(
        tamper_score=tamper_score,
        is_suspicious=(tamper_score >= 0.55),
        ela_anomaly_score=ela_score,
        font_inconsistency_score=font_risk,
        metadata_risk_score=meta_risk,
        metadata_flags=flags,
        suspicious_regions=regions[:8],
    )


def render_ela_heatmap_png_bytes(
    file_path: str | Path, page_index: int = 0, dpi: int = 180
) -> bytes:
    """Génère une carte thermique PNG (Colormap JET superposée + boîtes de suspicion) pour l'inspection HITL."""
    pages = rasterize_document(file_path, dpi=dpi)
    idx = max(0, min(page_index, len(pages) - 1))
    bgr = pages[idx]
    h, w = bgr.shape[:2]

    ela_map, _, boxes = _compute_ela_map_and_score(bgr)
    heatmap = cv2.applyColorMap(ela_map, cv2.COLORMAP_JET)

    gray_bg = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    blended = cv2.addWeighted(gray_bg, 0.45, heatmap, 0.55, 0)

    # Ajouter aussi les zones suspectes PDF si page 0
    path = Path(file_path)
    if path.suffix.lower() == ".pdf" and idx == 0:
        try:
            _, _, _, pdf_boxes = _analyze_pdf_structure(path)
            boxes = (pdf_boxes + boxes)[:8]
        except Exception:
            pass

    for box in boxes:
        x0 = max(0, int(box[0] * w) - 4)
        y0 = max(0, int(box[1] * h) - 4)
        x1 = min(w - 1, int(box[2] * w) + 4)
        y1 = min(h - 1, int(box[3] * h) + 4)
        cv2.rectangle(blended, (x0, y0), (x1, y1), (0, 0, 255), 3)
        cv2.putText(
            blended,
            "ZONE SUSPECTE",
            (x0, max(16, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    ok, out_buf = cv2.imencode(".png", blended)
    if not ok:
        raise ValueError("Échec d'encodage PNG de la carte thermique ELA.")
    return out_buf.tobytes()
