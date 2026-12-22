"""Helpers autonomes de génération de PDF synthétiques et d'IBAN ISO 13616 pour les tests."""

from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz


def build_valid_iban(country: str, bban: str) -> str:
    """Calcule la clé de contrôle ISO 13616 Modulo 97 exacte pour produire un IBAN 100% valide."""
    clean_bban = "".join(ch for ch in bban.upper() if ch.isalnum())
    rearranged = clean_bban + country.upper() + "00"
    digits = "".join(
        ch if ch.isdigit() else str(ord(ch) - ord("A") + 10) for ch in rearranged
    )
    check = 98 - (int(digits) % 97)
    return f"{country.upper()}{check:02d}{clean_bban}"


def corrupt_iban(valid_iban: str) -> str:
    """Altère les chiffres de contrôle pour garantir un échec Modulo 97 (R3 INVALID_IBAN)."""
    cur_chk = int(valid_iban[2:4])
    bad_chk = (cur_chk + 7) % 97
    if bad_chk < 2:
        bad_chk = 55
    return f"{valid_iban[:2]}{bad_chk:02d}{valid_iban[4:]}"


def render_pdf_lines(
    out_pdf: Path, title: str, subtitle: str, lines: list[str]
) -> None:
    """Génère un PDF A4 propre multi-lignes avec mise en page structurée pour tests E2E."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(
        fitz.Rect(36, 36, 559, 96),
        color=(0.12, 0.24, 0.45),
        fill=(0.12, 0.24, 0.45),
    )
    page.insert_text((52, 66), title, fontsize=18, fontname="helv", color=(1, 1, 1))
    page.insert_text(
        (52, 85), subtitle, fontsize=10, fontname="helv", color=(0.88, 0.92, 1)
    )

    y = 132
    for line in lines:
        if line.startswith("---"):
            page.draw_line((48, y - 6), (547, y - 6), color=(0.75, 0.78, 0.82), width=1)
            y += 12
            continue
        page.insert_text(
            (52, y), line, fontsize=11.5, fontname="helv", color=(0.1, 0.1, 0.12)
        )
        y += 24

    doc.save(out_pdf)
    doc.close()
