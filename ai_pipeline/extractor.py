"""Étape 4 du pipeline IA : Passerelle VLM/LLM multimodale (Gemini Vision / Ollama VLM) & Extraction tabulaire."""

import base64
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Type

import httpx
from pydantic import BaseModel
from rapidfuzz import fuzz

from ai_pipeline.ocr_engine import OCRBlock
from app.schemas import (
    AttestationExtractionSchema,
    InvoiceExtractionSchema,
    PurchaseOrderExtractionSchema,
    RibExtractionSchema,
)

EXTRACTION_SYSTEM_PROMPT = """Tu es un moteur multimodal Vision + OCR d'extraction documentaire financière Procure-to-Pay haute précision.
Tu reçois simultanément les images haute résolution des pages du document (si disponibles) et le texte OCR d'appui.
Respecte impérativement ces quatre règles :
(a) EXPLOITATION VISUELLE & ZÉRO HALLUCINATION : utilise la mise en page visuelle (colonnes, tableaux, en-têtes, pieds de page) pour lever les ambiguïtés OCR, sans jamais inventer de valeur absente du document.
(b) RETOUR EXPLICITE NULL : si un champ n'apparaît pas clairement, retourne {"value": null, "confidence": 0.0, "source_quote": null, "bbox": null, "page": null}.
(c) CITATION EXACTE & ANCRAGE SPATIAL : renseigne dans "source_quote" le segment exact lu, et si tu peux localiser la zone sur l'image, fournis "bbox": [x0, y0, x1, y1] normalisé dans [0.0, 1.0] ainsi que "page" (0-based), sinon null.
(d) LIGNES DE TABLEAUX (line_items) : pour les FACTURE et BON_COMMANDE comportant des lignes d'articles ou prestations, extrais chaque ligne dans "line_items" avec description, quantity, unit_price_ht, tva_rate (optionnel) et line_total_ht.
Les dates doivent être normalisées au format ISO YYYY-MM-DD et les montants en nombres décimaux (ex: "12000.00").
Réponds exclusivement avec un objet JSON conforme au schéma demandé."""

SCHEMA_MAP: dict[str, Type[BaseModel]] = {
    "FACTURE": InvoiceExtractionSchema,
    "BON_COMMANDE": PurchaseOrderExtractionSchema,
    "RIB": RibExtractionSchema,
    "ATTESTATION": AttestationExtractionSchema,
}


@dataclass
class ExtractionOutput:
    data: dict[str, Any]
    llm_confidence: float
    model_version: str


class LLMProvider(ABC):
    """Interface Strategy (ENF-06) permettant la bascule transparente Gemini Vision <-> Ollama VLM/LLM."""

    model_version: str = "abstract-llm"

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        images_png: Optional[list[bytes]] = None,
    ) -> dict[str, Any]:
        """Exécute une génération JSON contrainte (multimodale Image+Texte ou Texte seul) à temperature=0.0."""


class GeminiLLMProvider(LLMProvider):
    """Passerelle Google Gemini Multimodale (gemini-2.5-flash Vision + Texte) à temperature=0.0."""

    def __init__(
        self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 35.0
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.model_version = f"gemini:{model}"

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        images_png: Optional[list[bytes]] = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY non configurée.")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        prompt_with_schema = (
            f"{user_prompt}\n\nSchéma JSON strict attendu :\n"
            f"{json.dumps(json_schema, ensure_ascii=False)}"
        )
        parts: list[dict[str, Any]] = []
        if images_png:
            for png_bytes in images_png[:4]:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": base64.b64encode(png_bytes).decode("ascii"),
                        }
                    }
                )
            self.model_version = f"gemini-vlm:{self.model}"
        else:
            self.model_version = f"gemini:{self.model}"

        parts.append({"text": prompt_with_schema})

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, params={"key": self.api_key}, json=payload)
            resp.raise_for_status()
            body = resp.json()

        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(raw_text)


class OllamaLLMProvider(LLMProvider):
    """Passerelle souveraine locale Ollama supportant les VLM (Qwen2.5-VL) avec repli LLM texte."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        vlm_model: Optional[str] = None,
        timeout: float = 25.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.vlm_model = vlm_model
        self.timeout = timeout
        self.model_version = f"ollama:{model}"

    def _call_chat(
        self,
        target_model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        b64_images: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if b64_images:
            user_msg["images"] = b64_images

        payload = {
            "model": target_model,
            "stream": False,
            "format": json_schema,
            "options": {"temperature": 0.0, "num_ctx": 2048},
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        client_timeout = httpx.Timeout(
            connect=4.0, read=self.timeout, write=10.0, pool=4.0
        )
        with httpx.Client(timeout=client_timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()

        content = body["message"]["content"]
        return json.loads(content)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        images_png: Optional[list[bytes]] = None,
    ) -> dict[str, Any]:
        if images_png:
            b64_imgs = [base64.b64encode(b).decode("ascii") for b in images_png[:3]]
            candidate_vlm = self.vlm_model or self.model
            try:
                res = self._call_chat(
                    target_model=candidate_vlm,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_schema=json_schema,
                    b64_images=b64_imgs,
                )
                self.model_version = f"ollama-vlm:{candidate_vlm}"
                return res
            except Exception:
                # Repli transparent sur le modèle texte local si le modèle VLM n'est pas installé dans Ollama
                pass

        res = self._call_chat(
            target_model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=json_schema,
            b64_images=None,
        )
        self.model_version = f"ollama:{self.model}"
        return res


def _normalize_amount(raw: str) -> Optional[str]:
    cleaned = re.sub(r"[^\d,.\-]", "", raw.replace("\u00a0", " ").replace(" ", ""))
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        val = Decimal(cleaned).quantize(Decimal("0.01"))
        return str(val)
    except InvalidOperation:
        return None


def _normalize_date(raw: str) -> Optional[str]:
    raw_s = raw.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(raw_s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _field(value: Any, quote: Optional[str], conf: float = 0.92) -> dict[str, Any]:
    if value is None:
        return {"value": None, "confidence": 0.0, "source_quote": None}
    return {
        "value": value,
        "confidence": round(max(0.0, min(1.0, conf)), 4),
        "source_quote": quote.strip() if quote else str(value),
    }


class RegexSpacyExtractor:
    """Baseline déterministe Regex + spaCy NER (Expérience 3 & repli hors-ligne sans hallucination)."""

    model_version = "baseline:regex-spacy"

    def __init__(self) -> None:
        self._nlp = None
        self._spacy_checked = False

    def _get_spacy(self):
        if not self._spacy_checked:
            self._spacy_checked = True
            try:
                import spacy  # type: ignore[import-not-found]

                self._nlp = spacy.load("fr_core_news_md")
            except Exception:
                self._nlp = None
        return self._nlp

    def _find(
        self, pattern: str, text: str, flags: int = re.IGNORECASE
    ) -> tuple[Optional[str], Optional[str]]:
        m = re.search(pattern, text, flags)
        if not m:
            return None, None
        val = m.group(1).strip()
        return (val if val else None), m.group(0).strip()

    def _extract_vendor(self, text: str) -> tuple[Optional[str], Optional[str]]:
        val, quote = self._find(
            r"(?:Fournisseur|Émetteur|Emetteur|Société|Societe|Raison\s+sociale|Titulaire(?:\s+du\s+compte)?)\s*[:\-]\s*([^\n\r]+)",
            text,
        )
        if val:
            return val, quote

        nlp = self._get_spacy()
        if nlp is not None:
            doc = nlp(text[:1500])
            for ent in doc.ents:
                if ent.label_ == "ORG" and len(ent.text.strip()) >= 3:
                    return ent.text.strip(), ent.text.strip()

        m = re.search(
            r"\b([A-ZÀ-Ÿ0-9][A-ZÀ-Ÿ0-9 &.\-]{2,45}\s+(?:SARL|SA|SAS|SASU|EURL|CORP|GROUP))\b",
            text,
        )
        if m:
            return m.group(1).strip(), m.group(0).strip()
        return None, None

    def _extract_iban(self, text: str) -> tuple[Optional[str], Optional[str]]:
        m = re.search(
            r"IBAN(?:[ \t]{0,4}[:\-])?[ \t]{0,4}"
            r"([A-Z]{2}\d{2}(?:[ \-]?[A-Z0-9]{4}){3,7}(?:[ \-]?[A-Z0-9]{1,3})?)",
            text,
            re.IGNORECASE,
        )
        if not m:
            m = re.search(
                r"\b([A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){4,7})\b",
                text,
            )
        if not m:
            return None, None
        clean_iban = re.sub(r"[\s\-]", "", m.group(1)).upper()
        return clean_iban, m.group(0).strip()

    def _extract_currency(self, text: str) -> tuple[Optional[str], Optional[str]]:
        m = re.search(r"\b(MAD|EUR|USD|GBP|DH|DHS)\b", text, re.IGNORECASE)
        if not m:
            return None, None
        cur = m.group(1).upper()
        if cur in {"DH", "DHS"}:
            cur = "MAD"
        return cur, m.group(0).strip()

    def _extract_tax_id(self, text: str) -> tuple[Optional[str], Optional[str]]:
        m = re.search(
            r"(?:ICE|SIRET)(?:[ \t]{0,4}[:\-])?[ \t]{0,4}(\d[\d ]{12,17}\d)",
            text,
            re.IGNORECASE,
        )
        if not m:
            return None, None
        digits = re.sub(r"\s+", "", m.group(1))
        return digits, m.group(0).strip()

    def extract(self, doc_type: str, text: str) -> dict[str, Any]:
        if doc_type == "FACTURE":
            return self._extract_invoice(text)
        if doc_type == "BON_COMMANDE":
            return self._extract_po(text)
        if doc_type == "RIB":
            return self._extract_rib(text)
        if doc_type == "ATTESTATION":
            return self._extract_attestation(text)
        return {}

    def _extract_invoice(self, text: str) -> dict[str, Any]:
        sep = r"(?:[ \t]{0,4}[:\-])?[ \t]{0,4}"
        req_sep = r"[ \t]{0,4}[:\-][ \t]{0,4}"
        amt = r"(\d[\d \u00a0]{0,18}[.,]\d{2})"
        date_pat = r"(\d{2}[/\-.]\d{2}[/\-.]\d{4}|\d{4}-\d{2}-\d{2})"

        inv_no, inv_q = self._find(
            r"(?:Facture(?:[ \t]{0,4}(?:N[°oº.]?|Num[ée]ro|#))?|INVOICE(?:[ \t]{0,4}(?:NO|#))?)"
            + sep
            + r"((?=[A-Z0-9\-/]{0,28}\d)[A-Z0-9][A-Z0-9\-/]{2,28})",
            text,
        )
        iss_raw, iss_q = self._find(
            r"(?:Date(?:[ \t]{1,4}d['’ ]?[ée]mission|[ \t]{1,4}facture)?)"
            + sep
            + date_pat,
            text,
        )
        due_raw, due_q = self._find(
            r"(?:[ÉE]ch[ée]ance|Date[ \t]{1,4}d['’ ]?[ée]ch[ée]ance)" + sep + date_pat,
            text,
        )
        vendor, vendor_q = self._extract_vendor(text)
        tax_id, tax_q = self._extract_tax_id(text)
        po_ref, po_q = self._find(
            r"(?:R[ée]f\.?[ \t]{0,4}(?:Bon[ \t]{1,4}de[ \t]{1,4})?Commande|Commande|PO(?:[ \t]{1,4}Ref)?)"
            + sep
            + r"((?:PO|BC)-[A-Z0-9\-]{2,32})",
            text,
        )
        ht_raw, ht_q = self._find(
            r"^[ \t]{0,8}(?:Total[ \t]{1,4}HT|Montant[ \t]{1,4}HT|Base[ \t]{1,4}HT)"
            + sep
            + amt,
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if not ht_raw:
            ht_matches = list(
                re.finditer(
                    r"(?:Total[ \t]{1,4}HT|Montant[ \t]{1,4}HT|Base[ \t]{1,4}HT)"
                    + sep
                    + amt,
                    text,
                    re.IGNORECASE,
                )
            )
            if ht_matches:
                ht_raw = ht_matches[-1].group(1).strip()
                ht_q = ht_matches[-1].group(0).strip()
        tva_rate_raw, tva_rate_q = self._find(
            r"TVA[ \t]{0,4}\(?(\d{1,2}(?:[.,]\d{1,2})?)[ \t]{0,2}%\)?",
            text,
        )
        tva_raw, tva_q = self._find(
            r"(?:Montant[ \t]{1,4}TVA|TVA(?:[ \t]{0,4}\(?\d{1,2}(?:[.,]\d{1,2})?[ \t]{0,2}%\)?)?)"
            + req_sep
            + amt,
            text,
        )
        ttc_raw, ttc_q = self._find(
            r"(?:Net[ \t]{1,4}\S{1,6}[ \t]{1,4}payer(?:[ \t]{1,4}TTC)?|Net[ \t]{1,4}payer(?:[ \t]{1,4}TTC)?|Total[ \t]{1,4}TTC|Montant[ \t]{1,4}TTC)"
            + sep
            + amt,
            text,
        )
        currency, cur_q = self._extract_currency(text)
        iban, iban_q = self._extract_iban(text)
        line_items = self._extract_line_items(text)

        return {
            "invoice_number": _field(inv_no, inv_q),
            "issue_date": _field(_normalize_date(iss_raw) if iss_raw else None, iss_q),
            "due_date": _field(_normalize_date(due_raw) if due_raw else None, due_q),
            "vendor_name": _field(vendor, vendor_q),
            "vendor_tax_id": _field(tax_id, tax_q),
            "po_reference": _field(po_ref, po_q),
            "amount_ht": _field(_normalize_amount(ht_raw) if ht_raw else None, ht_q),
            "tva_rate": _field(
                _normalize_amount(tva_rate_raw) if tva_rate_raw else None, tva_rate_q
            ),
            "amount_tva": _field(
                _normalize_amount(tva_raw) if tva_raw else None, tva_q
            ),
            "amount_ttc": _field(
                _normalize_amount(ttc_raw) if ttc_raw else None, ttc_q
            ),
            "currency": _field(currency, cur_q),
            "iban": _field(iban, iban_q),
            "line_items": line_items,
        }

    def _extract_po(self, text: str) -> dict[str, Any]:
        sep = r"(?:[ \t]{0,4}[:\-])?[ \t]{0,4}"
        req_sep = r"[ \t]{0,4}[:\-][ \t]{0,4}"
        amt = r"(\d[\d \u00a0]{0,18}[.,]\d{2})"
        date_pat = r"(\d{2}[/\-.]\d{2}[/\-.]\d{4}|\d{4}-\d{2}-\d{2})"

        po_no, po_q = self._find(
            r"(?:Bon[ \t]{1,4}de[ \t]{1,4}Commande(?:[ \t]{0,4}N[°oº]?)?|Commande(?:[ \t]{0,4}N[°oº]?)?|PO(?:[ \t]{0,4}(?:N[°oº]?|#))?)"
            + sep
            + r"((?:PO|BC)-[A-Z0-9\-]{2,32})",
            text,
        )
        iss_raw, iss_q = self._find(
            r"(?:Date(?:[ \t]{1,4}de[ \t]{1,4}commande|[ \t]{1,4}d['’]émission)?)"
            + sep
            + date_pat,
            text,
        )
        del_raw, del_q = self._find(
            r"(?:Livraison(?:[ \t]{1,4}prévue|[ \t]{1,4}souhaitée)?|Date[ \t]{1,4}de[ \t]{1,4}livraison)"
            + sep
            + date_pat,
            text,
        )
        vendor, vendor_q = self._extract_vendor(text)
        tax_id, tax_q = self._extract_tax_id(text)
        buyer, buyer_q = self._find(
            r"(?:Acheteur|Client|Donneur[ \t]{1,4}d['’]ordre)"
            + req_sep
            + r"([^\n\r]{1,120})",
            text,
        )
        ht_raw, ht_q = self._find(
            r"^[ \t]{0,8}(?:Total[ \t]{1,4}HT|Montant[ \t]{1,4}HT)" + sep + amt,
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        if not ht_raw:
            ht_matches = list(
                re.finditer(
                    r"(?:Total[ \t]{1,4}HT|Montant[ \t]{1,4}HT)" + sep + amt,
                    text,
                    re.IGNORECASE,
                )
            )
            if ht_matches:
                ht_raw = ht_matches[-1].group(1).strip()
                ht_q = ht_matches[-1].group(0).strip()
        tva_rate_raw, tva_rate_q = self._find(
            r"TVA[ \t]{0,4}\(?(\d{1,2}(?:[.,]\d{1,2})?)[ \t]{0,2}%\)?",
            text,
        )
        tva_raw, tva_q = self._find(
            r"(?:Montant[ \t]{1,4}TVA|TVA(?:[ \t]{0,4}\(?\d{1,2}(?:[.,]\d{1,2})?[ \t]{0,2}%\)?)?)"
            + req_sep
            + amt,
            text,
        )
        ttc_raw, ttc_q = self._find(
            r"(?:Total[ \t]{1,4}(?:commande[ \t]{1,4})?TTC|Montant[ \t]{1,4}TTC)"
            + sep
            + amt,
            text,
        )
        currency, cur_q = self._extract_currency(text)
        line_items = self._extract_line_items(text)
        return {
            "po_number": _field(po_no, po_q),
            "issue_date": _field(_normalize_date(iss_raw) if iss_raw else None, iss_q),
            "delivery_date": _field(
                _normalize_date(del_raw) if del_raw else None, del_q
            ),
            "vendor_name": _field(vendor, vendor_q),
            "vendor_tax_id": _field(tax_id, tax_q),
            "buyer_name": _field(buyer, buyer_q),
            "amount_ht": _field(_normalize_amount(ht_raw) if ht_raw else None, ht_q),
            "tva_rate": _field(
                _normalize_amount(tva_rate_raw) if tva_rate_raw else None, tva_rate_q
            ),
            "amount_tva": _field(
                _normalize_amount(tva_raw) if tva_raw else None, tva_q
            ),
            "amount_ttc": _field(
                _normalize_amount(ttc_raw) if ttc_raw else None, ttc_q
            ),
            "currency": _field(currency, cur_q),
            "line_items": line_items,
        }

    def _extract_line_items(self, text: str) -> list[dict[str, Any]]:
        """Extrait les lignes tabulaires d'articles/prestations (Désignation, Qté, PU HT, TVA, Total HT)."""
        items: list[dict[str, Any]] = []
        if not text:
            return items

        excluded_prefixes = (
            "total",
            "sous-total",
            "montant",
            "net à payer",
            "net a payer",
            "tva",
            "iban",
            "ice",
            "siret",
            "facture",
            "bon de commande",
            "date",
            "échéance",
            "echeance",
            "désignation |",
            "designation |",
        )

        pipe_pattern = re.compile(
            r"^\s*(?:[-•*]|\d+[.)])?\s*([^|\n\r]{3,90}?)\s*\|\s*"
            r"(?:Qt[ée]\s*[:=]?\s*)?(\d+(?:[.,]\d{1,3})?)\s*\|\s*"
            r"(?:PU(?:\s*HT)?\s*[:=]?\s*)?([\d\s\u00a0]+[.,]\d{2})(?:\s*(?:MAD|EUR|USD|DH|DHS))?\s*"
            r"(?:\|\s*(?:TVA\s*[:=]?\s*)?(\d{1,2}(?:[.,]\d{1,2})?)\s*%\s*)?"
            r"\|\s*(?:Total(?:\s*HT)?\s*[:=]?\s*)?([\d\s\u00a0]+[.,]\d{2})",
            re.IGNORECASE,
        )
        formula_pattern = re.compile(
            r"^\s*(?:[-•*]|\d+[.)])?\s*([^\n\r:|]{3,85}?)\s*[:\-]\s*"
            r"(\d+(?:[.,]\d{1,3})?)\s*[x×*]\s*([\d\s\u00a0]+[.,]\d{2})\s*=\s*([\d\s\u00a0]+[.,]\d{2})",
            re.IGNORECASE,
        )
        spaced_pattern = re.compile(
            r"^\s*(?:[-•*]|\d+[.)])?\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9 '\-/(),.]{3,75}?)\s{2,}"
            r"(\d+(?:[.,]\d{1,3})?)\s+"
            r"([\d\u00a0]+[.,]\d{2})\s+"
            r"(?:(\d{1,2}(?:[.,]\d{1,2})?)\s*%\s+)?"
            r"([\d\u00a0]+[.,]\d{2})\s*(?:MAD|EUR|USD|DH|DHS)?\s*$",
            re.IGNORECASE,
        )

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if len(line) < 8 or line.lower().startswith(excluded_prefixes):
                continue

            desc: Optional[str] = None
            qty_s: Optional[str] = None
            pu_s: Optional[str] = None
            tva_s: Optional[str] = None
            tot_s: Optional[str] = None

            m_pipe = pipe_pattern.match(line)
            if m_pipe:
                desc = m_pipe.group(1).strip()
                qty_s = _normalize_amount(m_pipe.group(2))
                pu_s = _normalize_amount(m_pipe.group(3))
                tva_s = _normalize_amount(m_pipe.group(4)) if m_pipe.group(4) else None
                tot_s = _normalize_amount(m_pipe.group(5))
            else:
                m_form = formula_pattern.match(line)
                if m_form:
                    desc = m_form.group(1).strip()
                    qty_s = _normalize_amount(m_form.group(2))
                    pu_s = _normalize_amount(m_form.group(3))
                    tot_s = _normalize_amount(m_form.group(4))
                else:
                    m_sp = spaced_pattern.match(line)
                    if m_sp:
                        desc = m_sp.group(1).strip()
                        qty_s = _normalize_amount(m_sp.group(2))
                        pu_s = _normalize_amount(m_sp.group(3))
                        tva_s = (
                            _normalize_amount(m_sp.group(4)) if m_sp.group(4) else None
                        )
                        tot_s = _normalize_amount(m_sp.group(5))

            if (
                desc
                and qty_s
                and pu_s
                and tot_s
                and not desc.lower().startswith(excluded_prefixes)
            ):
                items.append(
                    {
                        "description": desc,
                        "quantity": qty_s,
                        "unit_price_ht": pu_s,
                        "tva_rate": tva_s,
                        "line_total_ht": tot_s,
                        "confidence": 0.92,
                        "source_quote": line,
                    }
                )
        return items

    def _extract_rib(self, text: str) -> dict[str, Any]:
        sep = r"(?:[ \t]{0,4}[:\-])?[ \t]{0,4}"
        req_sep = r"[ \t]{0,4}[:\-][ \t]{0,4}"
        holder, holder_q = self._find(
            r"(?:Titulaire(?:[ \t]{1,4}du[ \t]{1,4}compte)?)"
            + req_sep
            + r"([^\n\r]{1,120})",
            text,
        )
        if not holder:
            holder, holder_q = self._extract_vendor(text)
        bank, bank_q = self._find(
            r"(?:Banque|Établissement|Etablissement)" + req_sep + r"([^\n\r]{1,120})",
            text,
        )
        iban, iban_q = self._extract_iban(text)
        bic, bic_q = self._find(
            r"(?:BIC|SWIFT|BIC[ \t]{0,2}/[ \t]{0,2}SWIFT)"
            + sep
            + r"([A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)",
            text,
        )
        rib_key, rib_q = self._find(
            r"(?:Clé[ \t]{1,4}RIB|Cle[ \t]{1,4}RIB)" + sep + r"(\d{2})", text
        )
        dom, dom_q = self._find(
            r"(?:Domiciliation|Agence)" + req_sep + r"([^\n\r]{1,120})", text
        )
        currency, cur_q = self._extract_currency(text)
        return {
            "account_holder": _field(holder, holder_q),
            "bank_name": _field(bank, bank_q),
            "iban": _field(iban, iban_q),
            "bic": _field(bic.upper() if bic else None, bic_q),
            "rib_key": _field(rib_key, rib_q),
            "domiciliation": _field(dom, dom_q),
            "currency": _field(currency, cur_q),
        }

    def _extract_attestation(self, text: str) -> dict[str, Any]:
        sep = r"(?:[ \t]{0,4}[:\-])?[ \t]{0,4}"
        req_sep = r"[ \t]{0,4}[:\-][ \t]{0,4}"
        date_pat = r"(\d{2}[/\-.]\d{2}[/\-.]\d{4}|\d{4}-\d{2}-\d{2})"
        att_type, att_q = self._find(
            r"(ATTESTATION[ \t]{1,4}DE[ \t]{1,4}[^\n\r]{4,55}|CERTIFICAT[ \t]{1,4}DE[ \t]{1,4}[^\n\r]{4,55})",
            text,
        )
        cert_no, cert_q = self._find(
            r"(?:Certificat(?:[ \t]{0,4}N[°oº]?)?|Attestation(?:[ \t]{0,4}N[°oº]?)?|Référence)"
            + sep
            + r"([A-Z0-9][A-Z0-9\-/]{3,28})",
            text,
        )
        vendor, vendor_q = self._extract_vendor(text)
        tax_id, tax_q = self._extract_tax_id(text)
        authority, auth_q = self._find(
            r"(?:Autorité[ \t]{1,4}émettrice|Organisme(?:[ \t]{1,4}émetteur)?|Délivré[ \t]{1,4}par)"
            + req_sep
            + r"([^\n\r]{1,120})",
            text,
        )
        iss_raw, iss_q = self._find(
            r"(?:Date[ \t]{1,4}d['’]émission|Délivré(?:e)?[ \t]{1,4}le|Date[ \t]{1,4}de[ \t]{1,4}délivrance)"
            + sep
            + date_pat,
            text,
        )
        exp_raw, exp_q = self._find(
            r"(?:Date[ \t]{1,4}d['’]expiration|Valable[ \t]{1,4}jusqu['’]au|Fin[ \t]{1,4}de[ \t]{1,4}validité|Expire[ \t]{1,4}le)"
            + sep
            + date_pat,
            text,
        )
        return {
            "attestation_type": _field(att_type, att_q),
            "certificate_number": _field(cert_no, cert_q),
            "vendor_name": _field(vendor, vendor_q),
            "vendor_tax_id": _field(tax_id, tax_q),
            "issuing_authority": _field(authority, auth_q),
            "issue_date": _field(_normalize_date(iss_raw) if iss_raw else None, iss_q),
            "expiry_date": _field(_normalize_date(exp_raw) if exp_raw else None, exp_q),
        }


def locate_quote_bbox(
    quote_str: str,
    val_str: str,
    ocr_blocks: Optional[list[OCRBlock]],
) -> tuple[Optional[list[float]], Optional[int], Optional[float]]:
    """Localise les coordonnées normalisées [x0, y0, x1, y1] et la page d'un champ à partir des blocs OCR."""
    if not ocr_blocks:
        return None, None, None

    valid_blocks = [b for b in ocr_blocks if b.text and b.norm_bbox is not None]
    if not valid_blocks:
        return None, None, None

    # Regrouper les blocs appartenant à une même ligne visuelle sur chaque page
    by_page_y = sorted(valid_blocks, key=lambda b: (b.page, b.norm_bbox[1], b.norm_bbox[0]))  # type: ignore[index]
    grouped_lines: list[list[OCRBlock]] = []
    cur_group: list[OCRBlock] = [by_page_y[0]]
    cur_page = by_page_y[0].page
    cur_y = by_page_y[0].norm_bbox[1]  # type: ignore[index]

    for blk in by_page_y[1:]:
        ny = blk.norm_bbox[1]  # type: ignore[index]
        if blk.page == cur_page and abs(ny - cur_y) <= 0.018:
            cur_group.append(blk)
        else:
            grouped_lines.append(sorted(cur_group, key=lambda b: b.norm_bbox[0]))  # type: ignore[index]
            cur_group = [blk]
            cur_page = blk.page
            cur_y = ny
    grouped_lines.append(sorted(cur_group, key=lambda b: b.norm_bbox[0]))  # type: ignore[index]

    q_low = (quote_str or "").strip().lower()
    v_low = (val_str or "").strip().lower()
    best_score = 0.0
    best_group: Optional[list[OCRBlock]] = None

    for grp in grouped_lines:
        line_text = " ".join(b.text for b in grp).lower()
        score = 0.0
        if q_low and q_low in line_text:
            score = 100.0
        elif v_low and len(v_low) >= 3 and v_low in line_text:
            score = 92.0
        else:
            q_score = fuzz.partial_ratio(q_low, line_text) if q_low else 0.0
            v_score = fuzz.partial_ratio(v_low, line_text) if len(v_low) >= 3 else 0.0
            score = max(q_score, v_score * 0.95)

        if score > best_score:
            best_score = score
            best_group = grp

    if best_group is None or best_score < 68.0:
        return None, None, None

    # Restreindre aux tokens pertinents si la ligne contient plusieurs colonnes indépendantes
    target_ref = q_low or v_low
    sub_blocks = [
        b
        for b in best_group
        if b.text.lower() in target_ref or (v_low and v_low in b.text.lower())
    ]
    chosen = sub_blocks if sub_blocks else best_group

    x0 = round(min(b.norm_bbox[0] for b in chosen), 4)  # type: ignore[index]
    y0 = round(min(b.norm_bbox[1] for b in chosen), 4)  # type: ignore[index]
    x1 = round(max(b.norm_bbox[2] for b in chosen), 4)  # type: ignore[index]
    y1 = round(max(b.norm_bbox[3] for b in chosen), 4)  # type: ignore[index]
    avg_conf = sum(b.confidence for b in chosen) / len(chosen)
    return [x0, y0, x1, y1], chosen[0].page, avg_conf


def calibrate_field_confidences(
    payload: dict[str, Any],
    ocr_text: str,
    ocr_blocks: Optional[list[OCRBlock]] = None,
    mean_ocr_conf: float = 0.90,
    vision_mode: bool = False,
) -> tuple[dict[str, Any], float]:
    """Recalcule la confiance locale et ancre les bbox normalisées de chaque champ et ligne de tableau."""
    calibrated: dict[str, Any] = {}
    non_null_scores: list[float] = []

    for field_name, field_obj in payload.items():
        if field_name == "line_items":
            calibrated_items: list[dict[str, Any]] = []
            if isinstance(field_obj, list):
                for raw_item in field_obj:
                    if not isinstance(raw_item, dict) or not raw_item.get(
                        "description"
                    ):
                        continue
                    i_quote = str(
                        raw_item.get("source_quote") or raw_item.get("description")
                    ).strip()
                    i_conf = float(raw_item.get("confidence", 0.90) or 0.90)
                    i_bbox = raw_item.get("bbox")
                    i_page = raw_item.get("page")
                    if not (isinstance(i_bbox, list) and len(i_bbox) == 4):
                        g_bbox, g_page, _ = locate_quote_bbox(
                            i_quote,
                            str(raw_item.get("line_total_ht") or ""),
                            ocr_blocks,
                        )
                        i_bbox = g_bbox
                        if i_page is None:
                            i_page = g_page if g_page is not None else 0
                    calibrated_items.append(
                        {
                            "description": str(raw_item["description"]).strip(),
                            "quantity": raw_item.get("quantity", "1.00"),
                            "unit_price_ht": raw_item.get("unit_price_ht", "0.00"),
                            "tva_rate": raw_item.get("tva_rate"),
                            "line_total_ht": raw_item.get("line_total_ht", "0.00"),
                            "confidence": round(max(0.0, min(1.0, i_conf)), 4),
                            "source_quote": i_quote,
                            "bbox": i_bbox,
                            "page": i_page if i_page is not None else 0,
                        }
                    )
            calibrated["line_items"] = calibrated_items
            continue

        if not isinstance(field_obj, dict):
            calibrated[field_name] = {
                "value": None,
                "confidence": 0.0,
                "source_quote": None,
            }
            continue

        val = field_obj.get("value")
        quote = field_obj.get("source_quote")
        raw_conf = float(field_obj.get("confidence", 0.0) or 0.0)

        if val is None:
            calibrated[field_name] = {
                "value": None,
                "confidence": 0.0,
                "source_quote": None,
            }
            continue

        quote_str = str(quote or val).strip()
        if ocr_text and quote_str:
            match_ratio = (
                fuzz.partial_ratio(quote_str.lower(), ocr_text.lower()) / 100.0
            )
        else:
            match_ratio = 0.0

        # Protection anti-hallucination (assouplie en mode VLM lorsque l'image compense un OCR dégradé/vide)
        if not vision_mode:
            if match_ratio < 0.55 and str(val).lower() not in (ocr_text or "").lower():
                calibrated[field_name] = {
                    "value": None,
                    "confidence": 0.0,
                    "source_quote": None,
                }
                continue
        elif ocr_text and match_ratio < 0.35 and raw_conf < 0.65:
            calibrated[field_name] = {
                "value": None,
                "confidence": 0.0,
                "source_quote": None,
            }
            continue

        grounded_bbox, grounded_page, block_conf = locate_quote_bbox(
            quote_str, str(val), ocr_blocks
        )
        local_ocr_conf = block_conf if block_conf is not None else mean_ocr_conf

        if not ocr_text and vision_mode:
            agg_conf = round(max(0.0, min(1.0, 0.88 * raw_conf)), 4)
        else:
            agg_conf = round(
                max(
                    0.0,
                    min(
                        1.0,
                        0.45 * raw_conf + 0.35 * match_ratio + 0.20 * local_ocr_conf,
                    ),
                ),
                4,
            )

        existing_bbox = field_obj.get("bbox")
        final_bbox = (
            existing_bbox
            if (isinstance(existing_bbox, list) and len(existing_bbox) == 4)
            else grounded_bbox
        )
        final_page = (
            field_obj.get("page")
            if field_obj.get("page") is not None
            else grounded_page
        )

        field_out: dict[str, Any] = {
            "value": val,
            "confidence": agg_conf,
            "source_quote": quote_str,
        }
        if final_bbox is not None:
            field_out["bbox"] = final_bbox
        if final_page is not None:
            field_out["page"] = final_page

        calibrated[field_name] = field_out
        non_null_scores.append(agg_conf)

    s_llm = (
        round(sum(non_null_scores) / len(non_null_scores), 4)
        if non_null_scores
        else 0.0
    )
    return calibrated, s_llm


def serialize_validated_model(validated: BaseModel) -> dict[str, Any]:
    """Sérialise un schéma Pydantic v2 en dictionnaire JSONB propre (Decimal -> str, date -> ISO str)."""
    dumped = validated.model_dump(exclude_none=False)
    for key, field_obj in dumped.items():
        if key == "line_items" and isinstance(field_obj, list):
            for item in field_obj:
                if isinstance(item, dict):
                    for dec_key in (
                        "quantity",
                        "unit_price_ht",
                        "tva_rate",
                        "line_total_ht",
                    ):
                        dv = item.get(dec_key)
                        if isinstance(dv, Decimal):
                            item[dec_key] = f"{dv:.2f}"
            continue

        if isinstance(field_obj, dict):
            if field_obj.get("bbox") is None:
                field_obj.pop("bbox", None)
            if field_obj.get("page") is None:
                field_obj.pop("page", None)
            if field_obj.get("value") is not None:
                v = field_obj["value"]
                if isinstance(v, Decimal):
                    field_obj["value"] = f"{v:.2f}"
                elif isinstance(v, date):
                    field_obj["value"] = v.isoformat()
    return dumped


class StructuredExtractor:
    """Orchestrateur multimodal Vision + OCR validé par contrat Pydantic v2."""

    def __init__(
        self,
        backend: str = "ollama",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-2.5-flash",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5:7b",
        ollama_vlm_model: str = "qwen2.5vl:7b",
        ollama_timeout: float = 25.0,
        vlm_enabled: bool = True,
        allow_regex_fallback: bool = True,
    ) -> None:
        self.backend = (backend or "ollama").strip().lower()
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.ollama_vlm_model = ollama_vlm_model
        self.ollama_timeout = ollama_timeout
        self.vlm_enabled = vlm_enabled
        self.allow_regex_fallback = allow_regex_fallback
        self.regex_baseline = RegexSpacyExtractor()

    def _build_provider(self) -> Optional[LLMProvider]:
        if self.backend == "gemini":
            return GeminiLLMProvider(
                api_key=self.gemini_api_key, model=self.gemini_model
            )
        if self.backend == "ollama":
            return OllamaLLMProvider(
                base_url=self.ollama_base_url,
                model=self.ollama_model,
                vlm_model=self.ollama_vlm_model if self.vlm_enabled else None,
                timeout=self.ollama_timeout,
            )
        return None

    def extract(
        self,
        doc_type: str,
        ocr_text: str,
        ocr_blocks: Optional[list[OCRBlock]] = None,
        mean_ocr_conf: float = 0.90,
        images_png: Optional[list[bytes]] = None,
        few_shot_prompt: Optional[str] = None,
    ) -> ExtractionOutput:
        schema_cls = SCHEMA_MAP.get(doc_type)
        if schema_cls is None:
            return ExtractionOutput(data={}, llm_confidence=0.0, model_version="none")

        raw_payload: Optional[dict[str, Any]] = None
        model_version = self.regex_baseline.model_version
        used_vision = False

        provider = self._build_provider()
        if provider is not None:
            vlm_images = images_png if self.vlm_enabled else None
            fs_section = (
                f"\n\n{few_shot_prompt.strip()}"
                if few_shot_prompt and few_shot_prompt.strip()
                else ""
            )
            try:
                raw_payload = provider.generate_structured(
                    system_prompt=EXTRACTION_SYSTEM_PROMPT,
                    user_prompt=(
                        f"Type de document : {doc_type}{fs_section}\n\n"
                        f"Texte OCR d'appui du document à extraire :\n{ocr_text}"
                    ),
                    json_schema=schema_cls.model_json_schema(),
                    images_png=vlm_images,
                )
                model_version = provider.model_version
                used_vision = bool(vlm_images) and "-vlm:" in model_version
            except Exception:
                if not self.allow_regex_fallback:
                    raise
                raw_payload = None

        if raw_payload is None:
            raw_payload = self.regex_baseline.extract(doc_type, ocr_text)
            model_version = self.regex_baseline.model_version

        calibrated_payload, s_llm = calibrate_field_confidences(
            raw_payload,
            ocr_text=ocr_text,
            ocr_blocks=ocr_blocks,
            mean_ocr_conf=mean_ocr_conf,
            vision_mode=used_vision,
        )
        validated = schema_cls.model_validate(calibrated_payload)
        serialized = serialize_validated_model(validated)
        return ExtractionOutput(
            data=serialized,
            llm_confidence=s_llm,
            model_version=model_version,
        )
