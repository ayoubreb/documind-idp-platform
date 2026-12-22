"""Générateur documentaire francophone sans fuite pour DocuMind AI.

Fonctionnalités principales :
1. Référentiel de 55 fournisseurs fictifs réalistes (Faker fr_FR + ICE/RC/IF/CNSS/RIB/IBAN MA Modulo 97).
2. Partitionnement strict en amont des `vendor_ice` et `template_id` par split (`train`, `val`, `test`)
   et par blocs `cv_group_id` dans `train` (`train_0`..`train_{K-1}`) : zéro fuite fournisseur ou gabarit.
3. Corpus équilibré 100 % francophone sur 5 classes : `FACTURE`, `BON_COMMANDE`, `RIB`, `ATTESTATION`, `AUTRE`
   (incluant devis, bons de livraison, contrats, courriers, relevés bancaires, CGV).
4. 20 gabarits HTML/CSS distincts (1 à 2 pages) rendus en PDF via WeasyPrint ou PyMuPDF Story.
5. Dégradation réaliste OpenCV + extraction OCR via `get_ocr_engine("paddle")` avec parallélisme `--workers`
   et reprise incrémentale (skip si le fichier `.txt` OCR existe déjà).
6. Option `--include-hf-french-invoices` mappant les splits natifs de `N-Mehdi/french-invoices-synth`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import html
import os
from pathlib import Path
import random
import sys
from typing import Any, Optional

import cv2
from faker import Faker
import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DATASET_CLASSES: tuple[str, ...] = (
    "FACTURE",
    "BON_COMMANDE",
    "RIB",
    "ATTESTATION",
    "AUTRE",
)

MOROCCAN_BANKS: tuple[tuple[str, str, str], ...] = (
    ("Attijariwafa Bank", "007", "BCMAMAMC"),
    ("Banque Populaire", "101", "BCPOMAMC"),
    ("BMCE Bank of Africa", "011", "BMCEMAMC"),
    ("CIH Bank", "230", "CIHMMAMC"),
    ("Société Générale Maroc", "022", "SGMBMAMC"),
    ("Crédit du Maroc", "021", "CDMCMAMC"),
    ("BMCI Groupe BNP Paribas", "013", "BMCIMAMC"),
)

MOROCCAN_CITIES: tuple[tuple[str, str], ...] = (
    ("Casablanca", "780"),
    ("Rabat", "810"),
    ("Tanger", "640"),
    ("Marrakech", "450"),
    ("Agadir", "010"),
    ("Fès", "270"),
    ("Kénitra", "330"),
)

FRENCH_SERVICES: tuple[tuple[str, float, float], ...] = (
    ("Prestation d'intégration ERP & connecteurs comptables", 4500.0, 12000.0),
    ("Maintenance préventive infrastructure réseau & serveurs", 1800.0, 6500.0),
    ("Fourniture matériel informatique et postes de travail", 3200.0, 18500.0),
    ("Transport et logistique palettisée inter-sites", 950.0, 4800.0),
    ("Audit de conformité fiscale et revue analytique", 2500.0, 9000.0),
    ("Licence logicielle annuelle & support applicatif N2/N3", 2200.0, 14000.0),
    ("Travaux d'aménagement électrique et câblage certifié", 3800.0, 22000.0),
    ("Fournitures de bureau et consommables d'impression", 450.0, 2600.0),
)


@dataclass(frozen=True)
class VendorProfile:
    vendor_ice: str
    company_name: str
    rc: str
    if_code: str
    cnss: str
    rib_24: str
    iban: str
    bic: str
    bank_name: str
    city: str
    address: str
    email: str
    phone: str
    split: str
    cv_group_id: str


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    split: str
    cv_group_id: str
    primary_color: str
    accent_color: str
    font_family: str
    logo_pos: str  # left | right | center | banner | minimal
    table_style: str  # full-grid | horizontal | zebra | borderless | boxed
    col_order: str  # std | reversed | compact
    two_pages: bool


def build_valid_iban(country: str, bban: str) -> str:
    """Calcule la clé ISO 13616 Modulo 97 exacte pour produire un IBAN valide."""
    clean_bban = "".join(ch for ch in bban.upper() if ch.isalnum())
    rearranged = f"{clean_bban}{country.upper()}00"
    digits = "".join(
        ch if ch.isdigit() else str(ord(ch) - ord("A") + 10) for ch in rearranged
    )
    check = 98 - (int(digits) % 97)
    return f"{country.upper()}{check:02d}{clean_bban}"


def build_moroccan_rib_24(bank_code: str, city_code: str, rng: random.Random) -> str:
    """Génère un RIB marocain de 24 chiffres avec clé RIB cohérente Modulo 97."""
    account = "".join(str(rng.randint(0, 9)) for _ in range(16))
    prefix22 = f"{bank_code}{city_code}{account}"
    key = 97 - (int(f"{prefix22}00") % 97)
    rib = f"{prefix22}{key:02d}"
    assert len(rib) == 24 and rib.isdigit()
    return rib


def generate_vendors(
    num_vendors: int = 55,
    cv_folds: int = 5,
    seed: int = 42,
) -> list[VendorProfile]:
    """Génère `num_vendors` fournisseurs marocains et les assigne aux splits avant toute génération."""
    if num_vendors < cv_folds + 4:
        raise ValueError(f"num_vendors ({num_vendors}) doit être >= cv_folds + 4")

    rng = random.Random(seed)
    fake = Faker("fr_FR")
    fake.seed_instance(seed)

    # Répartition ~64% train, ~18% val, ~18% test avec au moins 2 fournisseurs en val et test
    n_val = max(2, round(num_vendors * 0.18))
    n_test = max(2, round(num_vendors * 0.18))
    n_train = num_vendors - n_val - n_test

    assignments: list[tuple[str, str]] = []
    for idx in range(n_train):
        assignments.append(("train", f"train_{idx % cv_folds}"))
    for _ in range(n_val):
        assignments.append(("val", "val"))
    for _ in range(n_test):
        assignments.append(("test", "test"))
    rng.shuffle(assignments)

    seen_ices: set[str] = set()
    vendors: list[VendorProfile] = []
    legal_forms = ("SARL", "SAS", "SA", "SARL AU", "SNC")

    for idx in range(num_vendors):
        while True:
            ice = f"00{rng.randint(1000000, 9999999)}{rng.randint(10, 99)}00{rng.randint(10, 99)}"
            if len(ice) == 15 and ice not in seen_ices:
                seen_ices.add(ice)
                break

        city, city_code = MOROCCAN_CITIES[idx % len(MOROCCAN_CITIES)]
        bank_name, bank_code, bic = MOROCCAN_BANKS[(idx * 3 + rng.randint(0, 2)) % len(MOROCCAN_BANKS)]
        rib_24 = build_moroccan_rib_24(bank_code, city_code, rng)
        iban = build_valid_iban("MA", rib_24)
        base_name = fake.company().upper().replace(",", "")
        company_name = f"{base_name} {rng.choice(legal_forms)}"
        split_name, cv_group_id = assignments[idx]

        vendors.append(
            VendorProfile(
                vendor_ice=ice,
                company_name=company_name,
                rc=f"RC {city} {rng.randint(100000, 999999)}",
                if_code=str(rng.randint(10000000, 99999999)),
                cnss=str(rng.randint(1000000, 99999999)),
                rib_24=rib_24,
                iban=iban,
                bic=bic,
                bank_name=bank_name,
                city=city,
                address=f"{rng.randint(12, 240)} {fake.street_name()}, {city}",
                email=f"comptabilite.{idx:02d}@{fake.domain_name()}",
                phone=f"+212 5{rng.randint(20, 39)}-{rng.randint(100000, 999999)}",
                split=split_name,
                cv_group_id=cv_group_id,
            )
        )
    return vendors


def build_template_specs(cv_folds: int = 5, seed: int = 42) -> list[TemplateSpec]:
    """Définit 20 gabarits HTML/CSS distincts répartis sans intersection entre blocs train/val/test."""
    rng = random.Random(seed + 101)
    palettes = [
        ("#12355b", "#e8eef5"),
        ("#1f4e43", "#eaf4f0"),
        ("#5b1f31", "#f7ecef"),
        ("#222831", "#eeeeee"),
        ("#1b3b6f", "#edf2fb"),
        ("#4a3f35", "#f6f1eb"),
        ("#0f4c5c", "#e6f2f5"),
        ("#3d2c5e", "#f1edf7"),
        ("#2d4059", "#edf0f5"),
        ("#523a28", "#f7f3ef"),
    ]
    fonts = [
        "Helvetica, Arial, sans-serif",
        "Georgia, 'Times New Roman', serif",
        "'Courier New', monospace",
    ]
    logos = ("left", "right", "center", "banner", "minimal")
    table_styles = ("full-grid", "horizontal", "zebra", "borderless", "boxed")
    col_orders = ("std", "reversed", "compact")

    # 20 gabarits : 10 train (2 par bloc CV), 5 val, 5 test
    assignments: list[tuple[str, str]] = []
    for k in range(cv_folds):
        assignments.extend([("train", f"train_{k}"), ("train", f"train_{k}")])
    assignments.extend([("val", "val")] * 5)
    assignments.extend([("test", "test")] * 5)
    rng.shuffle(assignments)

    specs: list[TemplateSpec] = []
    for i, (split_name, group_id) in enumerate(assignments):
        primary, accent = palettes[i % len(palettes)]
        specs.append(
            TemplateSpec(
                template_id=f"tpl_{i + 1:02d}",
                split=split_name,
                cv_group_id=group_id,
                primary_color=primary,
                accent_color=accent,
                font_family=fonts[i % len(fonts)],
                logo_pos=logos[i % len(logos)],
                table_style=table_styles[(i * 2) % len(table_styles)],
                col_order=col_orders[i % len(col_orders)],
                two_pages=(i % 3 == 0),
            )
        )
    return specs


def _table_css(style_name: str, primary: str, accent: str) -> str:
    if style_name == "full-grid":
        return (
            f"table.items {{ width:100%; border-collapse:collapse; margin-top:12px; }}"
            f"table.items th {{ background:{primary}; color:#fff; padding:6px; border:1px solid {primary}; text-align:left; font-size:10px; }}"
            f"table.items td {{ padding:6px; border:1px solid #cbd5e1; font-size:10px; }}"
        )
    if style_name == "zebra":
        return (
            f"table.items {{ width:100%; border-collapse:collapse; margin-top:12px; }}"
            f"table.items th {{ background:{primary}; color:#fff; padding:6px; text-align:left; font-size:10px; }}"
            f"table.items tr:nth-child(even) td {{ background:{accent}; }}"
            f"table.items td {{ padding:6px; border-bottom:1px solid #e2e8f0; font-size:10px; }}"
        )
    if style_name == "horizontal":
        return (
            f"table.items {{ width:100%; border-collapse:collapse; margin-top:12px; }}"
            f"table.items th {{ border-bottom:2px solid {primary}; color:{primary}; padding:6px; text-align:left; font-size:10px; }}"
            f"table.items td {{ padding:6px; border-bottom:1px solid #cbd5e1; font-size:10px; }}"
        )
    if style_name == "boxed":
        return (
            f"table.items {{ width:100%; border-collapse:collapse; margin-top:12px; border:2px solid {primary}; }}"
            f"table.items th {{ background:{accent}; color:{primary}; padding:6px; border-bottom:1px solid {primary}; text-align:left; font-size:10px; }}"
            f"table.items td {{ padding:6px; border-bottom:1px solid #ddd; font-size:10px; }}"
        )
    return (
        f"table.items {{ width:100%; border-collapse:collapse; margin-top:12px; }}"
        f"table.items th {{ color:{primary}; padding:6px 4px; text-align:left; font-size:10px; }}"
        f"table.items td {{ padding:5px 4px; font-size:10px; }}"
    )


def _header_html(tpl: TemplateSpec, vendor: VendorProfile, doc_title: str, doc_ref: str) -> str:
    vname = html.escape(vendor.company_name)
    vaddr = html.escape(vendor.address)
    title_esc = html.escape(doc_title)
    ref_esc = html.escape(doc_ref)
    meta = f"ICE : {vendor.vendor_ice} | {html.escape(vendor.rc)} | IF : {vendor.if_code} | CNSS : {vendor.cnss}"
    badge = f"<span style='display:inline-block;padding:4px 8px;background:{tpl.primary_color};color:#fff;font-weight:bold;font-size:11px;'>{vname[:18]}</span>"

    if tpl.logo_pos == "banner":
        return (
            f"<div style='background:{tpl.primary_color};color:#fff;padding:14px;margin-bottom:14px;'>"
            f"<div style='font-size:16px;font-weight:bold;'>{title_esc} — {ref_esc}</div>"
            f"<div style='font-size:11px;margin-top:4px;'>{vname} | {vaddr}</div>"
            f"<div style='font-size:9px;margin-top:2px;'>{meta}</div>"
            f"</div>"
        )
    if tpl.logo_pos == "right":
        return (
            f"<table style='width:100%;border-bottom:2px solid {tpl.primary_color};margin-bottom:12px;'><tr>"
            f"<td style='vertical-align:top;'><div style='font-size:16px;font-weight:bold;color:{tpl.primary_color};'>{title_esc}</div>"
            f"<div style='font-size:11px;'>Référence : {ref_esc}</div></td>"
            f"<td style='text-align:right;vertical-align:top;'>{badge}<div style='font-size:10px;margin-top:4px;'>{vaddr}</div>"
            f"<div style='font-size:9px;'>{meta}</div></td>"
            f"</tr></table>"
        )
    if tpl.logo_pos == "center":
        return (
            f"<div style='text-align:center;border-bottom:1px solid {tpl.primary_color};padding-bottom:10px;margin-bottom:12px;'>"
            f"{badge}<div style='font-size:16px;font-weight:bold;color:{tpl.primary_color};margin-top:6px;'>{title_esc} ({ref_esc})</div>"
            f"<div style='font-size:10px;'>{vaddr} — {html.escape(vendor.phone)}</div>"
            f"<div style='font-size:9px;color:#475569;'>{meta}</div>"
            f"</div>"
        )
    if tpl.logo_pos == "minimal":
        return (
            f"<div style='margin-bottom:12px;border-left:4px solid {tpl.primary_color};padding-left:10px;'>"
            f"<div style='font-size:15px;font-weight:bold;'>{title_esc} — {ref_esc}</div>"
            f"<div style='font-size:10px;'>Émetteur : {vname} | {vaddr}</div>"
            f"<div style='font-size:9px;'>{meta}</div>"
            f"</div>"
        )
    # left
    return (
        f"<table style='width:100%;background:{tpl.accent_color};padding:10px;margin-bottom:12px;'><tr>"
        f"<td style='vertical-align:top;'>{badge}<div style='font-size:10px;margin-top:4px;'>{vaddr}</div><div style='font-size:9px;'>{meta}</div></td>"
        f"<td style='text-align:right;vertical-align:top;'><div style='font-size:16px;font-weight:bold;color:{tpl.primary_color};'>{title_esc}</div>"
        f"<div style='font-size:11px;'>N° {ref_esc}</div></td>"
        f"</tr></table>"
    )


def _format_items_table(tpl: TemplateSpec, items: list[tuple[str, int, float]]) -> str:
    if tpl.col_order == "reversed":
        headers = "<tr><th>Total HT (MAD)</th><th>PU HT</th><th>Qté</th><th>Désignation</th></tr>"
        rows = "".join(
            f"<tr><td>{qty * pu:,.2f}</td><td>{pu:,.2f}</td><td>{qty}</td><td>{html.escape(desc)}</td></tr>"
            for desc, qty, pu in items
        )
    elif tpl.col_order == "compact":
        headers = "<tr><th>Réf.</th><th>Description de la ligne</th><th>Qté × PU HT</th><th>Montant HT</th></tr>"
        rows = "".join(
            f"<tr><td>ART-{i + 101}</td><td>{html.escape(desc)}</td><td>{qty} × {pu:,.2f}</td><td>{qty * pu:,.2f} MAD</td></tr>"
            for i, (desc, qty, pu) in enumerate(items)
        )
    else:
        headers = "<tr><th>Désignation</th><th>Qté</th><th>Prix unitaire HT</th><th>Montant HT</th></tr>"
        rows = "".join(
            f"<tr><td>{html.escape(desc)}</td><td>{qty}</td><td>{pu:,.2f} MAD</td><td>{qty * pu:,.2f} MAD</td></tr>"
            for desc, qty, pu in items
        )
    return f"<table class='items'><thead>{headers}</thead><tbody>{rows}</tbody></table>"


def _build_document_html(
    label: str,
    vendor: VendorProfile,
    tpl: TemplateSpec,
    doc_index: int,
    rng: random.Random,
    buyer_name: str,
) -> str:
    issue_date = date(2026, 1, 15) + timedelta(days=rng.randint(0, 320))
    due_date = issue_date + timedelta(days=rng.choice([30, 45, 60]))
    expiry_date = issue_date + timedelta(days=rng.choice([90, 180, 365]))
    po_ref = f"PO-2026-{rng.randint(1000, 9999)}"
    tva_rate = rng.choice([0.10, 0.14, 0.20])

    n_lines = rng.randint(2, 4)
    chosen_services = rng.sample(FRENCH_SERVICES, n_lines)
    items: list[tuple[str, int, float]] = []
    for svc_name, lo, hi in chosen_services:
        qty = rng.randint(1, 5)
        pu = round(rng.uniform(lo, hi) / qty, 2)
        items.append((svc_name, qty, pu))
    total_ht = round(sum(q * p for _, q, p in items), 2)
    tva_amt = round(total_ht * tva_rate, 2)
    total_ttc = round(total_ht + tva_amt, 2)
    currency = rng.choice(["MAD", "MAD", "MAD", "EUR"])

    page2_extra = ""
    if tpl.two_pages:
        page2_extra = (
            "<!-- PAGE_BREAK -->"
            f"<h3 style='color:{tpl.primary_color};border-bottom:1px solid {tpl.primary_color};padding-bottom:4px;'>Annexe &amp; Mentions Réglementaires</h3>"
            f"<p style='font-size:10px;'>Document émis par {html.escape(vendor.company_name)} (ICE {vendor.vendor_ice}, IF {vendor.if_code}, CNSS {vendor.cnss}).</p>"
            f"<p style='font-size:10px;'>Conformément à la loi 69-21 relative aux délais de paiement, tout retard entraîne l'application de pénalités légales. Référence bancaire : {vendor.iban}.</p>"
        )

    if label == "FACTURE":
        ref = f"FAC-2026-{doc_index:04d}"
        title = rng.choice(["FACTURE COMMERCIALE", "FACTURE", "FACTURE D'ACOMPTE", "FACTURE DE PRESTATIONS"])
        header = _header_html(tpl, vendor, title, ref)
        body = (
            f"<div style='font-size:10px;margin-bottom:8px;'><b>Client facturé :</b> {html.escape(buyer_name)} | "
            f"<b>Date d'émission :</b> {issue_date.isoformat()} | <b>Échéance :</b> {due_date.isoformat()} | "
            f"<b>Réf. Bon de commande :</b> {po_ref}</div>"
            + _format_items_table(tpl, items)
            + f"<div style='margin-top:12px;text-align:right;font-size:11px;'>"
            f"<div>Total Hors Taxes (HT) : <b>{total_ht:,.2f} {currency}</b></div>"
            f"<div>TVA ({int(tva_rate * 100)}%) : <b>{tva_amt:,.2f} {currency}</b></div>"
            f"<div style='font-size:13px;color:{tpl.primary_color};margin-top:4px;'>Net à payer TTC : <b>{total_ttc:,.2f} {currency}</b></div>"
            f"</div>"
            f"<div style='margin-top:10px;font-size:9.5px;border-top:1px dashed #ccc;padding-top:6px;'>"
            f"Mode de règlement : Virement bancaire à {due_date.isoformat()} | Banque : {html.escape(vendor.bank_name)} | "
            f"IBAN : {vendor.iban} | BIC : {vendor.bic}</div>"
        )
    elif label == "BON_COMMANDE":
        ref = po_ref
        title = rng.choice(["BON DE COMMANDE", "ORDRE D'ACHAT OFFICIEL", "COMMANDE FOURNISSEUR"])
        header = _header_html(tpl, vendor, title, ref)
        body = (
            f"<div style='font-size:10px;margin-bottom:8px;'><b>Donneur d'ordre (Acheteur) :</b> {html.escape(buyer_name)} | "
            f"<b>Date de commande :</b> {issue_date.isoformat()} | <b>Livraison souhaitée :</b> {(issue_date + timedelta(days=14)).isoformat()}</div>"
            f"<div style='font-size:10px;margin-bottom:8px;'><b>Adresse de livraison :</b> Entrepôt Central, Zone Industrielle, {html.escape(vendor.city)} | "
            f"<b>Engagement budgétaire validé</b></div>"
            + _format_items_table(tpl, items)
            + f"<div style='margin-top:12px;font-size:11px;'>"
            f"Montant commandé HT : <b>{total_ht:,.2f} {currency}</b> | TVA estimée ({int(tva_rate * 100)}%) : {tva_amt:,.2f} | "
            f"Total engagé TTC : <b>{total_ttc:,.2f} {currency}</b></div>"
            f"<div style='margin-top:14px;font-size:10px;'>Signature Direction des Achats : Bon pour accord et exécution selon nos conditions d'achat.</div>"
        )
    elif label == "RIB":
        ref = f"RIB-{doc_index:04d}"
        title = rng.choice(["RELEVÉ D'IDENTITÉ BANCAIRE (RIB)", "COORDONNÉES BANCAIRES OFFICIELLES", "ATTESTATION DE RIB"])
        header = _header_html(tpl, vendor, title, ref)
        bank_code = vendor.rib_24[:3]
        city_code = vendor.rib_24[3:6]
        acct = vendor.rib_24[6:22]
        rib_key = vendor.rib_24[22:24]
        body = (
            f"<div style='font-size:11px;margin-bottom:10px;'>Le présent relevé certifie l'identité bancaire du titulaire ci-dessous pour tout virement national ou international :</div>"
            f"<table class='items'>"
            f"<tr><th>Titulaire du compte</th><td>{html.escape(vendor.company_name)}</td></tr>"
            f"<tr><th>Établissement bancaire</th><td>{html.escape(vendor.bank_name)} — Agence {html.escape(vendor.city)}</td></tr>"
            f"<tr><th>Code Banque / Guichet</th><td>{bank_code} / {city_code}</td></tr>"
            f"<tr><th>Numéro de compte / Clé RIB</th><td>{acct} — Clé : {rib_key}</td></tr>"
            f"<tr><th>RIB complet (24 chiffres)</th><td><b>{vendor.rib_24}</b></td></tr>"
            f"<tr><th>IBAN international</th><td><b>{vendor.iban}</b></td></tr>"
            f"<tr><th>Code BIC / SWIFT</th><td><b>{vendor.bic}</b></td></tr>"
            f"<tr><th>Devise du compte</th><td>{currency}</td></tr>"
            f"</table>"
            f"<div style='margin-top:12px;font-size:9.5px;'>Document délivré à {html.escape(vendor.city)} le {issue_date.isoformat()} pour valoir coordonnées de domiciliation bancaire.</div>"
        )
    elif label == "ATTESTATION":
        subtype = doc_index % 3
        ref = f"ATT-2026-{doc_index:04d}"
        if subtype == 0:
            title = "ATTESTATION DE RÉGULARITÉ FISCALE"
            org = "Direction Générale des Impôts (DGI)"
            legal_txt = (
                f"L'administration fiscale atteste que l'entreprise <b>{html.escape(vendor.company_name)}</b> "
                f"(ICE : {vendor.vendor_ice}, IF : {vendor.if_code}) est en situation fiscale régulière concernant ses déclarations et paiements TVA, IS et IR."
            )
        elif subtype == 1:
            title = "ATTESTATION DE VIGILANCE ET RÉGULARITÉ SOCIALE"
            org = "Caisse Nationale de Sécurité Sociale (CNSS)"
            legal_txt = (
                f"La CNSS certifie que l'employeur affilié sous le numéro <b>{vendor.cnss}</b> "
                f"(Société {html.escape(vendor.company_name)}, ICE : {vendor.vendor_ice}) a souscrit ses déclarations de salaires et acquitté ses cotisations sociales."
            )
        else:
            title = "ATTESTATION D'ASSURANCE RESPONSABILITÉ CIVILE"
            org = "Compagnie d'Assurances Agréée"
            legal_txt = (
                f"Nous attestons que la société <b>{html.escape(vendor.company_name)}</b> (ICE : {vendor.vendor_ice}) "
                f"est couverte par une police Responsabilité Civile Professionnelle en cours de validité pour ses marchés de prestations."
            )
        header = _header_html(tpl, vendor, title, ref)
        body = (
            f"<div style='font-size:10.5px;margin-bottom:10px;'><b>Organisme émetteur :</b> {org}</div>"
            f"<p style='font-size:11px;line-height:1.5;'>{legal_txt}</p>"
            f"<table class='items'>"
            f"<tr><th>Numéro de certificat</th><td>{ref}</td></tr>"
            f"<tr><th>Date de délivrance</th><td>{issue_date.isoformat()}</td></tr>"
            f"<tr><th>Valable jusqu'au (date d'expiration)</th><td><b>{expiry_date.isoformat()}</b></td></tr>"
            f"<tr><th>Statut de conformité</th><td>CONFORME / EN RÈGLE</td></tr>"
            f"</table>"
        )
    else:
        # Classe négative AUTRE : documents proches lexicalement (montants, TVA, dates, IBAN, ICE) sans être 1 des 4 classes cibles
        subtype = doc_index % 6
        if subtype == 0:
            ref = f"DEV-2026-{doc_index:04d}"
            title = "DEVIS / PROPOSITION COMMERCIALE"
            header = _header_html(tpl, vendor, title, ref)
            body = (
                f"<div style='font-size:10px;margin-bottom:8px;'>Proposition tarifaire valable 30 jours adressée à {html.escape(buyer_name)} (sans valeur comptable de facturation).</div>"
                + _format_items_table(tpl, items)
                + f"<div style='margin-top:10px;font-size:10.5px;'>Estimation HT : {total_ht:,.2f} {currency} | TVA indicative {int(tva_rate*100)}% : {tva_amt:,.2f} | Total estimé TTC : {total_ttc:,.2f} {currency}.</div>"
                f"<div style='font-size:9.5px;margin-top:8px;'>Pour acceptation du devis, merci de retourner ce document signé avec la mention Bon pour accord.</div>"
            )
        elif subtype == 1:
            ref = f"BL-2026-{doc_index:04d}"
            title = "BON DE LIVRAISON MARCHANDISES"
            header = _header_html(tpl, vendor, title, ref)
            rows = "".join(
                f"<tr><td>{html.escape(desc)}</td><td>{qty} colis</td><td>Livré conforme</td></tr>"
                for desc, qty, _ in items
            )
            body = (
                f"<div style='font-size:10px;margin-bottom:8px;'>Date d'expédition : {issue_date.isoformat()} | Réf. dossier : {po_ref} | Transporteur : Messagerie Nationale</div>"
                f"<table class='items'><thead><tr><th>Désignation colis</th><th>Quantité livrée</th><th>État réception</th></tr></thead><tbody>{rows}</tbody></table>"
                f"<div style='margin-top:12px;font-size:10px;'>Visa du magasinier réceptionnaire et date de déchargement sans réserve.</div>"
            )
        elif subtype == 2:
            ref = f"CTR-2026-{doc_index:04d}"
            title = "CONTRAT CADRE DE PRESTATION DE SERVICES"
            header = _header_html(tpl, vendor, title, ref)
            body = (
                f"<p style='font-size:10.5px;'>Entre les soussignés : <b>{html.escape(buyer_name)}</b> (le Client) et <b>{html.escape(vendor.company_name)}</b> (ICE {vendor.vendor_ice}, le Prestataire).</p>"
                f"<p style='font-size:10px;'><b>Article 1 - Objet :</b> Le présent contrat définit les obligations juridiques et SLA pour un plafond annuel indicatif de {total_ttc:,.2f} {currency} TTC.</p>"
                f"<p style='font-size:10px;'><b>Article 2 - Durée et Résiliation :</b> Contrat conclu à compter du {issue_date.isoformat()} jusqu'au {expiry_date.isoformat()} avec préavis de 60 jours.</p>"
                f"<p style='font-size:10px;'><b>Article 3 - Juridiction :</b> Tribunal de Commerce de {html.escape(vendor.city)}.</p>"
            )
        elif subtype == 3:
            ref = f"COUR-2026-{doc_index:04d}"
            title = "COURRIER DE RELANCE & CORRESPONDANCE"
            header = _header_html(tpl, vendor, title, ref)
            body = (
                f"<div style='font-size:10px;margin-bottom:10px;'>À l'attention de la Direction Financière — {html.escape(buyer_name)}</div>"
                f"<p style='font-size:10.5px;'>Madame, Monsieur,</p>"
                f"<p style='font-size:10.5px;'>Nous vous prions de bien vouloir vérifier l'état de notre compte client arrêté au {issue_date.isoformat()} pour un solde ouvert de {total_ttc:,.2f} {currency} TTC.</p>"
                f"<p style='font-size:10px;'>Si votre règlement par virement vers notre banque ({html.escape(vendor.bank_name)}) a déjà été exécuté, veuillez ne pas tenir compte de cette lettre.</p>"
            )
        elif subtype == 4:
            ref = f"REL-2026-{doc_index:04d}"
            title = "EXTRAIT DE RELEVÉ DE COMPTE BANCAIRE MENSUEL"
            header = _header_html(tpl, vendor, title, ref)
            body = (
                f"<div style='font-size:10px;margin-bottom:8px;'>Période : du {(issue_date - timedelta(days=30)).isoformat()} au {issue_date.isoformat()} | Compte : {vendor.iban}</div>"
                f"<table class='items'><thead><tr><th>Date valeur</th><th>Libellé opération</th><th>Débit</th><th>Crédit</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{issue_date.isoformat()}</td><td>VIR SEPA RECU CLIENT {po_ref}</td><td>—</td><td>{total_ttc:,.2f}</td></tr>"
                f"<tr><td>{issue_date.isoformat()}</td><td>PRLV FRAIS TENUE DE COMPTE</td><td>120.00</td><td>—</td></tr>"
                f"<tr><td>{issue_date.isoformat()}</td><td>VIR EMIS FOURNISSEUR DIVERS</td><td>{total_ht:,.2f}</td><td>—</td></tr>"
                f"</tbody></table>"
                f"<div style='margin-top:8px;font-size:10px;'>Ancien solde : 145 200.00 {currency} | Nouveau solde créditeur : 152 840.00 {currency}.</div>"
            )
        else:
            ref = f"CGV-2026-{doc_index:04d}"
            title = "CONDITIONS GÉNÉRALES DE VENTE (CGV)"
            header = _header_html(tpl, vendor, title, ref)
            body = (
                f"<p style='font-size:10px;'><b>1. Champ d'application :</b> Les présentes CGV s'appliquent à toute vente conclue par {html.escape(vendor.company_name)} (ICE {vendor.vendor_ice}).</p>"
                f"<p style='font-size:10px;'><b>2. Prix et TVA :</b> Les tarifs s'entendent hors taxes, majorés de la TVA légale en vigueur (20% ou taux applicable).</p>"
                f"<p style='font-size:10px;'><b>3. Réserve de propriété :</b> Le transfert de propriété n'intervient qu'après encaissement intégral du montant TTC convenu.</p>"
            )

    css = (
        f"body {{ font-family:{tpl.font_family}; color:#1e293b; margin:28px; font-size:11px; }}"
        + _table_css(tpl.table_style, tpl.primary_color, tpl.accent_color)
    )
    return f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><style>{css}</style></head><body>{header}{body}{page2_extra}</body></html>"


def render_html_to_pdf(html_str: str, out_pdf: Path) -> None:
    """Rend HTML/CSS en PDF multi-pages via WeasyPrint ou repli natif PyMuPDF Story."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        from weasyprint import HTML  # type: ignore[import-not-found]

        clean_weasy = html_str.replace(
            "<!-- PAGE_BREAK -->", "<div style='page-break-before:always;'></div>"
        )
        HTML(string=clean_weasy).write_pdf(str(out_pdf))
        return
    except Exception:
        pass

    sections = html_str.split("<!-- PAGE_BREAK -->")
    if len(sections) > 1 and "<body>" in sections[0] and "</body>" in sections[-1]:
        head_prefix = sections[0].split("<body>", 1)[0] + "<body>"
        body_first = sections[0].split("<body>", 1)[1]
        body_last = sections[-1].rsplit("</body>", 1)[0]
        parts = [body_first, *sections[1:-1], body_last]
        html_pages = [f"{head_prefix}{part}</body></html>" for part in parts if part.strip()]
    else:
        html_pages = [html_str]

    mediabox = fitz.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    writer = fitz.DocumentWriter(str(out_pdf))
    for page_html in html_pages:
        story = fitz.Story(html=page_html)
        for _ in range(3):
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev, None)
            writer.end_page()
            if not more:
                break
    writer.close()
    del writer


def apply_realistic_degradation(img_rgb: np.ndarray, seed: int) -> np.ndarray:
    """Simule scan bureau réaliste : rotation +-3°, ombre/tampon, flou, compression JPEG et bruit."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # Tampon / cachet occasionnel
    if rng.random() < 0.45:
        cx = int(w * rng.uniform(0.62, 0.80))
        cy = int(h * rng.uniform(0.65, 0.82))
        stamp_txt = rng.choice(["COPIE CONFORME", "RECU COURRIER", "ORIGINAL", "ARCHIVE"])
        color = rng.choice([(170, 50, 50), (45, 70, 165)])
        cv2.rectangle(bgr, (cx - 75, cy - 18), (cx + 75, cy + 14), color, 2)
        cv2.putText(bgr, stamp_txt, (cx - 68, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    # Rotation douce [-3°, +3°]
    angle = rng.uniform(-3.0, 3.0)
    rot = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    bgr = cv2.warpAffine(
        bgr,
        rot,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(247, 247, 247),
    )

    # Ombre légère d'éclairage de scanner
    grad = np.linspace(rng.uniform(0.90, 0.96), 1.0, w, dtype=np.float32)[None, :, None]
    bgr = np.clip(bgr.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # Léger flou optique
    if rng.random() < 0.70:
        bgr = cv2.GaussianBlur(bgr, (3, 3), rng.uniform(0.45, 0.75))

    # Contraste et bruit léger
    alpha = rng.uniform(0.84, 0.96)
    beta = rng.uniform(6.0, 18.0)
    bgr = cv2.convertScaleAbs(bgr, alpha=alpha, beta=beta)
    noise = np_rng.normal(0.0, 4.0, bgr.shape)
    bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Artefacts de compression JPEG
    q = rng.randint(65, 88)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            bgr = dec

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _process_single_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker multiprocessing : génère PDF (si synthétique), dégrade en image et extrait texte OCR."""
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    pdf_path = Path(task["pdf_path"])
    txt_path = Path(task["ocr_text_path"])
    force = bool(task.get("force", False))
    dpi = int(task.get("dpi", 150))

    txt_path.parent.mkdir(parents=True, exist_ok=True)

    # Reprise incrémentale si le texte OCR existe déjà
    if txt_path.exists() and not force and (pdf_path.exists() or task.get("hf_image_path")):
        existing_txt = txt_path.read_text(encoding="utf-8").strip()
        if existing_txt:
            return {
                **task["row_meta"],
                "ocr_engine": task.get("cached_engine", "cached"),
                "skipped": True,
            }

    pages_rgb: list[np.ndarray] = []
    if task["source"] == "synthetic":
        if force or not pdf_path.exists():
            render_html_to_pdf(task["html_str"], pdf_path)
        with fitz.open(pdf_path) as doc:
            for page in doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                pages_rgb.append(img)
    else:
        img_path = Path(task["hf_image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            pages_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    degraded_pages = [
        apply_realistic_degradation(img, seed=int(task["seed"]) + i)
        for i, img in enumerate(pages_rgb)
    ]

    from ai_pipeline.ocr_engine import get_ocr_engine

    ocr = get_ocr_engine("paddle")
    ocr_res = ocr.extract(degraded_pages, file_path=None)
    eng_raw = (ocr_res.engine_name or "").lower()
    ocr_engine_tag = "paddle" if "paddleocr-v4" in eng_raw else "tesseract"

    text_out = (ocr_res.full_text or "").strip()
    txt_path.write_text(text_out, encoding="utf-8")

    return {
        **task["row_meta"],
        "ocr_engine": ocr_engine_tag,
        "skipped": False,
    }


def verify_zero_leakage(rows: list[dict[str, Any]]) -> None:
    """Assertions strictes garantissant zéro fuite de vendor_ice et template_id entre splits et blocs CV."""
    by_split_vendors: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    by_split_templates: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    by_cv_vendors: dict[str, set[str]] = {}
    by_cv_templates: dict[str, set[str]] = {}

    for row in rows:
        sp = row["split"]
        by_split_vendors.setdefault(sp, set()).add(row["vendor_ice"])
        by_split_templates.setdefault(sp, set()).add(row["template_id"])
        if sp == "train":
            gid = row["cv_group_id"]
            by_cv_vendors.setdefault(gid, set()).add(row["vendor_ice"])
            by_cv_templates.setdefault(gid, set()).add(row["template_id"])

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        v_inter = by_split_vendors[a] & by_split_vendors[b]
        t_inter = by_split_templates[a] & by_split_templates[b]
        assert not v_inter, f"Fuite vendor_ice entre {a} et {b}: {v_inter}"
        assert not t_inter, f"Fuite template_id entre {a} et {b}: {t_inter}"

    cv_keys = sorted(by_cv_vendors.keys())
    for i in range(len(cv_keys)):
        for j in range(i + 1, len(cv_keys)):
            gi, gj = cv_keys[i], cv_keys[j]
            assert not (by_cv_vendors[gi] & by_cv_vendors[gj]), f"Fuite vendor_ice CV entre {gi} et {gj}"
            assert not (by_cv_templates[gi] & by_cv_templates[gj]), f"Fuite template_id CV entre {gi} et {gj}"


def _load_hf_dataset(name: str) -> Any:
    """Charge un dataset Hugging Face sans conflit de nom avec le dossier local `datasets/`."""
    existing = sys.modules.get("datasets")
    if existing is not None and hasattr(existing, "load_dataset"):
        return existing.load_dataset(name)

    saved_path = list(sys.path)
    orig_mod = sys.modules.pop("datasets", None)
    try:
        repo_dirs = {ROOT_DIR.resolve(), Path(__file__).resolve().parent}
        sys.path = [p for p in sys.path if Path(p or ".").resolve() not in repo_dirs]
        import datasets as hf_datasets  # type: ignore[import-not-found]

        return hf_datasets.load_dataset(name)
    finally:
        sys.path = saved_path
        if orig_mod is not None:
            sys.modules["datasets"] = orig_mod


def _prepare_hf_french_invoices_tasks(
    out_dir: Path,
    max_samples: int,
    seed: int,
    force: bool,
) -> list[dict[str, Any]]:
    """Charge `N-Mehdi/french-invoices-synth` en respectant strictement ses splits natifs."""
    ds = _load_hf_dataset("N-Mehdi/french-invoices-synth")
    split_map = {"train": "train", "validation": "val", "valid": "val", "dev": "val", "test": "test"}
    avail = [(hf_sp, split_map[hf_sp.lower()]) for hf_sp in ds.keys() if hf_sp.lower() in split_map]
    if not avail:
        return []

    hf_dir = out_dir / "hf_french_invoices"
    hf_dir.mkdir(parents=True, exist_ok=True)
    total_avail = sum(len(ds[hf_sp]) for hf_sp, _ in avail)
    tasks: list[dict[str, Any]] = []
    rng = random.Random(seed + 999)

    for hf_sp, target_split in avail:
        split_ds = ds[hf_sp]
        quota = max(1, round(max_samples * (len(split_ds) / max(1, total_avail))))
        indices = list(range(len(split_ds)))
        rng.shuffle(indices)
        for idx in indices[:quota]:
            sample = split_ds[idx]
            img = sample.get("image")
            if img is None:
                continue
            doc_id = f"hf_fr_{target_split}_{idx:05d}"
            img_path = hf_dir / target_split / f"{doc_id}.png"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            if force or not img_path.exists():
                img.convert("RGB").save(img_path)

            txt_path = out_dir / "ocr_texts" / target_split / f"{doc_id}.txt"
            cv_group_id = f"hf_train_{idx % 5}" if target_split == "train" else target_split
            vendor_ice = f"HF_FR_{target_split.upper()}_{idx:05d}"
            template_id = f"hf_tpl_{target_split}_{idx % 5}" if target_split == "train" else f"hf_tpl_{target_split}"

            row_meta = {
                "doc_id": doc_id,
                "label": "FACTURE",
                "vendor_ice": vendor_ice,
                "template_id": template_id,
                "cv_group_id": cv_group_id,
                "source": "hf_french_invoices_synth",
                "split": target_split,
                "pdf_path": str(img_path.relative_to(ROOT_DIR)).replace("\\", "/")
                if img_path.is_relative_to(ROOT_DIR)
                else str(img_path),
                "ocr_text_path": str(txt_path.relative_to(ROOT_DIR)).replace("\\", "/")
                if txt_path.is_relative_to(ROOT_DIR)
                else str(txt_path),
                "degraded": "True",
            }
            tasks.append(
                {
                    "source": "hf_french_invoices_synth",
                    "hf_image_path": str(img_path),
                    "pdf_path": str(img_path),
                    "ocr_text_path": str(txt_path),
                    "seed": seed + 50000 + idx,
                    "dpi": 150,
                    "force": force,
                    "row_meta": row_meta,
                }
            )
    return tasks[:max_samples]


def build_doc_dataset(
    output_dir: str | Path = "datasets",
    n_docs: int = 1250,
    num_vendors: int = 55,
    cv_folds: int = 5,
    seed: int = 42,
    workers: int = 4,
    include_hf_french_invoices: bool = False,
    hf_max_samples: int = 250,
    force: bool = False,
    dpi: int = 150,
) -> Path:
    """Génère le dataset francophone sans fuite, exécute l'OCR et écrit `manifest.csv`."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fake = Faker("fr_FR")
    fake.seed_instance(seed)

    vendors = generate_vendors(num_vendors=num_vendors, cv_folds=cv_folds, seed=seed)
    templates = build_template_specs(cv_folds=cv_folds, seed=seed)

    vendors_by_group: dict[str, list[VendorProfile]] = {}
    templates_by_group: dict[str, list[TemplateSpec]] = {}
    for v in vendors:
        vendors_by_group.setdefault(v.cv_group_id, []).append(v)
    for t in templates:
        templates_by_group.setdefault(t.cv_group_id, []).append(t)

    train_groups = [f"train_{k}" for k in range(cv_folds)]
    per_class = max(5, n_docs // len(DATASET_CLASSES))

    # Répartition par classe : 60% train (équilibré sur les K blocs CV), 20% val, 20% test
    n_val_cls = max(1, round(per_class * 0.20))
    n_test_cls = max(1, round(per_class * 0.20))
    n_train_cls = max(cv_folds, per_class - n_val_cls - n_test_cls)

    tasks: list[dict[str, Any]] = []
    doc_counter = 0

    for label in DATASET_CLASSES:
        plan: list[tuple[str, str]] = []
        for idx in range(n_train_cls):
            plan.append(("train", train_groups[idx % cv_folds]))
        plan.extend([("val", "val")] * n_val_cls)
        plan.extend([("test", "test")] * n_test_cls)

        for split_name, gid in plan:
            doc_counter += 1
            vendor = rng.choice(vendors_by_group[gid])
            tpl = rng.choice(templates_by_group[gid])
            buyer_name = f"{fake.company().upper().replace(',', '')} SA"
            html_str = _build_document_html(
                label=label,
                vendor=vendor,
                tpl=tpl,
                doc_index=doc_counter,
                rng=rng,
                buyer_name=buyer_name,
            )

            doc_id = f"doc_{doc_counter:05d}_{label.lower()}"
            pdf_path = out_dir / "pdfs" / split_name / f"{doc_id}.pdf"
            txt_path = out_dir / "ocr_texts" / split_name / f"{doc_id}.txt"

            rel_pdf = (
                str(pdf_path.relative_to(ROOT_DIR)).replace("\\", "/")
                if pdf_path.is_relative_to(ROOT_DIR)
                else str(pdf_path)
            )
            rel_txt = (
                str(txt_path.relative_to(ROOT_DIR)).replace("\\", "/")
                if txt_path.is_relative_to(ROOT_DIR)
                else str(txt_path)
            )

            row_meta = {
                "doc_id": doc_id,
                "label": label,
                "vendor_ice": vendor.vendor_ice,
                "template_id": tpl.template_id,
                "cv_group_id": gid,
                "source": "synthetic",
                "split": split_name,
                "pdf_path": rel_pdf,
                "ocr_text_path": rel_txt,
                "degraded": "True",
            }
            tasks.append(
                {
                    "source": "synthetic",
                    "html_str": html_str,
                    "pdf_path": str(pdf_path),
                    "ocr_text_path": str(txt_path),
                    "seed": seed + doc_counter * 17,
                    "dpi": dpi,
                    "force": force,
                    "row_meta": row_meta,
                }
            )

    if include_hf_french_invoices:
        hf_tasks = _prepare_hf_french_invoices_tasks(
            out_dir=out_dir,
            max_samples=hf_max_samples,
            seed=seed,
            force=force,
        )
        tasks.extend(hf_tasks)

    # Assertions anti-fuite AVANT lancement OCR
    verify_zero_leakage([t["row_meta"] for t in tasks])

    prev_engine_map: dict[str, str] = {}
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", newline="") as fh:
            for prev_row in csv.DictReader(fh):
                if prev_row.get("doc_id") and prev_row.get("ocr_engine"):
                    prev_engine_map[prev_row["doc_id"]] = prev_row["ocr_engine"]

    for t in tasks:
        t["cached_engine"] = prev_engine_map.get(t["row_meta"]["doc_id"], "tesseract")

    rows: list[dict[str, Any]] = []
    actual_workers = max(1, min(workers, len(tasks)))
    print(f"[build_doc_dataset] Démarrage rendu & OCR sur {len(tasks)} documents (workers={actual_workers})...", flush=True)
    if actual_workers == 1:
        for i, task in enumerate(tasks, 1):
            rows.append(_process_single_task(task))
            if i % 50 == 0 or i == len(tasks):
                print(f"[build_doc_dataset] Progression : {i}/{len(tasks)} documents", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=actual_workers) as pool:
            futures = [pool.submit(_process_single_task, task) for task in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                rows.append(fut.result())
                if i % 50 == 0 or i == len(tasks):
                    print(f"[build_doc_dataset] Progression : {i}/{len(tasks)} documents", flush=True)

    rows.sort(key=lambda r: r["doc_id"])
    verify_zero_leakage(rows)

    fieldnames = [
        "doc_id",
        "label",
        "vendor_ice",
        "template_id",
        "cv_group_id",
        "source",
        "split",
        "pdf_path",
        "ocr_text_path",
        "ocr_engine",
        "degraded",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    return manifest_path


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Génère le dataset documentaire francophone DocuMind AI sans fuite."
    )
    parser.add_argument("--output-dir", default="datasets", help="Répertoire racine de sortie (contient manifest.csv).")
    parser.add_argument("--n-docs", type=int, default=1250, help="Nombre total de documents synthétiques à générer.")
    parser.add_argument("--num-vendors", type=int, default=55, help="Nombre de fournisseurs distincts.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Nombre de blocs disjoints dans le split train.")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire fixe.")
    parser.add_argument("--workers", type=int, default=4, help="Nombre de processus parallèles pour rendu/OCR.")
    parser.add_argument("--dpi", type=int, default=150, help="Résolution DPI de rastérisation avant dégradation.")
    parser.add_argument("--include-hf-french-invoices", action="store_true", help="Enrichit FACTURE avec N-Mehdi/french-invoices-synth.")
    parser.add_argument("--hf-max-samples", type=int, default=250, help="Nombre max d'exemples Hugging Face à ajouter.")
    parser.add_argument("--force", action="store_true", help="Régénère PDF et texte OCR même si déjà présents.")
    args = parser.parse_args(argv)

    manifest = build_doc_dataset(
        output_dir=args.output_dir,
        n_docs=args.n_docs,
        num_vendors=args.num_vendors,
        cv_folds=args.cv_folds,
        seed=args.seed,
        workers=args.workers,
        include_hf_french_invoices=args.include_hf_french_invoices,
        hf_max_samples=args.hf_max_samples,
        force=args.force,
        dpi=args.dpi,
    )
    print(f"Manifest généré avec succès : {manifest}")


if __name__ == "__main__":
    main()
