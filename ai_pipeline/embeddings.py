"""Interface légère d'Embeddings vectoriels (256d) sans surcharge PyTorch : Gemini, Ollama nomic-embed-text & TF-IDF/SVD."""

import re
from abc import ABC, abstractmethod
from typing import Optional

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from ai_pipeline.classifier import BOOTSTRAP_CORPUS

EMBEDDING_DIM = 256

# Corpus métier P2P élargi pour stabiliser les axes sémantiques latents SVD hors-ligne
_SVD_DOMAIN_CORPUS: list[str] = [t for t, _ in BOOTSTRAP_CORPUS] + [
    "Prestations logistiques transport routier national fret manutention entreposage palettes MAD",
    "Services cloud infrastructure serveurs GPU dédiés hébergement infogérance cybersécurité licence SaaS",
    "Fournitures de bureau papeterie mobilier matériel informatique consommables Casablanca",
    "Maintenance industrielle préventive corrective pièces de rechange intervention technique sur site",
    "Emballage industriel carton conditionnement palettes film étirable livraison Europe EUR",
    "Gardiennage sécurité privée surveillance site industriel agents de sécurité télésurveillance",
    "Conseil ingénierie transformation digitale audit systèmes d'information développement logiciel",
    "Facture récurrente abonnement mensuel contrat cadre période janvier février mars avril mai juin",
    "Facture récurrente abonnement mensuel contrat cadre période juillet août septembre octobre novembre décembre",
    "Anomalie écart montant TVA non conforme doublon facture IBAN invalide attestation fiscale expirée DGI CNSS",
    "Rapprochement bon de commande PO écart supérieur à 2 pourcent dépassement plafond budgétaire",
    "Relevé d'identité bancaire virement SEPA SWIFT BIC Attijariwafa BMCE CIH BNP Société Générale",
    "Certificat de régularité fiscale sociale vigilance URSSAF DGI CNSS valide jusqu'au expiration",
]


def _normalize_l2_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms < 1e-12, 1.0, norms)
    return mat / safe_norms


def _fit_or_pad_256(vec: list[float]) -> list[float]:
    arr = np.array(vec[:EMBEDDING_DIM], dtype=np.float64)
    if len(arr) < EMBEDDING_DIM:
        arr = np.pad(arr, (0, EMBEDDING_DIM - len(arr)), mode="constant")
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return [round(float(v), 6) for v in arr]


def cosine_similarity_vec(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcule la similarité cosinus entre deux vecteurs dans [-1.0, 1.0]."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return round(float(np.dot(a, b) / (na * nb)), 6)


class EmbeddingProvider(ABC):
    """Contrat abstrait léger d'encodage vectoriel 256 dimensions (zéro dépendance PyTorch)."""

    model_name: str = "abstract-embedder"

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode une liste de textes en vecteurs unitaires de dimension EMBEDDING_DIM (256)."""

    def embed_query(self, query: str) -> list[float]:
        res = self.embed_texts([query])
        return res[0] if res else [0.0] * EMBEDDING_DIM


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Passerelle Google Gemini Embeddings (text-embedding-004, outputDimensionality=256)."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-004",
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.model_name = f"gemini:{model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY non configurée pour GeminiEmbeddingProvider."
            )
        if not texts:
            return []

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:batchEmbedContents"
        )
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": (t or " ").strip()[:6000]}]},
                "outputDimensionality": EMBEDDING_DIM,
            }
            for t in texts
        ]
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                url,
                params={"key": self.api_key},
                json={"requests": requests_payload},
            )
            resp.raise_for_status()
            body = resp.json()

        raw_embs = body.get("embeddings", [])
        return [_fit_or_pad_256(item.get("values", [])) for item in raw_embs]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Passerelle locale Ollama Embeddings (nomic-embed-text avec troncature Matryoshka 256d L2)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.model_name = f"ollama:{model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        clean_inputs = [(t or " ").strip()[:6000] for t in texts]
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": clean_inputs},
            )
            if resp.status_code == 404:
                # Compatibilité ascendante avec anciennes versions d'Ollama (/api/embeddings unitaire)
                out_vecs: list[list[float]] = []
                for item_txt in clean_inputs:
                    r_single = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": item_txt},
                    )
                    r_single.raise_for_status()
                    out_vecs.append(
                        _fit_or_pad_256(r_single.json().get("embedding", []))
                    )
                return out_vecs

            resp.raise_for_status()
            body = resp.json()

        raw_list = body.get("embeddings", [])
        return [_fit_or_pad_256(v) for v in raw_list]


class DeterministicTfidfSvdEmbedder(EmbeddingProvider):
    """Fallback déterministe hors-ligne : LSA (TF-IDF + TruncatedSVD 48d) + Projection JL sous-mots (208d) = 256d."""

    model_name = "offline:tfidf-svd-256"
    _SVD_DIMS = 48
    _JL_DIMS = EMBEDDING_DIM - _SVD_DIMS  # 208
    _HASH_FEATURES = 1024

    def __init__(self) -> None:
        self.tfidf = FeatureUnion(
            transformer_list=[
                (
                    "w",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=3000,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "c",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=4000,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
        x_anchor = self.tfidf.fit_transform(_SVD_DOMAIN_CORPUS)
        n_comp = min(self._SVD_DIMS, x_anchor.shape[0] - 1, x_anchor.shape[1] - 1)
        self._actual_svd_dims = n_comp
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(x_anchor)

        self.hasher = HashingVectorizer(
            n_features=self._HASH_FEATURES,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=True,
            norm="l2",
            lowercase=True,
        )
        rng = np.random.default_rng(42)
        self._proj_matrix = rng.standard_normal(
            (self._HASH_FEATURES, EMBEDDING_DIM - n_comp)
        ).astype(np.float64) / np.sqrt(float(EMBEDDING_DIM - n_comp))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        cleaned = [re.sub(r"\s+", " ", (t or "")).strip() or "vide" for t in texts]

        x_tfidf = self.tfidf.transform(cleaned)
        svd_part = self.svd.transform(x_tfidf)
        svd_norm = _normalize_l2_rows(svd_part) * 0.65

        x_hash = self.hasher.transform(cleaned)
        jl_part = x_hash.dot(self._proj_matrix)
        jl_norm = _normalize_l2_rows(jl_part) * 0.76

        combined = _normalize_l2_rows(np.hstack([svd_norm, jl_norm]))
        return [[round(float(v), 6) for v in row] for row in combined]


_OFFLINE_EMBEDDER_SINGLETON: Optional[DeterministicTfidfSvdEmbedder] = None


def get_offline_embedder() -> DeterministicTfidfSvdEmbedder:
    global _OFFLINE_EMBEDDER_SINGLETON
    if _OFFLINE_EMBEDDER_SINGLETON is None:
        _OFFLINE_EMBEDDER_SINGLETON = DeterministicTfidfSvdEmbedder()
    return _OFFLINE_EMBEDDER_SINGLETON


class ResilientEmbeddingService:
    """Sélectionne Gemini ou Ollama nomic-embed-text avec repli automatique hors-ligne TF-IDF/SVD."""

    def __init__(
        self,
        backend: str = "ollama",
        gemini_api_key: str = "",
        gemini_model: str = "text-embedding-004",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "nomic-embed-text",
        allow_offline_fallback: bool = True,
    ) -> None:
        self.backend = (backend or "ollama").strip().lower()
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.allow_offline_fallback = allow_offline_fallback

    def _build_primary(self) -> Optional[EmbeddingProvider]:
        if self.backend == "gemini":
            return GeminiEmbeddingProvider(
                api_key=self.gemini_api_key, model=self.gemini_model
            )
        if self.backend == "ollama":
            return OllamaEmbeddingProvider(
                base_url=self.ollama_base_url, model=self.ollama_model
            )
        return None

    def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], str]:
        if not texts:
            return [], "none"
        primary = self._build_primary()
        if primary is not None:
            try:
                vecs = primary.embed_texts(texts)
                if len(vecs) == len(texts):
                    return vecs, primary.model_name
            except Exception:
                if not self.allow_offline_fallback:
                    raise

        offline = get_offline_embedder()
        return offline.embed_texts(texts), offline.model_name

    def embed_query(self, query: str) -> tuple[list[float], str]:
        vecs, model_used = self.embed_texts([query])
        return (vecs[0] if vecs else [0.0] * EMBEDDING_DIM), model_used
