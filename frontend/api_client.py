"""Client HTTPX typé centralisant tous les appels REST vers FastAPI (zéro couplage BDD)."""

import os
from typing import Any, Optional

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1").rstrip("/")


def _api_root_url(base_url: str = API_BASE_URL) -> str:
    """Retourne la racine serveur (ex. http://localhost:8000) à partir de API_BASE_URL."""
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/api/v1"):
        return cleaned[: -len("/api/v1")]
    return cleaned


class DocuMindAPIClient:
    """Client HTTP synchrone injectant automatiquement le jeton Bearer JWT."""

    def __init__(
        self, base_url: str = API_BASE_URL, token: Optional[str] = None
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.root_url = _api_root_url(self.base_url)
        self.token = token or st.session_state.get("jwt_token")

    def _headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    def check_health(self) -> dict[str, Any]:
        """Vérifie la santé de l'API FastAPI et le chargement du classifieur."""
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.root_url}/health")
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            return {
                "status": "DOWN",
                "model_loaded": False,
                "error": str(exc),
            }

    def login(self, email: str, password: str) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{self.base_url}/auth/login",
                data={"username": email, "password": password},
            )
            resp.raise_for_status()
            return resp.json()

    def get_me(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/auth/me", headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def upload_document(
        self, filename: str, content: bytes, mime_type: str
    ) -> httpx.Response:
        with httpx.Client(timeout=30.0) as client:
            return client.post(
                f"{self.base_url}/documents/upload",
                headers=self._headers(),
                files={"file": (filename, content, mime_type)},
            )

    def process_document(
        self,
        doc_id: str,
        ocr: str = "tesseract",
        llm: str = "ollama",
        vlm: bool = True,
    ) -> dict[str, Any]:
        req_timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                f"{self.base_url}/documents/{doc_id}/process",
                params={"ocr": ocr, "llm": llm, "vlm": vlm},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def quick_classify(
        self, text: str, vendor_ice: Optional[str] = None
    ) -> dict[str, Any]:
        """Appelle l'endpoint léger POST /api/v1/predict/classify (inférence rapide MLOps)."""
        payload: dict[str, Any] = {"text": text}
        if vendor_ice:
            payload["vendor_ice"] = vendor_ice.strip()
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{self.base_url}/predict/classify",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def list_documents(
        self,
        status: Optional[str] = None,
        doc_type: Optional[str] = None,
        has_anomaly: Optional[bool] = None,
        vendor: Optional[str] = None,
        page: int = 1,
        limit: int = 50,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "limit": limit}
        if status:
            params["status"] = status
        if doc_type:
            params["doc_type"] = doc_type
        if has_anomaly is not None:
            params["has_anomaly"] = has_anomaly
        if vendor:
            params["vendor"] = vendor

        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/documents",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_document(self, doc_id: str) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/documents/{doc_id}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_page_count(self, doc_id: str) -> int:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{self.base_url}/documents/{doc_id}/pages",
                headers=self._headers(),
            )
            if resp.is_success:
                return int(resp.json().get("page_count", 1))
            return 1

    def get_preview_png(
        self,
        doc_id: str,
        page: int = 0,
        annotated: bool = False,
        highlight_field: Optional[str] = None,
    ) -> bytes:
        params: dict[str, Any] = {"page": page, "annotated": annotated}
        if highlight_field:
            params["highlight_field"] = highlight_field
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                f"{self.base_url}/documents/{doc_id}/preview",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.content

    def validate_document(
        self,
        doc_id: str,
        validated_data: dict[str, Any],
        resolved_anomaly_ids: list[str],
        decision: str,
        corrected_doc_type: Optional[str] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "validated_data": validated_data,
            "resolved_anomaly_ids": resolved_anomaly_ids,
            "decision": decision,
        }
        if corrected_doc_type:
            payload["corrected_doc_type"] = corrected_doc_type
        with httpx.Client(timeout=25.0) as client:
            resp = client.patch(
                f"{self.base_url}/documents/{doc_id}/validate",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_kpis(
        self, from_date: Optional[str] = None, to_date: Optional[str] = None
    ) -> dict[str, Any]:
        params: dict[str, str] = {}
        if from_date:
            params["from_date"] = from_date
        if to_date:
            params["to_date"] = to_date

        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/analytics/kpis",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_audit_logs(
        self, document_id: Optional[str] = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if document_id:
            params["document_id"] = document_id

        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/audit-logs",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def export_documents(
        self, export_format: str = "csv", status: Optional[str] = None
    ) -> bytes:
        params: dict[str, str] = {"format": export_format}
        if status:
            params["status"] = status

        with httpx.Client(timeout=30.0) as client:
            resp = client.get(
                f"{self.base_url}/documents/export",
                params=params,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.content

    def list_purchase_orders(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{self.base_url}/admin/purchase-orders",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def update_stp_threshold(self, threshold: float) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.patch(
                f"{self.base_url}/admin/stp-threshold",
                json={"stp_threshold": threshold},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_ela_heatmap_png(self, doc_id: str, page: int = 0) -> bytes:
        with httpx.Client(timeout=25.0) as client:
            resp = client.get(
                f"{self.base_url}/documents/{doc_id}/forensics/ela",
                params={"page": page},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.content

    def list_suppliers(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/suppliers",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def get_supplier_dossier(self, supplier_key: str) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/suppliers/{supplier_key}/dossier",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def split_upload_bundle(
        self,
        filename: str,
        content: bytes,
        auto_process: bool = True,
        ocr: str = "tesseract",
        llm: str = "ollama",
        vlm: bool = True,
    ) -> dict[str, Any]:
        req_timeout = httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0)
        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                f"{self.base_url}/documents/split-upload",
                params={
                    "auto_process": auto_process,
                    "ocr": ocr,
                    "llm": llm,
                    "vlm": vlm,
                },
                headers=self._headers(),
                files={"file": (filename, content, "application/pdf")},
            )
            resp.raise_for_status()
            return resp.json()

    def get_mlops_status(self) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(
                f"{self.base_url}/mlops/status",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def retrain_models(self) -> dict[str, Any]:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{self.base_url}/mlops/retrain",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def query_rag(
        self,
        query: str,
        vendor: Optional[str] = None,
        doc_type: Optional[str] = None,
        status: Optional[str] = None,
        has_anomaly: Optional[bool] = None,
        rule_code: Optional[str] = None,
        min_amount_ttc: Optional[float] = None,
        max_amount_ttc: Optional[float] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        if vendor:
            payload["vendor"] = vendor
        if doc_type:
            payload["doc_type"] = doc_type
        if status:
            payload["status"] = status
        if has_anomaly is not None:
            payload["has_anomaly"] = has_anomaly
        if rule_code:
            payload["rule_code"] = rule_code
        if min_amount_ttc is not None and min_amount_ttc > 0:
            payload["min_amount_ttc"] = round(min_amount_ttc, 2)
        if max_amount_ttc is not None and max_amount_ttc > 0:
            payload["max_amount_ttc"] = round(max_amount_ttc, 2)

        req_timeout = httpx.Timeout(connect=10.0, read=90.0, write=15.0, pool=10.0)
        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                f"{self.base_url}/rag/query",
                json=payload,
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()

    def reindex_rag(self) -> dict[str, Any]:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/rag/reindex",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json()


def clear_session() -> None:
    """Nettoie proprement toutes les clés de session utilisateur."""
    for key in (
        "jwt_token",
        "user_role",
        "user_profile",
        "selected_doc_id",
        "selected_supplier_key",
        "rag_chat_history",
    ):
        st.session_state.pop(key, None)


def handle_api_error(exc: Exception, context: str = "API") -> None:
    """Affiche une erreur API lisible et gère l'expiration de session JWT (401)."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 401:
            clear_session()
            st.warning(
                "Votre session JWT a expiré. Veuillez vous reconnecter sur la page d'accueil."
            )
            if st.button("Retour à la connexion", type="primary", key="dm_relogin_btn"):
                st.switch_page("app.py")
            st.stop()
        if code == 403:
            st.error(
                f"Accès refusé ({context} — HTTP 403) : votre rôle ne dispose pas des droits requis."
            )
            return
        detail = exc.response.text
        try:
            detail = exc.response.json().get("detail", detail)
        except Exception:
            pass
        st.error(f"Erreur {context} (HTTP {code}) : {detail}")
    elif isinstance(exc, httpx.TimeoutException):
        st.error(
            f"Délai d'attente dépassé ({context}). Vérifiez la charge serveur ou réessayez."
        )
    elif isinstance(exc, httpx.RequestError):
        st.error(
            f"API DocuMind injoignable ({API_BASE_URL}) lors de l'opération « {context} »."
        )
    else:
        st.error(f"Erreur inattendue ({context}) : {exc}")


def require_authenticated_client() -> DocuMindAPIClient:
    """Vérifie la présence d'un jeton JWT en session avant d'afficher une page protégée."""
    if not st.session_state.get("jwt_token"):
        st.warning(
            "Veuillez vous authentifier sur la page d'accueil pour accéder à ce module."
        )
        if st.button("Aller à la page de connexion", type="primary"):
            st.switch_page("app.py")
        st.stop()
    return DocuMindAPIClient()
