"""Routes REST du Dossier Fournisseur 360° (/api/v1/suppliers)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import User
from app.services.supplier_360 import Supplier360Service

router = APIRouter(prefix="/suppliers", tags=["suppliers-360"])


@router.get("")
def list_suppliers_360(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Retourne la vue consolidée 360° de tous les fournisseurs (Entity Resolution, KYC, budget PO, risque fraude)."""
    return Supplier360Service(db).list_suppliers()


@router.get("/{supplier_key}/dossier")
def get_supplier_360_dossier(
    supplier_key: str,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retourne le dossier 360° détaillé d'un fournisseur (PO, RIB, Attestations, Factures & alertes)."""
    dossier = Supplier360Service(db).get_supplier_dossier(supplier_key)
    if dossier is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Fournisseur '{supplier_key}' introuvable dans le référentiel 360°.",
        )
    return dossier
