"""Routes REST MLOps & Active Learning (/api/v1/mlops) : statut des modèles, Drift, Conformal STP & Retraining HITL."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user, require_roles
from app.models.entities import User, UserRole
from app.services.active_learning import ActiveLearningService

router = APIRouter(prefix="/mlops", tags=["mlops-active-learning"])


@router.get("/status")
def get_mlops_status(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retourne les métriques du registre de modèles, la mémoire Few-Shot, l'exactitude par champ et le Drift OCR."""
    return ActiveLearningService(db).get_mlops_status()


@router.post("/retrain")
def trigger_hitl_retraining(
    _user: User = Depends(require_roles([UserRole.ANALYST, UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Ré-entraîne à chaud le classifieur hybride et le méta-calibrateur Conformal STP sur les dossiers HITL."""
    return ActiveLearningService(db).retrain_from_hitl()
