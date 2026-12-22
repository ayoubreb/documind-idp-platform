"""Routes d'authentification OAuth2/JWT et d'administration RBAC (/api/v1/auth & /api/v1/admin)."""

from collections import defaultdict, deque
from time import monotonic

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.security import (
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from app.models.entities import PurchaseOrder, User, UserRole
from app.schemas.api import (
    AdminThresholdUpdate,
    PurchaseOrderCreate,
    PurchaseOrderRead,
    TokenResponse,
    UserCreate,
    UserRead,
)

_login_attempts: dict[str, deque[float]] = defaultdict(deque)

router = APIRouter(tags=["auth"])
admin_router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/auth/login", response_model=TokenResponse)
def login(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Authentifie un utilisateur et délivre un jeton JWT HS256 (TTL 60 min)."""
    if request is not None:
        now = monotonic()
        window = settings.login_rate_limit_window_seconds
        key = request.client.host if request.client else "unknown"
        attempts = _login_attempts[key]
        while attempts and now - attempts[0] > window:
            attempts.popleft()
        if len(attempts) >= settings.login_rate_limit_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Trop de tentatives de connexion. Réessayez plus tard.",
            )
        attempts.append(now)
    email = form_data.username.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email ou mot de passe incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(subject=user.id, role=user.role)
    return TokenResponse(access_token=token, token_type="bearer", role=user.role)


@router.get("/auth/me", response_model=UserRead)
def read_current_user(current_user: User = Depends(get_current_user)) -> User:
    return current_user


@admin_router.get("/users", response_model=list[UserRead])
def list_users(
    _admin: User = Depends(require_roles([UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> list[User]:
    return list(db.scalars(select(User).order_by(User.created_at.desc())).all())


@admin_router.post(
    "/users", response_model=UserRead, status_code=status.HTTP_201_CREATED
)
def create_user(
    payload: UserCreate,
    _admin: User = Depends(require_roles([UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> User:
    email = payload.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Un compte avec l'adresse '{email}' existe déjà.",
        )
    user = User(
        email=email,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
        role=payload.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@admin_router.patch("/stp-threshold")
def update_stp_threshold(
    payload: AdminThresholdUpdate,
    _admin: User = Depends(require_roles([UserRole.ADMIN])),
) -> dict[str, float]:
    settings.stp_threshold = payload.stp_threshold
    return {"stp_threshold": settings.stp_threshold}


@admin_router.get("/purchase-orders", response_model=list[PurchaseOrderRead])
def list_purchase_orders(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[PurchaseOrder]:
    return list(
        db.scalars(select(PurchaseOrder).order_by(PurchaseOrder.po_number.asc())).all()
    )


@admin_router.post(
    "/purchase-orders",
    response_model=PurchaseOrderRead,
    status_code=status.HTTP_201_CREATED,
)
def create_purchase_order(
    payload: PurchaseOrderCreate,
    _admin: User = Depends(require_roles([UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> PurchaseOrder:
    if (
        db.scalar(
            select(PurchaseOrder).where(PurchaseOrder.po_number == payload.po_number)
        )
        is not None
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Le bon de commande '{payload.po_number}' existe déjà.",
        )
    po = PurchaseOrder(
        po_number=payload.po_number.strip().upper(),
        vendor_name=payload.vendor_name.strip(),
        vendor_tax_id=payload.vendor_tax_id,
        expected_amount_ttc=payload.expected_amount_ttc,
        currency=payload.currency.upper(),
        status=payload.status.upper(),
    )
    db.add(po)
    db.commit()
    db.refresh(po)
    return po
