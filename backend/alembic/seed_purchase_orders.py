"""Script CLI de peuplement initial (délègue à app.core.seed pour éviter tout conflit avec le package alembic)."""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.seed import (  # noqa: E402
    DEFAULT_PURCHASE_ORDERS,
    DEFAULT_USERS,
    init_and_seed,
    seed_database,
)

__all__ = ["DEFAULT_PURCHASE_ORDERS", "DEFAULT_USERS", "init_and_seed", "seed_database"]

if __name__ == "__main__":
    init_and_seed()
    print("Base de données initialisée et peuplée avec succès.")
