# Runbook MLOps : Déploiement Azure App Service, Monitoring & Validation (Partie 11)

Ce guide opérationnel décrit la mise en production de **DocuMind AI** via GitHub Actions (`.github/workflows/ci-cd.yml`), la supervision temps réel **Prometheus + Grafana** (`monitoring/`), et les **10 expérimentations de validation** de la chaîne CI/CT/CD/CM.

---

## 1. Provisionnement Azure App Service (Azure for Students — Linux Python 3.11)

### 1.1 Création des ressources Azure via Azure CLI
```bash
# Variables à adapter
RG_NAME="rg-documind-mlops"
LOCATION="francecentral"
PLAN_NAME="asp-documind-linux"
APP_NAME="documind-ai-prod"   # Doit être globalement unique (<APP_NAME>.azurewebsites.net)

az login

# 1. Groupe de ressources & Plan Linux (B1 recommandé sur Azure for Students, ou F1)
az group create --name "$RG_NAME" --location "$LOCATION"
az appservice plan create --name "$PLAN_NAME" --resource-group "$RG_NAME" --is-linux --sku B1

# 2. Web App Python 3.11
az webapp create \
  --resource-group "$RG_NAME" \
  --plan "$PLAN_NAME" \
  --name "$APP_NAME" \
  --runtime "PYTHON:3.11"

# 3. Commande de démarrage Uvicorn & build Oryx à l'arrivée du package
az webapp config set \
  --resource-group "$RG_NAME" \
  --name "$APP_NAME" \
  --startup-file "python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"

az webapp config appsettings set \
  --resource-group "$RG_NAME" \
  --name "$APP_NAME" \
  --settings \
    SCM_DO_BUILD_DURING_DEPLOYMENT=true \
    WEBSITES_PORT=8000 \
    ENVIRONMENT=development
```
> **Note SQLite autonome** : en l'absence de `DATABASE_URL`, l'application bascule automatiquement sur `sqlite:///./documind_local.db` et expose immédiatement `/health`, `/metrics` et `/api/v1/predict/classify`.

### 1.2 Authentification fédérée OIDC (sans mot de passe stocké)
```bash
SUBSCRIPTION_ID=$(az account show --query id -o tsv)
TENANT_ID=$(az account show --query tenantId -o tsv)
APP_REG=$(az ad app create --display-name "gh-oidc-documind" --query "{appId:appId,id:id}" -o json)
CLIENT_ID=$(echo "$APP_REG" | python -c "import sys,json; print(json.load(sys.stdin)['appId'])")
OBJECT_ID=$(echo "$APP_REG" | python -c "import sys,json; print(json.load(sys.stdin)['id'])")

az ad sp create --id "$CLIENT_ID"
az role assignment create \
  --assignee "$CLIENT_ID" \
  --role Contributor \
  --scope "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RG_NAME"

# Remplacer <OWNER>/<REPO> (ex: ayoubreb/documind-idp-platform)
az ad app federated-credential create --id "$OBJECT_ID" --parameters '{
  "name": "github-main-branch",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:ayoubreb/documind-idp-platform:ref:refs/heads/main",
  "audiences": ["api://AzureADTokenExchange"]
}'
```

---

## 2. Configuration des Secrets & Variables GitHub

Dans **GitHub → Settings → Secrets and variables → Actions** :

### Secrets (`Repository secrets`)
| Nom du secret | Valeur / Description |
| :--- | :--- |
| `AZURE_CLIENT_ID` | `appId` de l'application Entra ID créée ci-dessus |
| `AZURE_TENANT_ID` | `tenantId` de l'annuaire Azure |
| `AZURE_SUBSCRIPTION_ID` | ID de l'abonnement *Azure for Students* |
| `SONAR_TOKEN` | Jeton d'analyse SonarQube / SonarCloud |
| `SONAR_HOST_URL` | `https://sonarcloud.io` (ou URL de votre serveur SonarQube) |

### Variables (`Repository variables`)
| Nom de la variable | Exemple de valeur |
| :--- | :--- |
| `AZURE_WEBAPP_NAME` | `documind-ai-prod` |
| `AZURE_WEBAPP_URL` | `https://documind-ai-prod.azurewebsites.net` |
| `MIN_F1_THRESHOLD` | `0.85` *(optionnel, défaut `0.85`)* |
| `MAX_P95_MS` | `500` *(optionnel, défaut `500`)* |
| `MAX_ERROR_RATE` | `0.01` *(optionnel, défaut `0.01`)* |

---

## 3. Démarrage de la stack Monitoring (Prometheus + Grafana)

1. Dans `monitoring/prometheus.yml`, remplacer `VOTRE-HOTE-AZURE.azurewebsites.net` par `<AZURE_WEBAPP_NAME>.azurewebsites.net` (sans `https://`).
2. Démarrer la stack locale :
   ```bash
   cd monitoring
   docker compose up -d
   ```
3. Accès locaux sécurisés (`127.0.0.1` uniquement) :
   - **Prometheus** : http://127.0.0.1:9090 (`/targets` et `/alerts`)
   - **Grafana** : http://127.0.0.1:3000 (`admin` / `admin` par défaut) → dossier **DocuMind MLOps** → dashboard **« DocuMind AI – Production Monitoring »** (8 panneaux + 3 règles d'alerte provisionnées automatiquement).

---

## 4. Checklist des 10 Expérimentations de Validation (Partie 11)

Exécuter chaque test sur une branche ou un commit dédié pour démontrer l'efficacité des **Quality Gates CI/CT/CD/CM** :

| # | Expérimentation | Action à effectuer | Résultat attendu dans le pipeline / monitoring | Remise en état |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Casser Ruff (Lint)** | Ajouter `import os, sys` inutilisé en haut de `backend/app/main.py` et pousser. | Échec immédiat du job **`1. quality`** (`F401`/`E401`), jobs suivants annulés/ignorés. | Retirer l'import (`ruff check . --fix`). |
| **2** | **Casser Black (Formatage)** | Écrire une ligne de code Python de > 120 caractères mal indentée et pousser sans `black .`. | Échec du job **`1. quality`** sur `black --check .` (`would reformat`). | Lancer `black .` et pousser. |
| **3** | **Casser Pytest (Tests unitaires)** | Forcer `assert resp.status_code == 500` dans `tests/test_api_mlops.py` et pousser. | Échec du job **`2. tests`**, upload de `pytest-report.xml` dans `test-reports`, blocage de `sonarqube` et `deploy`. | Restaurer `assert resp.status_code == 200`. |
| **4** | **Casser SonarQube Quality Gate** | Introduire un bug/vulnérabilité (ex. division par zéro ou appel d'un `str`) ou baisser la couverture sous le seuil. | Échec du job **`3. sonarqube`** (`Quality Gate failed` grâce à `sonar.qualitygate.wait=true`), blocage de `training`. | Corriger l'alerte SonarQube. |
| **5** | **Casser la Gate MLflow (`MIN_F1_THRESHOLD`)** | Passer la variable GitHub `MIN_F1_THRESHOLD` à `0.9999` et relancer le workflow. | Échec du job **`4. training`** avec `ValueError: Model validation failed`, aucun déploiement. | Remettre `MIN_F1_THRESHOLD=0.85`. |
| **6** | **Casser la Gate JMeter (`P95 > 500 ms`)** | Passer la variable GitHub `MAX_P95_MS` à `1` (ou injecter `time.sleep(0.6)` dans `/api/v1/predict/classify`). | Échec du job **`5. performance`** avec `ValueError: Performance validation failed` ; rapport HTML uploadé dans `performance-reports`. | Remettre `MAX_P95_MS=500` (et retirer `sleep`). |
| **7** | **Correction & Déploiement auto de bout en bout** | Pousser le code propre sur `main`. | Les **6 jobs** (`quality` → `tests` → `sonarqube` → `training` → `performance` → `deploy`) passent au vert ; Smoke Tests Azure HTTP 200. | État nominal atteint. |
| **8** | **Changement d'hyperparamètre (CT MLflow)** | Modifier `C=2.0` en `C=1.5` dans `ai_pipeline/train_mlflow.py`, commiter et pousser. | Le job **`4. training`** compare les 3 modèles, trace les nouveaux runs dans `mlflow-reports`, valide le F1 et déploie automatiquement le nouveau `.pkl`. | Conserver la meilleure configuration. |
| **9** | **Arrêt App Service & Alerte Indisponibilité** | Exécuter `az webapp stop -g "$RG_NAME" -n "$APP_NAME"` et attendre > 1 minute. | Le panneau **1. Disponibilité** passe à **`DOWN (0)`** (rouge) ; l'alerte **`DocuMindApiDown` (`up == 0` pendant 1m)** passe en état **Firing**. | Exécuter `az webapp start -g "$RG_NAME" -n "$APP_NAME"`. |
| **10** | **Trafic multi-classes & Observation Grafana** | Envoyer 50 requêtes `curl` variées (`FACTURE`, `BON_COMMANDE`, `RIB`, `ATTESTATION`, `AUTRE`) vers `$APP_URL/api/v1/predict/classify`. | Mise à jour en direct des **8 panneaux Grafana** : compteur total, req/s, latence moyenne, P95, jauge 5xx à `0%`, camembert des classes et mémoire RSS. | Fin de la validation Partie 11. |

### Script rapide pour l'Expérimentation 10 (génération de trafic multi-classes)
```bash
APP_URL="https://${APP_NAME}.azurewebsites.net"
for txt in \
  "FACTURE N° FAC-2026-101 Total HT 5000 MAD TVA 20% Total TTC 6000 MAD" \
  "BON DE COMMANDE N° PO-2026-202 Acheteur DocuMind Livraison souhaitée Total TTC 8400 MAD" \
  "RELEVE D'IDENTITE BANCAIRE RIB Titulaire Attijariwafa Bank IBAN MA64011780000012345678901234 BIC BCMAMAMC" \
  "ATTESTATION DE REGULARITE FISCALE Direction Générale des Impôts Valable jusqu'au 2027-06-30" \
  "Note interne d'information générale réunion trimestrielle"
do
  for _ in $(seq 1 10); do
    curl -sS -X POST "$APP_URL/api/v1/predict/classify" \
      -H "Content-Type: application/json" \
      -d "{\"text\": \"$txt\"}" > /dev/null
  done
done
echo "50 requêtes envoyées avec succès vers $APP_URL"
```
