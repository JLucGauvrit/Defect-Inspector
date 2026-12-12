#!/usr/bin/env bash
# Vérifie que `make prod-up` ne peut pas rester bloqué ni saturer la VM à cause de docker-compose.prod.yaml.
#
#  1. Structure du vrai fichier (docker compose config) :
#     - un seul service construit l'image api (sinon elle est exportée et décompressée deux fois) ;
#     - weights-sync réutilise cette image, sans build, avec pull_policy: never (pas de recherche sur Docker Hub) ;
#     - ordre de démarrage : weights-sync terminé en succès, puis api saine, puis ui.
#  2. Démarrage réel avec des images bouchons (tests/compose/stub.yaml), comme `make prod-up` :
#     `up -d --build --remove-orphans --wait` doit finir à temps, weights-sync sortir en 0,
#     api et ui être saines, et l'image api n'être exportée qu'une fois.
#
# Usage : bash tests/compose/check_prod.sh (depuis n'importe où ; docker et python3 nécessaires).
# PYTHON=python pour un autre interpréteur. Lancé par la CI (job compose de ci.yml).
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-python3}
PROD=(docker compose -f docker-compose.prod.yaml)
TEST=(docker compose -p defect-inspector-compose-test -f docker-compose.prod.yaml -f tests/compose/stub.yaml)
WAIT_TIMEOUT=${WAIT_TIMEOUT:-180}

echo "== 1. Structure de docker-compose.prod.yaml"
"${PROD[@]}" config --format json | "$PYTHON" -c '
import json, sys

services = json.load(sys.stdin)["services"]
errors = []

def check(ok, message):
    if not ok:
        errors.append(message)

api, sync, ui = services["api"], services["weights-sync"], services["ui"]
image = api.get("image")
check(image == "defect-inspector-api:prod", f"api : image {image!r}, attendu defect-inspector-api:prod")
check("build" in api, "api : pas de build, l image api ne serait jamais construite")

builders = sorted(name for name, s in services.items() if "build" in s and s.get("image") == image)
check(builders == ["api"], f"image {image} construite par {builders} : un seul service doit la construire (api)")

check("build" not in sync, "weights-sync : build présent, l image api serait construite deux fois")
sync_image, sync_pull = sync.get("image"), sync.get("pull_policy")
check(sync_image == image, f"weights-sync : image {sync_image!r}, attendu celle de api ({image})")
check(sync_pull == "never",
      f"weights-sync : pull_policy {sync_pull!r}, attendu never (image locale, absente de Docker Hub)")
check(sync.get("restart") == "no", "weights-sync : restart doit valoir no (tâche qui se termine)")

dep = api.get("depends_on", {}).get("weights-sync", {}).get("condition")
check(dep == "service_completed_successfully", f"api : depends_on weights-sync {dep!r}")
dep = ui.get("depends_on", {}).get("api", {}).get("condition")
check(dep == "service_healthy", f"ui : depends_on api {dep!r}")

for message in errors:
    print("ÉCHEC :", message)
if errors:
    sys.exit(1)
print("OK : api seul construit", image, "; weights-sync la réutilise (pull_policy never) ; ordre sync, api, ui")
'

echo "== 2. Démarrage réel avec images bouchons (timeout ${WAIT_TIMEOUT} s)"
log=$(mktemp)
cleanup() {
    "${TEST[@]}" down -v --rmi all --remove-orphans >/dev/null 2>&1 || true
    rm -f "$log"
}
trap cleanup EXIT
cleanup
# Image absente au départ : si weights-sync passait avant le build, Compose devrait la chercher sur Docker Hub.
docker image rm defect-inspector-api:compose-test defect-inspector-ui:compose-test >/dev/null 2>&1 || true

status=0
"${TEST[@]}" --progress plain up -d --build --remove-orphans --wait --wait-timeout "$WAIT_TIMEOUT" >"$log" 2>&1 || status=$?
if [ "$status" -ne 0 ]; then
    cat "$log"
    "${TEST[@]}" ps -a || true
    "${TEST[@]}" logs --no-color || true
    echo "ÉCHEC : up --wait sorti en $status"
    exit 1
fi

# Une étape BuildKit (#N) affiche « naming to » au début et à la fin : compter les étapes distinctes.
exports=$(grep 'naming to docker.io/library/defect-inspector-api:compose-test' "$log" \
    | grep -o '^#[0-9]*' | sort -u | wc -l | tr -d ' ')
if [ "$exports" -ne 1 ]; then
    cat "$log"
    echo "ÉCHEC : image api exportée $exports fois, attendu 1"
    exit 1
fi

sync_state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' defect-inspector-test-weights-sync)
if [ "$sync_state" != "exited 0" ]; then
    "${TEST[@]}" logs --no-color weights-sync || true
    echo "ÉCHEC : weights-sync dans l état « $sync_state », attendu « exited 0 »"
    exit 1
fi

for c in defect-inspector-test-api defect-inspector-test-ui; do
    health=$(docker inspect -f '{{.State.Health.Status}}' "$c")
    if [ "$health" != "healthy" ]; then
        "${TEST[@]}" logs --no-color || true
        echo "ÉCHEC : $c dans l état « $health », attendu « healthy »"
        exit 1
    fi
done

echo "OK : up --wait fini, weights-sync sorti en 0, api et ui saines, image api exportée une fois"
