#!/usr/bin/env bash
# Génère la documentation Doxygen dans docs/html et affiche ses avertissements.
# Usage : bash docs/build.sh [--strict]   (--strict : sortie en 1 s'il reste un avertissement)
# La traduction française de Doxygen n'est plus tenue à jour : ses avertissements sont ignorés.
set -euo pipefail
cd "$(dirname "$0")/.."

log=$(mktemp)
trap 'rm -f "$log"' EXIT
doxygen Doxyfile 2> "$log"

warnings=$(grep -v -e 'output language "french"' -e 'since release' -e 'may appear in English' \
  -e '^[[:space:]]*$' "$log" || true)
[ -z "$warnings" ] && exit 0

echo "$warnings"
if [ "${1:-}" = "--strict" ]; then
  echo "::error::Doxygen a signalé des problèmes de documentation (voir ci-dessus)"
  exit 1
fi
echo "::warning::Doxygen a signalé des problèmes de documentation"
