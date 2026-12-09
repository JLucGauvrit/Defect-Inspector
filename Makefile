-include .env
export

DEV  = docker compose -f compose.dev.yml
PROD = docker compose -f compose.prod.yml

.PHONY: dev dev-gpu test prod-up prod-logs prod-down prod-gpu-check

dev:            ## UI en local, CPU + détecteurs factices, rechargement auto
	$(DEV) up --build

dev-gpu:        ## UI en local avec la vraie carte (GPU_UUID requis dans .env)
	@test -n "$(GPU_UUID)" || (echo "GPU_UUID manquant : copie .env.example en .env"; exit 1)
	$(DEV) --profile gpu up --build inspector-gpu

test:
	$(DEV) run --rm inspector pytest -q

prod-up:
	@docker network inspect caddy >/dev/null 2>&1 || (echo "Réseau Docker 'caddy' introuvable"; exit 1)
	$(PROD) up -d --build

prod-logs:
	$(PROD) logs -f --tail=200

prod-down:
	$(PROD) down

prod-gpu-check: ## doit lister uniquement la RTX 2060 SUPER
	$(PROD) exec inspector nvidia-smi -L
