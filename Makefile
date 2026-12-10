PROD = docker compose -f docker-compose.prod.yaml

.PHONY: dev down logs test prod-up prod-down prod-logs gpu-check

dev:        ## UI + API en local avec le GPU, code synchronisé (Compose Watch), rechargement auto
	docker compose up --build --watch

down:
	docker compose down

logs:
	docker compose logs -f --tail=200

test:       ## tests des deux services, détecteurs factices (--build : le code est dans l'image)
	docker compose run --rm --build --no-deps -e INSPECTOR_FAKE=1 backend pytest -q
	docker compose run --rm --build --no-deps gradio pytest -q

prod-up:    ## --remove-orphans : retire l'ancien conteneur unique defect-inspector
	$(PROD) up -d --build --remove-orphans

prod-down:
	$(PROD) down

prod-logs:
	$(PROD) logs -f --tail=200

gpu-check:  ## doit lister une seule carte
	$(PROD) exec api nvidia-smi -L
