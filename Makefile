PROD = docker compose -f docker-compose.prod.yaml
CATEGORIES ?= metal_nut screw carpet
MODEL ?= patchcore
MODELS = patchcore efficientad yolo11n clipstral
BATCH_SIZE ?= 4
TRAIN = docker compose run --rm --build train
WEIGHTS_MODELS ?= $(MODELS)
# make eval : modèles à évaluer (vide : tous ceux qui ont des poids). CATEGORIES n'est passé à
# evaluate.py que s'il vient de la ligne de commande ou de l'environnement (sinon : toutes les
# catégories qui ont des poids).
EVAL_MODELS ?=

.PHONY: dev down logs test data train train-all eval publish-weights pull-weights prod-up prod-down prod-logs gpu-check

dev:        ## UI + API en local avec le GPU, code synchronisé (Compose Watch), rechargement auto
	docker compose up --build --watch

down:
	docker compose down

logs:
	docker compose logs -f --tail=200

test:       ## tests des deux services, détecteurs factices (--build : le code est dans l'image)
	docker compose run --rm --build --no-deps -e INSPECTOR_FAKE=1 backend pytest -q
	docker compose run --rm --build --no-deps gradio pytest -q

data:       ## MVTec AD dans ./data, découpage dans backend/configs/splits, exemples Gradio
	docker compose run --rm --build prepare-data --categories $(CATEGORIES)

train:      ## make train MODEL=patchcore CATEGORIES=metal_nut (virgules ou espaces) [BATCH_SIZE=4]
	$(TRAIN) scripts/train.py --model $(MODEL) --categories $(CATEGORIES) --batch-size $(BATCH_SIZE)

eval:       ## benchmark sur le holdout -> backend/results/benchmark.json [EVAL_MODELS="patchcore yolo11n"] [CATEGORIES=metal_nut]
	$(TRAIN) scripts/evaluate.py \
	  $(if $(EVAL_MODELS),--models $(EVAL_MODELS)) \
	  $(if $(filter command line environment,$(origin CATEGORIES)),--categories $(CATEGORIES))

train-all:  ## tous les modèles, l'un après l'autre, sur CATEGORIES
	set -e; for m in $(MODELS); do \
	  $(TRAIN) scripts/train.py --model $$m --categories $(CATEGORIES) --batch-size $(BATCH_SIZE); \
	done

publish-weights:  ## publie les poids de MODEL pour CATEGORIES sur le Hub (HF_TOKEN en écriture dans .env)
	$(TRAIN) -m inspector.hub push --model $(MODEL) --categories $(CATEGORIES)

pull-weights:     ## télécharge les poids publiés dans le volume local, puis préchauffe les détecteurs
	$(TRAIN) -m inspector.hub sync

prod-up:    ## --remove-orphans : retire l'ancien conteneur unique defect-inspector
	$(PROD) up -d --build --remove-orphans

prod-down:
	$(PROD) down

prod-logs:
	$(PROD) logs -f --tail=200

gpu-check:  ## doit lister une seule carte
	$(PROD) exec api nvidia-smi -L
