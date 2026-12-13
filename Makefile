.PHONY: help install dev lint format test etl eda train export-bi run-all api up down bootstrap clean
PY ?= python

help:           ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n",$$1,$$2}'
install:        ## runtime install
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
dev:            ## developer install (+ pre-commit hooks)
	$(PY) -m pip install -r requirements/dev.txt && $(PY) -m pip install -e . && pre-commit install
lint:           ## ruff lint + format check
	ruff check .
format:         ## auto-format
	ruff check --fix .
test:           ## unit tests with coverage
	pytest --cov --cov-report=term-missing
etl:            ## ingest + validate + transform
	retail-forecast etl
eda:            ## exploratory figures -> reports/figures
	retail-forecast eda
train:          ## train XGBoost + LSTM, register, promote if the gate passes
	retail-forecast train
export-bi:      ## write Power BI marts -> data/marts
	retail-forecast export-bi
run-all:        ## etl -> eda -> train -> export-bi
	retail-forecast run-all
api:            ## run the API locally (hot reload)
	uvicorn --factory retail_forecast.api.app:create_app --reload --port 8000
bootstrap:      ## docker: build images and run the full pipeline once
	docker compose build && docker compose --profile tools run --rm pipeline
up:             ## docker: API + Airflow + Postgres
	docker compose up -d
down:
	docker compose down
clean:          ## remove generated artefacts (keeps sample data)
	rm -rf data/processed/*.csv data/processed/*.json models/registry/runs models/registry/production.json reports/figures/*.png reports/*.json .pytest_cache .ruff_cache
