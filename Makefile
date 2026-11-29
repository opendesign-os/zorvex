.PHONY: help dev-install format check openapi baseline build clean run chart

help:
	@echo "make dev-install  Install the workspace and its git hooks"
	@echo "make run          Run the dev server (zorvex dev)"
	@echo "make format       Format and fix the code with ruff"
	@echo "make check        Run CI's checks: format, lint, types, security, generated spec"
	@echo "make openapi      Regenerate docs/openapi.json from the code"
	@echo "make baseline     Regenerate the database baseline from the ORM (DATABASE_URI: an empty database)"
	@echo "make build        Build zorvex-api and zorvex-cli into dist/, as a release does"
	@echo "make chart        Lint, render and validate the Helm chart (needs Docker)"
	@echo "make clean        Remove caches and build output"

dev-install:
	uv sync --all-packages
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

run:
	uv run zorvex dev

format:
	uv run ruff format .
	uv run ruff check --fix .

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run ty check libs/zorvex-api/src/ libs/zorvex-cli/src/
	uv run bandit -q -c pyproject.toml -r libs/zorvex-api/src/ libs/zorvex-cli/src/
	$(MAKE) openapi
	git diff --exit-code -- docs/openapi.json

openapi:
	uv run --package zorvex-api python scripts/export_openapi.py

baseline:
	rm -f libs/zorvex-api/alembic/versions/0001_baseline.py
	cd libs/zorvex-api && uv run alembic revision --autogenerate -m baseline --rev-id 0001

build:
	rm -rf dist
	uv build --all-packages --out-dir dist

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .ty_cache .ruff_cache dist

HELM = docker run --rm -v "$(CURDIR)/charts/zorvex:/chart" alpine/helm:4.3.2
CHART_VALUES = --set image.repository=example/agent --set databaseUri=postgresql://u:p@db/z --set redisUri=redis://redis:6379/0
CRDS = https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json

CHART_EXTRAS = --set api.autoscaling.enabled=true --set worker.autoscaling.keda.enabled=true \
	--set ingress.enabled=true --set podMonitor.enabled=true

chart:
	$(HELM) lint /chart $(CHART_VALUES)
	$(HELM) template ci /chart $(CHART_VALUES) > charts/rendered.yaml
	$(HELM) template ci /chart $(CHART_VALUES) $(CHART_EXTRAS) >> charts/rendered.yaml
	docker run --rm -v "$(CURDIR)/charts:/work" ghcr.io/yannh/kubeconform:v0.7.0 -strict -summary \
		-schema-location default -schema-location '$(CRDS)' /work/rendered.yaml
	rm charts/rendered.yaml
