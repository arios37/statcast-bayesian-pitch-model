.PHONY: results data results-from-pitches test lint clean frontend-install frontend-dev frontend-build

# Refit every pitcher from the committed season summary and redraw the figures
results:
	python -m src.export_posteriors
	python -m src.report

# Download the 2025 season from Baseball Savant into data/
data:
	python -c "from src.data import get_data; print(f'{len(get_data(2025)):,} pitches')"

# Same as results, but recompute the summary from the downloaded pitches first
results-from-pitches:
	python -m src.export_posteriors --from-pitches
	python -m src.report

test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/

# Caches and downloads only. figures/ is committed, so it stays.
clean:
	rm -rf data/*.parquet data/*.nc data/*.csv
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
	rm -rf .pytest_cache .ruff_cache
	rm -rf *.egg-info src/*.egg-info
	rm -rf frontend/dist frontend/node_modules

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build
