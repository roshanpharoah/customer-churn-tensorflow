.PHONY: help install eda train evaluate test lint api demo docker-build docker-up clean

PYTHON ?= python
PORT ?= 8000

help:
	@echo "Customer Churn Prediction - available targets:"
	@echo "  make install       Install pinned Python dependencies"
	@echo "  make eda           Execute the EDA notebook and write figures"
	@echo "  make train         Train model variants and save the best model"
	@echo "  make evaluate      Evaluate once on the held-out test set"
	@echo "  make test          Run the pytest suite"
	@echo "  make lint          Run ruff"
	@echo "  make api           Serve FastAPI with Uvicorn (reload)"
	@echo "  make demo          One-command live visual demo; opens the browser"
	@echo "  make docker-build  Build the Docker image"
	@echo "  make docker-up     Run the API with docker compose"
	@echo "  make clean         Remove caches and generated artifacts"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

eda:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

train:
	$(PYTHON) -m src.train

evaluate:
	$(PYTHON) -m src.evaluate

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

api:
	$(PYTHON) -m uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT) --reload

demo:
	$(PYTHON) scripts/run_demo.py --port $(PORT)

docker-build:
	docker build -t customer-churn-api:latest .

docker-up:
	docker compose up --build

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', '__pycache__']]; [p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
