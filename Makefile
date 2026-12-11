.PHONY: install data train evaluate serve test
install:
	pip install -r requirements.txt && pip install -e .
data:
	python scripts/generate_data.py
train: data
	python scripts/train_all.py
evaluate:
	python scripts/evaluate.py
serve:
	uvicorn rainflood.api.main:app --host 0.0.0.0 --port 8000
test:
	pytest -q
