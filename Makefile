setup:
	uv sync

up:
	docker compose up -d

down:
	docker compose down

index:
	uv run python scripts/index_qdrant.py

eval:
	uv run python scripts/run_eval.py

demo:
	uv run python scripts/run_demo.py

api:
	uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload

ui:
	uv run streamlit run src/ui/app.py --server.port 8501

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts
