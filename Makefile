.PHONY: run test bench demo serve api docker-build docker-run lint

run:
	uv run pytest -q
	uv run voiceguard demo
	uv run voiceguard bench --calls 10000 --concurrency 32

test:
	uv run pytest -v

bench:
	uv run voiceguard bench --calls 10000 --concurrency 32

demo:
	uv run voiceguard demo

serve:
	uv run streamlit run streamlit_app.py --server.port 8501

api:
	uv run voiceguard api --port 8000

docker-build:
	docker build -t voiceguard:latest .

docker-run:
	docker run --rm -p 8501:8501 -e GROQ_API_KEY="$${GROQ_API_KEY}" voiceguard:latest

lint:
	uv run ruff check src tests
