VENV := .grok

.PHONY: install install-file-manager install-beat run generate-image generate-video batch concurrent edit-image edit-video edit-video-concurrent chain-edit-video chunk-edit-video image-to-video file-manager test test-cov test-stitch clean

install:
	uv pip install --python $(VENV)/bin/python -e . -r requirements-dev.txt

install-file-manager:
	uv pip install --python $(VENV)/bin/python -e ".[file-manager]"

install-beat:
	uv pip install --python $(VENV)/bin/python -e ".[beat]"

run:
	uv run --python $(VENV)/bin/python python -m grok $(ARGS)

generate-image:
	uv run --python $(VENV)/bin/python python scripts/generate_image.py

generate-video:
	uv run --python $(VENV)/bin/python python scripts/generate_video.py

batch:
	uv run --python $(VENV)/bin/python python scripts/generate_image_batch.py

concurrent:
	uv run --python $(VENV)/bin/python python scripts/generate_image_batch.py --strategy concurrent

edit-image:
	uv run --python $(VENV)/bin/python python scripts/edit_image.py

edit-video:
	uv run --python $(VENV)/bin/python python scripts/edit_video.py

edit-video-concurrent:
	uv run --python $(VENV)/bin/python python scripts/edit_video.py

chain-edit-video:
	uv run --python $(VENV)/bin/python python scripts/edit_video.py --mode chain

image-to-video:
	uv run --python $(VENV)/bin/python python scripts/image_to_video.py

file-manager:
	$(VENV)/bin/python -m uvicorn file_manager.app:app --reload --port 8000

test-stitch:
	$(VENV)/bin/python scripts/test_stitch.py $(ARGS)

test:
	$(VENV)/bin/pytest tests/ -v

test-cov:
	$(VENV)/bin/pytest --cov=src/xai_imagine --cov-report=term-missing

clean:
	rm -rf output/ dist/ build/ *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	find . -name "*.pyc" -delete
	find . -name ".coverage" -delete
