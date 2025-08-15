.PHONY: run train eval install test

run: train

train:
	@echo "Running the application..."
	@source .venv/bin/activate && python src/main.py train

eval:
	@echo "Evaluating the application..."
	@source .venv/bin/activate && python src/main.py eval

install:
	@echo "Installing dependencies..."
	@uv pip sync pyproject.toml

test:
	@echo "Running tests..."
	@source .venv/bin/activate && pytest
