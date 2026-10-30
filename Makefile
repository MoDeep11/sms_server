proto:
	buf generate

backend:
	cd backend && ./gradlew bootRun

install-ai:
	cd ai && python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

ai:
	cd ai && .venv/bin/python -m app.main

up:
	docker compose up -d

test:
	cd backend && ./gradlew test
	cd ai && .venv/bin/pytest
