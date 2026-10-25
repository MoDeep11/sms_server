proto:
	buf generate

backend:
	cd backend && ./gradlew bootRun

ai:
	cd ai && uv run python -m app.main

up:
	docker compose up -d

test:
	cd backend && ./gradlew test
	cd ai && uv run pytest