# AI 개발 환경은 Python 3.14이며 Docker(python:3.14-slim)와 같다. 의존성은 pip로 설치한다.
PYTHON ?= python3.14

proto:
	buf generate

proto-ai:
	./ai/scripts/generate_proto.sh

backend:
	cd backend && bash ./gradlew bootRun

install-ai:
	cd ai && $(PYTHON) -m venv .venv && ./.venv/bin/pip install -r requirements-dev.txt

ai:
	cd ai && PYTHONPATH=src:src/app/generated .venv/bin/python -m app.grpc_main

up:
	docker compose up -d

test-ai: proto-ai
	cd ai && .venv/bin/pytest

test-backend:
	cd backend && bash ./gradlew test

# AI 테스트를 먼저 돌려 backend 테스트 실패와 관계없이 결과를 확인한다.
test: test-ai test-backend

.PHONY: proto proto-ai backend install-ai ai up test-ai test-backend test
