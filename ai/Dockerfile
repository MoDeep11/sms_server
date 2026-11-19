FROM python:3.14-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace/ai

# dependency cache
COPY ai/requirements.txt ./

RUN python -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt

# application source
COPY ai/src ./src

# protobuf contracts
COPY contracts /workspace/contracts

# generated protobuf directory
RUN mkdir -p src/app/generated

# Python protobuf / gRPC 코드 생성
RUN .venv/bin/python -m grpc_tools.protoc \
    -I /workspace/contracts/proto \
    --python_out=src/app/generated \
    --pyi_out=src/app/generated \
    --grpc_python_out=src/app/generated \
    /workspace/contracts/proto/sms/ai/v1/sms_ai.proto \
    /workspace/contracts/proto/cv/v1/cv_service.proto


FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /workspace/ai/.venv /app/.venv
COPY --from=builder /workspace/ai/src /app/src
COPY ai/assets /app/assets

ENV PATH="/app/.venv/bin:$PATH"

# generated *_pb2_grpc.py 내부 import를 위해 포함
ENV PYTHONPATH="/app/src:/app/src/app/generated"

EXPOSE 50051

CMD ["python", "-m", "app.grpc_main"]
