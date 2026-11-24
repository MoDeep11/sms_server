# MLflow Tracking Server (modeep02)

MLflow **3.18.0** 서버를 Docker 컨테이너로 운영한다. 학습 환경(`ai/requirements-mlflow.txt`의 `mlflow-skinny`)과 의존성이 완전히 분리되어 있다.

| 항목 | 값 |
|---|---|
| 이미지 | `infra/mlflow/Dockerfile` (`sms-mlflow:3.18.0`, python:3.12-slim, 비root) |
| Metadata | 기존 `db`(PostgreSQL 15) 안의 전용 DB `mlflow` + 전용 role `mlflow` |
| Artifacts | named volume `sms_mlflow_artifacts` (`/mlflow/artifacts`), artifact 프록시(`--serve-artifacts`) |
| 포트 | 호스트 `127.0.0.1:${MLFLOW_PORT}` 전용(공개 포트 없음) |
| 공개 주소 | `https://sms-mlflow.hawon.dev` (Cloudflare Tunnel + Access) |
| 선택 실행 | Compose profile `mlflow` — 일반 `docker compose up -d`는 건드리지 않는다 |

## 파일

- `Dockerfile`, `requirements.txt` — 서버 이미지 (SQLAlchemy 2.0.58 고정. 2.1.x는 `postgresql://`을 psycopg3로 해석한다.)
- `entrypoint.sh` — 비밀번호를 URL 인코딩해 백엔드 URI를 만들고 `mlflow server` 실행
- `init-db.sh` — **멱등** DB/role 초기화 (존재 여부 확인 후 생성, 비밀번호만 재동기화, 다른 DB는 건드리지 않음)
- `migrate_sqlite_to_postgres.py` — 기존 SQLite 저장소를 ID 그대로 PostgreSQL로 복사 (dry-run 기본, 단일 트랜잭션, 커밋 전 전수 검증)
- `client/` — modeep03용 Cloudflare Access 헤더 플러그인

## 설정 (.env — 커밋 금지)

`.env.example`의 `MLFLOW_*` 항목을 루트 `.env`에 추가한다. `MLFLOW_DB_PASSWORD`는 `openssl rand -hex 24` 같은 URL-safe 값을 쓴다.

## 실행 / 중지 / 로그

```bash
cd /home/modeep02/sms_server/sms_server
docker compose --profile mlflow build mlflow                    # 빌드 (이 서비스만)
docker compose --profile mlflow up -d --wait mlflow             # DB 초기화 → 서버 기동 → healthy 대기
docker compose --profile mlflow ps                              # 상태
docker compose --profile mlflow logs -f mlflow                  # 로그
docker compose --profile mlflow stop mlflow                     # 중지 (데이터 유지)
docker compose --profile mlflow rm -sf mlflow                   # 컨테이너만 삭제 (볼륨·DB 유지)
curl -s http://127.0.0.1:${MLFLOW_PORT:-5001}/health            # OK
```

**금지:** `docker compose down -v`, `docker volume rm backend_pgdata ...`. `-v`는 DB·Redis 데이터까지 삭제한다.

## 기존 SQLite 서버(30 runs) 이전 및 5001 전환 — 승인 후 순서대로

> 현재 `127.0.0.1:5001`은 호스트 프로세스(`~/mlflow-data/mlflow.db`, SQLite)가 사용 중이고, 재부팅 시 `crontab`의 `@reboot /home/modeep02/start-mlflow.sh`가 다시 띄운다.

1. 쓰기 중지 공지 후 기존 서버 중지: `pkill -f 'mlflow server --backend-store-uri sqlite'`
2. **cron 비활성화**(`crontab -e`에서 `@reboot ... start-mlflow.sh` 주석 처리). 안 하면 재부팅 때 5001을 두고 경쟁한다.
3. 최종 백업(서버가 멈춘 상태): `sqlite3 ~/mlflow-data/mlflow.db ".backup '$HOME/mlflow-backup/final.db'"` 후 `chmod 644` 복사본을 마이그레이션에 사용. 원본 `~/mlflow-data`는 삭제하지 않는다.
4. `.env`의 `MLFLOW_PORT=5001`로 변경 후 `docker compose --profile mlflow up -d --wait mlflow` (빈 `mlflow` DB에 스키마가 생성됨)
5. dry-run → apply:
   ```bash
   B=/path/to/readable/dir   # final.db를 mlflow.db로 복사해 둔 디렉터리
   docker compose --profile mlflow run --rm --no-deps -v $B:/backup:ro --entrypoint python mlflow \
     /opt/mlflow/migrate_sqlite_to_postgres.py --sqlite /backup/mlflow.db            # dry-run
   docker compose --profile mlflow run --rm --no-deps -v $B:/backup:ro --entrypoint python mlflow \
     /opt/mlflow/migrate_sqlite_to_postgres.py --sqlite /backup/mlflow.db --apply
   ```
   `inserted=0`이 되는 재실행도 안전하다(PK 기준 ON CONFLICT DO NOTHING). **빈 대상에만 한 번** 실행한다. 기존 행은 갱신하지 않는다.
6. 확인: 실험/run 개수, `curl /health`, 클라이언트로 `search_runs`.

롤백: 컨테이너를 중지하고 `start-mlflow.sh`로 기존 서버를 다시 띄우면 된다. 원본 SQLite는 그대로다.

기존 30개 run은 과거 `benchmark.csv` 일괄 import(`run_type=historical_evaluation`, `import_key` 태그)로, 현재 학습 코드가 쓰는 `sms.identity` 태그가 없다. 따라서 **DB를 복사**해야 하고(ID 보존), `mlflow_campaign`으로 다시 import하면 중복이 아닌 별개의 run이 생긴다. 지금까지 업로드된 아티팩트는 없다(`mlartifacts` 디렉터리 없음). 아티팩트 URI는 `mlflow-artifacts:/<exp>/<run>/artifacts` 형태의 상대 경로라 포트/호스트가 바뀌어도 유효하다.

## Cloudflare (Zero Trust Dashboard)

**순서가 중요하다: Access 앱/정책을 먼저 만들고, 터널 라우트는 맨 마지막에 추가한다.** 라우트를 추가하는 순간 DNS가 공개된다.

1. **Access → Service Auth → Service Tokens → Create**: 이름 `modeep03-mlflow`. Client ID / Client Secret은 생성 직후 한 번만 보인다. 안전한 곳에 저장(Git 금지).
2. **Access → Applications → Add → Self-hosted**
   - Application domain: `sms-mlflow.hawon.dev`
   - Policy 1 `developers` — Action **Allow**, Include: 개발자 이메일(또는 허용 이메일 도메인/IdP 그룹)
   - Policy 2 `modeep03` — Action **Service Auth**, Include: Service Token `modeep03-mlflow`
   - 주의: 서비스 토큰은 `Allow`가 아니라 **`Service Auth`** 액션이어야 한다.
3. 비인증 차단 확인(터널 라우트를 추가하기 전에는 접속 자체가 안 되므로 라우트 추가 직후 즉시 확인): `curl -sI https://sms-mlflow.hawon.dev/` → 302(로그인 리다이렉트) 또는 403, MLflow 응답이 아니어야 한다.
4. **Networks → Tunnels → (기존 터널) → Published application routes → Add**: Hostname `sms-mlflow.hawon.dev`, Service `HTTP` / `127.0.0.1:5001`. 기존 호스트(`ssh`, `api-dask`, `sms-api`)는 그대로 둔다.
5. (선택, 방어 심화) 해당 라우트의 Additional settings에서 **Access → Protect with Access**를 켜 cloudflared가 Access JWT를 검증하게 한다.

제한: Cloudflare 프록시는 요청 본문 크기 제한(무료/Pro 100MB)이 있다. `SMS_MLFLOW_LOG_CHECKPOINT=true`로 큰 `best.pt`를 올리면 거부될 수 있다.

## modeep03 (학습 서버) 설정

**MLflow 3.18.0 클라이언트에는 Cloudflare 헤더를 위한 내장 설정이 없다.** `MLFLOW_TRACKING_USERNAME/PASSWORD/TOKEN`은 `Authorization` 헤더만 만들며 Access는 이를 읽지 않는다(로컬 모사로 403 확인). 지원되는 방법은 `mlflow.request_header_provider` entry point이고, `mlflow.utils.rest_utils.http_request`가 모든 REST 호출과 아티팩트 PUT/GET에 그 헤더를 병합한다. 그래서 학습 코드 변경 없이 이 저장소의 `client/` 플러그인을 설치한다.

```bash
# 학습 venv(Python 3.14 + mlflow-skinny==3.18.0)에서. numpy/torch에 영향 없음(의존성 0개)
pip install -r ai/requirements-mlflow.txt
pip install ./infra/mlflow/client

export MLFLOW_TRACKING_ENABLED=true
export MLFLOW_TRACKING_URI=https://sms-mlflow.hawon.dev
export MLFLOW_EXPERIMENT_NAME=sms-sign-recognition
# 아래 두 이름은 MLflow/Cloudflare가 아니라 이 플러그인이 정의한 것이다.
export SMS_CF_ACCESS_CLIENT_ID=<service token client id>
export SMS_CF_ACCESS_CLIENT_SECRET=<service token client secret>
```

토큰은 modeep03의 환경 파일(권한 600, Git 밖)에 두고 셸 히스토리에 남기지 않는다. 두 변수 중 하나라도 없으면 플러그인은 비활성이며 MLflow 동작은 그대로다. 인증이 막히면 기존 `TrainingTracker`가 경고를 한 번 남기고 그 학습에서만 추적을 끈다(학습은 계속된다). 나중에 `python -m sign_recognition.training.mlflow_tracking sync <dir>`로 다시 채울 수 있다.
