# STT·TTS 검증 및 공통 인터페이스 연동

## 실행 방법

모델 없는 계약 테스트는 저장소 루트에서 다음과 같이 실행한다.

```bash
cd ai
pytest
```

`pytest.ini`의 기본 필터는 `-m "not model"`이다. 실제 모델 검증은 모델과 레퍼런스 음성을 준비한 뒤
`pytest -m model`로 실행한다. 벤치마크는 아래와 같이 실행하며 결과 JSON과 WAV는 git에서 제외된다.

```bash
cd ai
TTS_REFERENCE_VOICE=assets/reference_voice.wav python scripts/benchmark_audio.py
```

서버의 `AI_AUDIO_BACKEND` 기본값은 `mock`이다. `real`을 지정한 경우에만 서버 조립 시 Whisper와 XTTS를
지연 import하고 모델을 로드한다. `STT_MODEL_SIZE`, `STT_DEVICE`, `STT_COMPUTE_TYPE`,
`TTS_REFERENCE_VOICE`로 구성을 바꿀 수 있다.

## 측정 상태

현재 작업 환경은 Linux, Python 3.14.4이다. 모델 가중치와 레퍼런스 음성이 제공되지 않아 실제 모델을
실행하지 않았으며 아래 수치는 모두 **미측정**이다. 측정하지 않은 값을 추정해 채우지 않았다.

| 항목 | 일반 | 의료 | 비고 |
|---|---:|---:|---|
| STT CER / WER | 미측정 | 미측정 | 실제 음성 및 모델 필요 |
| STT finalize 평균 / p50 / p95 | 미측정 | 미측정 | 벤치마크 실행 필요 |
| TTS 합성 지연 / RTF | 미측정 | 미측정 | 레퍼런스 음성 필요 |
| TTS→STT 재인식 CER | 미측정 | 미측정 | 합성 음성 기반 근사치 |

TTS 자연스러움, 숫자·영문·의료 약어의 한국어 발음, 긴 문장의 XTTS 문장 분할은 **청취 평가 필요**다.
벤치마크 입력 중 `audio_path`가 없는 문장을 XTTS로 만들면 같은 합성기 음성에 대한 재인식이므로 실제 화자,
억양, 소음에 대한 일반화 성능을 대표하지 않는다.

Python 3.14.4에서 모델 없는 테스트는 확인했다. torch 2.9.1, coqui-tts 0.27.5 및 모델 가중치의 실제
조합은 이 환경에서 설치·실행하지 못해 호환성을 확인하지 못했다. 설치가 실패하는 환경에서는 Python 3.13
가상환경 또는 프로젝트 Docker 이미지를 우회 실행 환경으로 사용하고, 결과 JSON에 실제 버전을 기록해야 한다.

## 인터페이스 결정

- 입력은 `PCM_S16LE`와 `WEBM_OPUS`를 지원한다. 컨테이너 없는 raw `OPUS`는 패킷 경계와 코덱 설정을
  계약에서 복원할 수 없으므로 `UnsupportedFormatError`로 거부한다.
- PCM은 feed에서 정렬 검사와 mono float32 변환까지만 하고 원본 sample rate로 누적한다. finalize에서 전체
  파형을 한 번만 선형 보간해 16 kHz로 바꾼다. 청크마다 보간할 때 생기는 경계 clamp와 길이 반올림 누적을
  피하기 위한 결정이다.
- WEBM은 feed에서 바이트를 누적하며 첫 청크의 EBML magic만 검사한다. 임의 바이트 위치는 Matroska block이나
  Opus packet 중간일 수 있으므로 PyAV 디코딩과 16 kHz 리샘플링은 finalize에서 정확히 한 번 수행한다.
  이 구조는 중간 청크 EOF 오판, resampler 조기 flush에 따른 샘플 누락, O(n²) 재디코딩을 없앤다. 디코딩이
  COMMIT 이후로 이동해 finalize 지연에는 포함되지만 실제 증가량은 아직 미측정이며 벤치마크가 feed와
  finalize 시간을 따로 기록한다.
- locale은 첫 feed에서 BCP-47의 첫 언어 부분을 소문자 ISO 코드로 정규화한다. `ko`, `ko-KR`, `ko_KR`은
  모두 `ko`가 된다. Engine의 Whisper 지원 언어 집합에 없는 `und`, `kor` 같은 값은 추론 전
  `UnsupportedFormatError`로 거부한다.
- 의료 프롬프트는 유지하며 `domain_context`가 있으면 같은 initial prompt 뒤에 상황으로 덧붙인다.
- confidence는 segment `avg_logprob`의 발화 길이 가중 평균에 `exp`를 적용하고 0~1로 제한한다.
  길이 또는 log probability 근거가 없으면 `None`이며 항상 `calibrated=False`다.
- STT 모델과 TTS 모델은 각각 Engine 인스턴스의 lock 하나로 직렬화한다. Whisper segment generator도 lock
  안에서 끝까지 소비한다. session close는 `threading.Event`로 즉시 취소를 알리고 진행 중 버퍼를 바로
  해제하지 않는다.
- XTTS는 파일 출력 API 대신 메모리 파형 API를 사용한다. float 파형을 clipping한 16-bit mono PCM으로
  바꾸고 표준 `wave` 모듈로 24 kHz WAV bytes를 만든다. speaker conditioning latent 사전 계산은 Coqui의
  고수준 API 버전별 차이가 커서 적용하지 않고 요청마다 `speaker_wav`를 넘긴다.
- `TTS_REFERENCE_VOICE`가 없거나 빈 문자열이면 `ai/assets/reference_voice.wav`를 사용한다. 상대 경로는 현재
  작업 디렉터리가 아니라 `ai/` 기준이고 절대 경로는 그대로 사용한다. Docker 이미지에는 `ai/assets`를
  `/app/assets`로 복사하므로 같은 기본 경로 규칙이 적용된다.

## 통합 중 확인한 문제

기존 `models.py`는 import만으로 torch, faster-whisper, Coqui TTS를 불러오고 모델까지 생성했다. 이를 삭제하고
각 Engine 생성자 안으로 지연 import와 모델 생성을 옮겼다. STT의 파일 경로 API는 session의 청크 decoder와
메모리 numpy 입력으로, TTS의 임시 파일 API는 메모리 WAV 반환으로 교체했다. 서버는 기존 mock 기본값을
유지하므로 환경변수를 추가하지 않은 배포와 테스트의 동작은 이전과 같다.

예외 입력의 기대 결과는 무음과 VAD가 모두 제거한 입력은 빈 transcript 정상 결과, 손상 WEBM은
`INVALID_MEDIA`, raw OPUS는 `UNSUPPORTED_MEDIA_FORMAT`, 빈 TTS text는 `ValueError`다. 백색잡음·0.2초 미만
음성·아주 긴 문장의 실제 모델 결과와 지연은 아직 미측정이다.
