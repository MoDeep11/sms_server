"""Render handover and benchmark from completed immutable experiment evidence."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import statistics
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',type=Path,default=ROOT/'ai/artifacts/cv15-final-v2')
    args=parser.parse_args();experiment=args.experiment.resolve()
    summary=json.loads((experiment/'reports/summary.json').read_text())
    if not summary['status'].startswith('completed'):raise ValueError('Experiment incomplete')
    names={'bilstm':'BiLSTM','tcn':'TCN','stgcn':'ST-GCN'}
    deployment=json.loads((ROOT/'ai/config/cv-deployment.json').read_text())
    default=deployment['default_model'];selected=names[default]
    benchmark_selected=names[summary['selection']['default_model']]
    deployed=next(r for r in summary['rows'] if r['model']==default and r['seed']==42)
    deployed_acceptance=deployed['calibration']['acceptance']
    accepted_n=round(deployed_acceptance['coverage_all']*deployed['quality']['all']['sentences'])
    accepted_correct=round(deployed_acceptance['exact_accuracy_accepted']*accepted_n)
    experiment_label=str(experiment.relative_to(ROOT)) if experiment.is_relative_to(ROOT) else str(experiment)
    development_comparison=', '.join(f"{names[r['model']]}{r['mean_multi_wer']:.6f}" for r in summary['selection']['candidates'])
    delta=summary['latency']['bilstm']['cv_result']['p95_ms']['process_median']-summary['latency']['tcn']['cv_result']['p95_ms']['process_median']
    completed=datetime.fromisoformat(summary['completed_utc']).astimezone(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    service=json.loads((ROOT/'ai/config/cv-service-verification.json').read_text())
    service_tests=service['regression_tests']['passed']
    live_example=service['video_smoke']['paths']['normal']
    def aggregate(rows,key):
        values=[r[key] for r in rows]
        return f'{statistics.mean(values)*100:.4f} ± {statistics.stdev(values)*100:.4f}'
    quality=['| 모델 | 입력/모델 시간축 | Multi Macro F1 % ↑ | WER % ↓ | 문장 완전 일치 % ↑ |',
             '|---|---|---:|---:|---:|']
    for model in names:
        original=json.loads((ROOT/'ai/artifacts'/ {'bilstm':'sentence-bilstm-gpu-benchmark-v1','tcn':'sentence-tcn-gpu-benchmark-v1','stgcn':'sentence-stgcn-gpu-seed42-v1'}[model]/'reports/summary.json').read_text())
        rows=[r for r in summary['rows'] if r['model']==model]
        for label,values in [('원래 약30fps / 원래 시간축',[r['test']['closed_multi'] for r in original['rows']]),
                              ('15fps / 직접15fps',[r['native15_quality']['multi'] for r in rows]),
                              ('15fps / 보간 복원30fps',[r['quality']['multi'] for r in rows])]:
            quality.append(f"| {names[model]} | {label} | {aggregate(values,'aligned_token_macro_f1_ref_supported')} | {aggregate(values,'wer')} | {aggregate(values,'sentence_exact_match')} |")
    latency=['| 모델 seed42 | 직접15fps gloss p50/p95 ms | 15→30 복원+gloss p50/p95 ms | 15→30 복원+CTC점수/보정/질문 p50/p95 ms |',
             '|---|---:|---:|---:|']
    for model in names:
        def pair(scope):
            d=summary['latency'][model][scope]
            return f"{d['p50_ms']['process_median']:.3f} / {d['p95_ms']['process_median']:.3f}"
        latency.append(f"| {names[model]} | {pair('native15_gloss')} | {pair('gloss')} | {pair('cv_result')} |")
    size=['| 모델 seed42 | 활성 파라미터 | FP32 TorchScript MiB | 모델별 보정/질문 profile KiB |', '|---|---:|---:|---:|']
    calibration=['| 모델 seed42 | 문장 Brier 원점수→보정 | 문장 ECE10 원점수→보정 | 토큰 Brier 원점수→보정 | 수락 비율/수락 문장 완전 일치율 % |',
                 '|---|---:|---:|---:|---:|']
    for model in names:
        row=next(r for r in summary['rows'] if r['model']==model and r['seed']==42)
        source=json.loads((ROOT/'ai/artifacts'/ {'bilstm':'sentence-bilstm-gpu-benchmark-v1','tcn':'sentence-tcn-gpu-benchmark-v1','stgcn':'sentence-stgcn-gpu-seed42-v1'}[model]/'reports/summary.json').read_text())
        original=next(r['size'] for r in source['rows'] if r['seed']==42)
        size.append(f"| {names[model]} | {original['active_inference_parameters']:,} | {original['export_artifact_bytes']/2**20:.3f} | {row['aux_profile_bytes']/1024:.2f} |")
        c=row['calibration']
        def cal_pair(raw,cal,key):
            return f"{c[raw][key]:.5f} → {c[cal][key]:.5f}" if c[cal] else '보정 데이터 부족'
        acceptance=c.get('acceptance')
        accepted=f"{acceptance['coverage_all']*100:.2f} / {acceptance['exact_accuracy_accepted']*100:.2f}" if acceptance and acceptance['exact_accuracy_accepted'] is not None else '미제공'
        calibration.append(f"| {names[model]} | {cal_pair('sequence_raw','sequence_calibrated','brier')} | {cal_pair('sequence_raw','sequence_calibrated','ece10')} | {cal_pair('token_raw','token_calibrated','brier')} | {accepted} |")
    q=summary['question'];qtable=['| 구분 | 유효/전체 표본 | 질문 수 | Precision | Recall | 질문 F1 | 비질문 오탐률 | AP |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,d in [('개발 REAL08',q['development']),('Test REAL17/18',q['test'])]:
        qtable.append(f"| {label} | {d['n']}/{d.get('total_test',d['n'])} | {d['positive']} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['false_positive_rate']:.4f} | {d['average_precision']:.4f} |")
    question_assessment=('질문 인식 성능은 제한적이다. 현재 데이터를 이용한 기능 구현·평가를 완료했지만, 자연 문장 질문을 안정적으로 판별하는 완성된 문법 모델로 주장하지 않는다.'
                         if q['test']['f1']<.8 else '이 기존 데이터에서의 질문 판별 성능이며 새로운 수행자·자연 문장 조합으로 일반화 검증한 결과는 아니다.')
    report=f'''# 최종 CV 벤치마크 — 15fps·confidence·질문 판별

모델 비교 완료: **{completed}**. 진행 현황 갱신: **2026-10-28**. 기준 실험: `{experiment_label}`. 기계 판독 근거는 [최종 evidence](ai/config/cv15-final-evidence.json), 현재 구현은 [CV 인수인계](cv_ai.md), 실행 검사는 [서비스 검증 기록](ai/config/cv-service-verification.json)을 따른다. 과거 자료는 로컬 `cv_ai_ignore/`에 통합 보관하며 Git에서 제외한다.

## 0. 현재 진행사항과 평가 범위

| 항목 | 현재 상태 | 근거와 범위 |
|---|---|---|
| 세 모델 학습 | BiLSTM·TCN·ST-GCN 각3seed 완료 | 기존 GPU checkpoint9개 사용. API 연결을 위해 gloss 모델 전체를 다시 학습하지 않음 |
| 공통 인식 품질 비교 | 약30fps·직접15fps·15→30 복원 비교 완료 | 동일 corpus/split의 OpenPose 키포인트 평가. 직접15fps와 보간 경로의 점수를 구분 |
| GPU 속도·모델 크기 | 비교 완료 | TITAN Xp 단일 요청, 독립27process/raw39,987건. 서비스 전체 지연과 구분 |
| 배포 모델 | TCN seed42 사용 | 사용자 선택. 배포 seed42와3seed 평균의 정확도 순위 차이를 아래에 명시 |
| confidence·질문 모델 | OpenPose 보정·개발·Test 평가 완료 | MediaPipe에도 추정 confidence 반환. 질문 Test F1=45.45% |
| CV 내부 서비스 | JPEG→MediaPipe→TCN→Protobuf 구현·실행 확인 | 회귀 {service_tests}개, 한 MP4의 일반/질문 비활성 경로와 prefix preview 확인 |
| MediaPipe 정량 평가 | 전체 정확도·확률 보정 평가 미실시 | 사용자(CV 담당)의 단순 후속 고려사항. 현재 confidence 반환·연동을 차단하지 않음 |
| 외부 전체 통역 연동 | CV 외부 담당 범위 | STOMP 공통 봉투·DB ACK·LLM/TTS·첫 음성 재생까지의 검증은 이번 CV 결과에 포함하지 않음 |

서비스 실행 예제는 {live_example['input_frames']}개 관측 프레임을 {live_example['model_frames']}개 모델 프레임으로 처리해 `여기/명동/지하철`, confidence 약 {live_example['confidence']:.5f}, `is_question=false`를 반환했다. 이 숫자는 **한 영상에서의 출력 예제**이며 MediaPipe 정답 확률 검증·새 인식 정확도·p95 벤치마크가 아니다. 기존 품질/속도 표의 수치는 변경하지 않았다.

### 현재 해석의 한계

- **데이터 일반화:** Test 수행자는2명이고 Test1,187개 중1,186개 정답 gloss 배열이 Train에도 있다. 수행자 분리 결과이며 새로운 문장 조합·자연 대화·실제 사용자 일반화를 보장하지 않는다. 원본 MP4 전량 내용/hash 중복 감사도 별도다.
- **시간축·실시간성:** 15fps의 누락 시각 정보를 보간으로 새로 얻은 것은 아니다. 현재 TCN은 noncausal 전체 문장 CTC이며 FLUSH 뒤 확정한다. prefix preview는 변경 가능하고 causal 인식 성능을 평가한 결과가 아니다.
- **confidence:** OpenPose에서 보정한 점수를 MediaPipe에 전이해 반환한다. `TRANSFERRED_OPENPOSE15_UNVALIDATED`는 정보이고 이 상태만으로 결과를 막지 않는다. 정량 검증은 사용자(CV 담당)의 단순 고려사항이며 기존 QA·저신뢰 threshold는 유지한다.
- **질문:** Test 질문31개 중15개를 찾고16개를 놓쳤으며 비질문20개를 질문으로 오인했다. 전체 질문279개 중277개가 단일 gloss라 자연스러운 다중 gloss 의문문 판별 근거가 부족하다.
- **배포 성능:** GPU 표에는 JPEG·MediaPipe·큐 대기·네트워크·LLM/TTS가 모두 포함되지 않는다. 실제 웹캠/사용자 노트북·새 서비스의 GPU 부하·다중 사용자 p95·전체3초 목표는 별도 실측 대상이다.
- **입력 강건성:** QA는 완전한 no_sign/OOV 거절기가 아니다. 가림·조명·긴 촬영 공백·새 문장·개인 표정 calibration의 성능을 완료된 것으로 보고하지 않는다.

## 1. 최종 선택과 완료 범위

**배포 기본 모델은 {selected} seed42**다. 정확도를 우선한다는 사용자 요청에 따라 완료된 결과 검토 후 변경했다. [배포 설정](ai/config/cv-deployment.json)을 문서와 데모 패키지 생성에 함께 적용한다. 가중치·보정기·판정 threshold는 변경하지 않았다.

배포 대상 seed42의 전체 Test 문장 완전 일치율은 TCN 97.64%, BiLSTM 96.97%이고, 기존 검토 threshold를 통과한 문장 정확도는 TCN 99.45%, BiLSTM 98.34%다. 단, 수락 비율은 각각 76.58%, 96.38%로 다르므로 같은 처리 비율에서의 우열을 뜻하지 않는다. TCN은 오역 억제를 우선하되 검토 요청이 늘어나는 선택이다. 이 수락률·정확도는 OpenPose 평가 범위에 한정된다.

반면 **3seed 평균 multi F1·WER·문장 완전 일치는 BiLSTM이 더 좋다.** 개발 multi WER 평균은 {development_comparison}이었으며, 원래 개발 기준의 선택은 {benchmark_selected}이었다. 이 실험 선택과 동결 기록은 보존한다. TCN을 모든 정확도 지표의 1위로 해석하지 않는다. 현재 배포 변경은 Test 결과가 공개된 뒤의 사용자 결정이므로, TCN을 개발 데이터만으로 최종 선택했거나 Test가 선택에 전혀 관여하지 않았다고 주장하지 않는다. 새 독립 평가가 필요하다.

최종 CV 처리 p95의 BiLSTM-TCN 차이는 약 {delta:.2f}ms다. 속도와 크기는 부가 이점이며 정확도 우선 선택의 주된 근거로 삼지 않는다. 전체 3초 달성이나 모델 간 통계적 유의성을 주장하지 않는다.

최종 경로는 **OpenPose15fps 관측 → 좌표 보간으로 기존 모델의30fps 시간축 복원 → 문장 CTC+신뢰도 보정 / 별도 질문 판별기 → CV Result**다. 세 gloss 모델의 기존 GPU 가중치를 그대로 사용했으며 전체 재학습은 하지 않았다. 질문 분류기와 신뢰도 보정기만 별도로 학습했다.

15fps를 직접 넣으면 개발 평가에서 gloss 누락이 늘었다. 이를 보고 시간축 복원을 추가했으며, 이는 기존15fps 관측 사이의 보간이다. 삭제된 원본 프레임이나 새로운 시각 정보를 복구한 것이 아니다. 아래 표에서 **직접15fps와15fps입력/복원30fps를 분리**한다. 얼굴 질문 분기는 보간 전15fps 특징을 사용한다.

**MediaPipe 재추출·웹 일반화·LLM/TTS 전체3초 응답은 이번 평가 범위에 포함하지 않는다.** 카메라/영상 입출력 코드는15fps·PTS/도착시간·canonical 매핑에 맞게 수정했지만, MediaPipe에도 기존 보정기의 추정값을 반환하되 검증 상태를 분리해 표시한다.

## 2. 데이터와 누출 방지

- 공통 Train/Validation/Test=8,262/1,181/1,187문장. Test multi=1,099문장. Train 수행자14명, val REAL06/08, test REAL17/18이다.
- 질문 정답은 사용자가 확인한 정책을 적용했다. 의문형 표시가 있으면 문장 전체 질문, 없거나 비어 있으면 비질문이다. [라벨 계약](ai/config/question-label-contract-20261028.json)의 annotation/label hash를 검증했다.
- 질문 양성은 train216/val32/test31개다. 전체279개 중277개는 단일 gloss, 다중 gloss는2개다. Test 질문31개는 모두 단일 gloss다.
- 질문 분류기는 Train만 학습한다. **REAL06은 confidence/질문 점수 보정**, **REAL08은 후보/threshold/원래 실험 기본 모델 선택**에 사용했다. profile hash를 동결한 후 Test를 평가했다. 이후 배포 기본값 변경은 위 별도 설정에 기록했다.
- 기존 gloss checkpoint는 과거 val 전체로 선택한 자산이고 Test 관측 이력도 있다. 이번 작업을 새 독립 미관측 test나 전체 실험의 최초 사전등록으로 주장하지 않는다. 개발 확장 이력은 protocol에 남겼다.
- Train/Test 수행자·sample ID·촬영 단위 ID·원천 경로는 겹치지 않는다. 이는 manifest 식별자 감사이며 원본 MP4 전체의 hash/영상 내용을 전량 대조한 것은 아니다. Test1,187개 중1,186개의 정답 gloss 배열은 Train에도 있다. 익숙한 문장 구성의 새 수행자 평가이며 새 조합 일반화는 제한적이다.
- 원천 QA 실패 `NIA_SL_SEN0734_REAL17_F`는 기존 정책대로 빈 gloss 예측으로 분모에 포함했다. 유효 특징/질문 출력은1,186개이며 QA 거부는1개다.

## 3. 세 모델의30fps와15fps 인식 품질

각 품질은 seeds42/123/2026의 평균±표본 표준편차다. % 표기의 ±는 %p다. Macro F1은 Levenshtein 정렬 후 reference support가 있는 gloss의 corpus F1 평균이다. WER=(대치+삭제+삽입)/정답 토큰 수이며 낮을수록 좋다. 완전 일치는 gloss 배열 내용과 순서가 모두 같은 문장 비율이다.

{chr(10).join(quality)}

직접15fps는 기존 가중치의 입력 시간축을 바꾼 결과다. 최종 선택 경로의 높은 점수를 직접15fps 모델의 결과로 바꿔 말하지 않는다. 약30fps 원본 실험은 로컬 보관 `cv_ai_ignore/docs/pre-cv15/bench_mark_final.md`에 있다.

## 4. GPU 지연과 Model Size

동일 물리 GPU1 TITAN Xp, Torch2.9.1+cu126, eager FP32, batch1·동시 요청1·CPU intra4/inter1이다. 길이별 warmup20/측정100 및 실제 validation1,181개를 사용했고, 각 모델/구간마다 독립3 process를 순차 실행했다. 표는 process별 p50/p95의 중앙값이다. 같은 입력의 model-only 실행 직후 recognition을 재는 기존 순서 문제를 피했다.

{chr(10).join(latency)}

복원+gloss에는 보간/특징 재계산·CPU→GPU 전송·forward·decode가 포함된다. 마지막 열에는 CTC 발생 점수·문장/토큰 보정·얼굴 특징·질문 판별도 포함된다. RAM에 준비된 특징 이후의 처리이며 파일 읽기·모델 로드·영상 decode·MediaPipe·서비스 QA 어댑터/네트워크·LLM/TTS·브라우저 재생을 포함한 E2E가 아니다. CPU 전용 코어 격리나 고정 GPU 클럭은 적용하지 않았다.

{chr(10).join(size)}

Model Size는 같은 FP32 TorchScript 자체를 비교하고 auxiliary JSON을 별도 열로 표시했다. 공통 Python runtime·Torch/CUDA 설치·RAM/VRAM·optimizer는 이 열에서 제외한다. 노트북 패키지는 원본 eager checkpoint를 포함하므로 이 TorchScript 크기와 다르다. 실제 전달 파일의 bytes/hash는 `model-manifest.json`에 기록한다.

## 5. Confidence 보정 결과

CTC greedy의 non-blank 발생별 점수와 배열의 CTC log probability 등을 계산한다. 같은 gloss가 blank를 사이에 두고 반복되면 서로 다른 발생으로 보존한다. blank 프레임 점수를 평균해 문장 정답 확률로 쓰지 않는다.

- 토큰 보정 target은 편집 정렬된 각 예측 발생의 정답/오답이다. 삭제된 gloss는 출력 발생이 없으므로 토큰 점수만으로 잡을 수 없다.
- 문장 보정 target은 전체 배열 완전 일치다. `confidence`와 `sentence_confidence`는 같은 값이며 `confidence_scope=sentence_exact_match`다.
- 모델/seed별로 REAL06에서 표준화 로지스틱 보정기를 학습했다. REAL08에서 수락 비율80% 이상 조건의 수락 문장 정확도를 기준으로 review threshold를 선택하고 동결했다.

아래는 seed42의 유효 Test 입력 기준이며, 수락 비율은 QA 거부를 포함한 전체 요청 기준이다. Brier/ECE는 낮을수록 좋다. Test 숫자를 보고 보정이나 threshold를 바꾸지 않았다.

{chr(10).join(calibration)}

보정 전후 값이 모든 모델·모든 지표에서 개선된다고 보장하지 않는다. 보정값은 이 OpenPose15fps/시간축복원/decoder/가중치 조합에 묶인 점추정이다. 다른 수행자·카메라·MediaPipe에 대한 정답 확률 보장은 없다. 보정기 부재·출처 불명·입력 거부에서는 계산 불가 값을 null로 구분한다. MediaPipe는 사용자 요청으로 기존 보정기의 추정값을 반환하고 전이/미검증 상태를 표시한다. 저신뢰 때문에 토큰을 삭제하거나 LLM으로 추측해 채우지 않는다.

### 배포 TCN의 confidence 해석

`confidence=0.99`는 해당 평가 조건에서 **전체 gloss 배열이 내용과 순서까지 맞을 가능성**에 대한 추정이다. 수어 의미가 99% 전달됐다는 비율이나 모든 사용자에게 보장되는 정확도가 아니다. 단어 평균을 문장 확률로 쓰지 않으며, 질문 여부의 확률도 아니다. 단어 점수가 높아도 gloss 누락이나 배열 순서 오류로 문장이 틀릴 수 있다.

CTC에서 blank를 제외한 각 출력 발생의 log 점수·최저 점수·1/2위 점수 차이·발생 길이·입력 길이·출력 개수를 토큰 보정기에 넣는다. 문장 보정기는 토큰 점수 요약·최저 점수·출력/입력 길이·blank 비율·entropy·예측 배열의 CTC log probability·관측 프레임 비율을 사용한다. REAL06의 정답과 비교해 로지스틱 보정기를 학습하며 실제 추론에는 정답을 전달하지 않는다. 보정은 출력 gloss를 고치거나 재학습하지 않고 점수 해석을 조정한다.

TCN seed42의 문장 Brier는 0.02018→0.01968, ECE10은 0.01959→0.01148이다. ECE10은 10개 확률 구간의 평균 예측값과 실제 정답률 차이를 표본 수로 가중한 값이며, 1.15%p의 구간 평균 오차가 개별 문장의 ±1.15%p 오차 보장은 아니다. 토큰 Brier는 0.00477→0.00355, ECE10은 0.01388→0.00225다. 문장 보정의 Brier 개선은 작고, 문장 ROC-AUC는 0.9067→0.8538로 낮아졌으므로 오답을 점수순으로 찾는 능력까지 개선됐다고 주장하지 않는다.

기존 REAL08 기준 threshold는 {deployed_acceptance['threshold']:.2f}다. OpenPose Test 전체 1,187건 중 {accepted_n}건이 수락되고 그중 {accepted_correct}건이 완전 일치했다. 즉 수락 정확도 {deployed_acceptance['exact_accuracy_accepted']*100:.2f}%이며 {accepted_n-accepted_correct}건은 threshold를 통과해도 틀렸다. 나머지 {1187-accepted_n}건은 threshold 미달 또는 QA 실패다. 현재 runtime은 저신뢰를 `needs_review`로 표시하고 gloss를 함께 반환한다. 이 상태를 실제 통역 확정/음성 출력에서 어떻게 처리할지는 호출하는 서비스가 적용해야 한다. 이번 변경이 이를 자동 차단하는 backend 정책을 추가한 것은 아니다.

`question_confidence`는 별도 질문 양성 확률이다. 현재 질문 threshold는 0.197430이므로 0.22여도 `is_question=true`가 될 수 있다. 이는 질문 F1 기준 개발 선택이며 고신뢰 질문 판정을 뜻하지 않는다. MediaPipe 카메라/영상에도 기존 OpenPose 보정기의 문장·토큰 confidence와 유효한 질문 점수를 반환한다. 검증 상태는 `transferred_openpose15_unvalidated`이며 이 미검증 여부만으로 응답을 차단하지 않는다. 담당은 사용자(CV)이고 단순 후속 고려사항으로 로컬 보관 `cv_ai_ignore/implementation_problem.md`에 기록했다.

## 6. 학습형 is_question 결과

선택: **{q['selected']}**, threshold={q['threshold']:.6f}. 절대 얼굴 형상과 시간 구간 간 상대 변화 특징을 개발 데이터에서 비교했다. 눈 중심/눈 간 거리 기준 얼굴 국소 좌표를 사용하고3개 시간 구간의 통계·변화량을 요약한다. 상대 변화의 첫 구간은 실제 무표정이라고 가정하지 않는다. 문장 ID·수행자 ID·정답 tag·gloss 배열·문장 길이를 분류기 입력으로 쓰지 않았다.

후보는 정규화 로지스틱 회귀, 얕은 결정트리, 랜덤포레스트다. tree 분기는 train에서 자동 학습했으며 수동 눈썹 threshold를 작성하지 않았다. 질문 점수 보정은 REAL06, 모델·판정 threshold 선택은 REAL08의 질문 F1→낮은 오탐률 순으로 수행했다.

{chr(10).join(qtable)}

Test confusion: TP={q['test']['tp']}, FP={q['test']['fp']}, FN={q['test']['fn']}, TN={q['test']['tn']}, 판별 불가={q['test']['unavailable']}개. 항상 비질문이라고 해도 전체 accuracy는약97.4%이므로 이를 단독 성능 지표로 삼지 않았다. AP는 average precision이며 양성 precision-recall 성능을 요약한다.

**{question_assessment}** 얼굴 관측이 부족하면 `is_question=null`이다. `question_confidence`는 gloss confidence와 다른 target이며 별도 필드다. 얼굴의 기하 변화와 질문 의도 사이의 일반화는 추가 검증 대상이다.

## 7. 최종 runtime과 남는 한계

`SentenceSession`은 기존 시작/종료·전체 문장 CTC를 유지한다. 최신 profile을 지정하면15fps 입력/복원 정책, 단어·문장 confidence, 별도 질문 모델, QA/검토 상태를 통합한다. `glosses`와 기존 `predicted_glosses`를 함께 제공한다. `ctc_emission_span`은 모델 시간축의 발생 범위이고 물리적 단어 경계가 아니다. 보간 경로의 시간축은30fps이며 첫 제공 샘플 기준 emission 시간을 별도 표시한다.

MediaPipe 경로는15fps 목표, PTS 우선/불가 시 FPS 추정, 실제 도착시간 보존, pose visibility mask, 좌우/바깥 입술 순서를 맞춘 version2 매핑을 적용했다. 이 코드 수정은 MediaPipe 정확도 검증을 대신하지 않는다. 사용자 요청으로 MediaPipe 입력에도 기존 보정기의 confidence 추정값을 반환하며 `calibration_status=transferred_openpose15_unvalidated`, `question_status=experimental_domain_transfer`를 표시한다. 검증 여부는 정보이며 정상 결과를 막는 조건으로 사용하지 않는다. 입력 QA와 기존 confidence threshold 처리는 유지한다.

3초 목표의 잠정 경계는 종료 버튼→첫 통역 음성 재생이다. 위 GPU 수치로 달성을 선언하지 않는다. MediaPipe/영상 처리·LLM·TTS·대기·전송을 포함한 실측, no_sign/OOV·조작 동작·긴 문장·새 문장 조합의 거절/강건성 평가는 후속 과제다. 현재 QA는 완전한 비수어 탐지기나 문법 판별기가 아니다.

## 8. 재현과 보존

- [최종 검증 결과](ai/config/cv15-final-verification.json): 회귀176개, 특징10,629개 hash/시간/차분, 동결 profile9개,27개 latency process의 raw39,987건 hash와 p50/p95 재계산을 확인했다. 질문 runtime은 유효 Test1,186개에서 평가용 특징과 동일 점수/판정을 반환했다.
- 독립 노트북 패키지에서3개 모델의 일반/질문 예제6개와 실제 MP4 한 개의 MediaPipe 처리 경로를 확인했다. MP4 한 개의 실행 성공은 정확도 벤치마크가 아니다. 물리 웹캠/GUI와 사용자의 실제 노트북 환경은 직접 시험하지 않았다.
- 유지 코드: `ai/src/cv_pipeline/cv_result.py`, `sentence_session.py`, `extract_mediapipe.py`, `preprocess.py`.
- 실험: `ai/scripts/run_cv15_campaign.py`, `run_cv15_final.py`. 학습 의존성은 `ai[experiments]`의 scikit-learn1.7.2이며 노트북 runtime에는 필요하지 않다.
- 원시 특징·예측·각 요청 latency·profile·동결 protocol·export 대조는 `{experiment_label}`에 있고 Git 제외다. 최종 요약과 seed42 profile은 `ai/config/`에 보존한다.
- 원본 약30fps NPZ와9개 checkpoint·기존 summary의 hash를 검증해 보존했다. 과거 문서·개발 검사는 로컬 `cv_ai_ignore/`에 있으며 Git 추적에서 제외했다.
- 같은 출력 경로를 덮어쓰지 않는다. 반복 실험은 새 native 결과를 만든 뒤 `run_cv15_final.py --source-openpose15 /새/native --output /새/final`로 분리한다.
- 모델별 데모 소스는 로컬 `cv_ai_ignore/sms-demo/`로 이동했다. 이 보관 폴더와 원본 가중치는 Git 제외이므로 별도 전달이 필요하다. 현재 서비스 실행은 [연결 안내](contracts/README.md)를 따른다.
'''
    (ROOT/'bench_mark_final.md').write_text(report.rstrip()+'\n')
    handover=f'''# CV 개발 인수인계 — 15fps 최종 통합

갱신: **{completed}**. 기본 모델 **{selected} seed42**. **15fps 관측→보간된30fps 모델 시간축→문장 CTC+confidence/질문 판별** 경로를 사용한다. 선택 근거·성능·한계는 [최종 벤치마크](bench_mark_final.md), 원본 수치는 [evidence](ai/config/cv15-final-evidence.json)를 따른다.

## 완료한 작업

- 기존 OpenPose 정규화 좌표 캐시를 시간 기준15fps로 선택하고 delta를 다시 계산했다. 원천/기존 결과를 덮어쓰지 않았다. 직접15fps와 시간축복원 경로를 세 모델3seed로 비교했다.
- 기존 GPU 학습 가중치는 유지했다. 개발 데이터의 원래 선택은 {benchmark_selected}이었고 Test 평가 후 사용자 요청으로 배포 기본값을 {selected} seed42로 변경했다. [배포 설정](ai/config/cv-deployment.json)과 실험 동결 기록을 구분한다.
- 사용자 확인 정책으로 문장 질문 라벨10,630개를 준비했다. 표시 없음/빈 속성은 비질문, 의문형 tag는 문장 전체 질문이다. [라벨 계약](ai/config/question-label-contract-20261028.json)을 확인한다.
- 질문 모델은 Train14명으로 학습했다. REAL06은 점수 보정, REAL08은 모델/threshold 선택, REAL17/18은 평가다. 선택 질문 모델은 `{q['selected']}`다.
- 모델별 토큰·문장 confidence 보정과 검토 threshold를 추가했다. 토큰 점수는 CTC 발생별이며 blank/반복을 구분한다.
- `glosses`, `predicted_glosses`, `token_confidences`, `confidence`, `is_question`, 질문 점수/상태, 입력 출처/시간 정책을 반환한다. 질문 관측 실패와 gloss 오류를 구분한다.
- MediaPipe 영상/웹캠 입력은15fps·시간 보존·pose visibility·canonical v2 매핑에 맞췄다. 사용자 요청으로 기존 OpenPose 보정기의 confidence를 반환하고 전이/미검증 상태를 함께 표시한다.
- 세 모델 seed42의 실제 TorchScript를 CUDA에서 유효 val1,181/test1,186개와 대조해 gloss 배열 일치를 확인했다. 휴대용 auxiliary JSON은 학습용 라이브러리 없이 계산한다.
- 회귀176개, raw latency39,987건 재계산, 전체15fps 특징과 profile hash, 실제 일반/질문 예제6개 및 MediaPipe MP4 한 개의 처리 경로를 확인했다. [최종 검증](ai/config/cv15-final-verification.json)을 참고한다. 물리 웹캠/GUI와 실제 사용자 노트북은 직접 시험하지 않았다.

## 실행

현재 공유 실행 경로는 CV 내부 서비스다. 설치·backend 연결 계약은 [서비스 안내](contracts/README.md)를 따른다. 모델 가중치는 별도 전달 자산이다.

```bash
python -m pip install -r ai/requirements-cv.txt
python -m cv_pipeline.cv_service --bind 127.0.0.1:50052 --device cpu
```

기존 개발 가상환경에서는 `PYTHONPATH=ai/src:ai .venv/bin/python -m cv_pipeline.cv_service`로 실행할 수 있다. 영상 리플레이는 `ai/scripts/replay_cv_stream.py`, 자동 실행 검사는 `ai/scripts/smoke_cv_service.py`를 사용한다.

로컬 보관 자료가 있는 서버에서만 노트북 전달 패키지를 생성할 수 있다.

```bash
python cv_ai_ignore/sms-demo/prepare_demo.py --output /새/경로/sms-demo
```

생성한 패키지에서는 `python test_tcn.py --sample`, `--sample-question`으로 시험한다. BiLSTM/ST-GCN은 각 실행 파일을 사용한다. 카메라/영상 옵션과 Space 시작·종료는 로컬 `cv_ai_ignore/sms-demo/README.md`를 따른다. 이 데모 소스·검사·계획 문서는 Git 제외이므로 GitHub clone만으로 제공되지 않는다.

## 구현 위치

| 파일 | 역할 |
|---|---|
| `ai/src/cv_pipeline/cv_result.py` |15fps 선택, 모델 시간축 복원, CTC 발생 점수, 얼굴 요약, portable 보정/질문 판별 |
| `ai/src/cv_pipeline/sentence_session.py` | 시작/append/finish, profile/hash 검증, 입력 QA, CV Result 통합 |
| `ai/src/cv_pipeline/extract_mediapipe.py` |15fps 영상 처리, PTS/FPS fallback, canonical v2/visibility |
| `ai/src/cv_pipeline/preprocess.py` | canonical74/465차원 특징, 버전이 지정된 MediaPipe 매핑 |
| `ai/scripts/run_cv15_campaign.py` | native 데이터 준비·분류/보정·평가 단계 |
| `ai/scripts/run_cv15_final.py` | 개발 확장·동결·native/복원 Test·독립 latency·summary |
| `ai/scripts/report_cv15_final.py` | 완료된 evidence로 이 문서와 벤치마크 생성 |
| `cv_ai_ignore/sms-demo/` (로컬/Git 제외) | 모델별 진입점과 휴대용 패키지 생성 |

## 데이터와 자산

입력은 canonical74 xy/mask에서 만든 float32 `[T,465]`다. `common2d74-v1`의 spatial 정의를 유지하고15fps 선택/차분 재계산은 `normalized-spatial-cache-time15-recompute-delta-v1`로 구분한다. 프레임을 그냥 절반만 자르거나 점 순서·차원을 바꾸지 않는다. Prefix time mask와 관절 관측 mask는 별개다.

원본 corpus: `ai/artifacts/sentence-benchmark-v1/data/`.15fps 캐시/라벨/실험 이력은 `cv15-final-v1`, 최종 결과와 native 비교는 `cv15-final-v2`에 있다. 최종 데이터 경로는 원본15fps 캐시를 참조하므로 전달/백업할 때 두 실험의 의존성을 함께 보존한다. 원본 키포인트는 `/home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/`에 보관되어 있다.

가중치: BiLSTM=`sentence-bilstm-gpu-benchmark-v1`, TCN=`sentence-tcn-gpu-benchmark-v1`, ST-GCN42=`sentence-stgcn-gpu-seed42-v1`의 `runs/<model>/seed-42/best.pt`. 최종 profile은 `{experiment_label}/profiles/`와 `ai/config/inference_profiles/`에 있다. 파일과 hash가 맞는 조합만 사용한다.

가중치·NPZ·raw 예측은 Git 제외이며 별도 전달이 필요하다. 노트북 패키지에는3개 가중치·profile·runtime·개발 예제와 hash 목록을 포함한다. 예제 정답은 추론 입력에 전달하지 않는다.

## 후속 개발자가 지켜야 할 범위

- {question_assessment}
- Test 수행자는2명이고 정답 문장 대부분이 Train과 겹친다. 새로운 사람·새 문장 구성·자연스러운 다중 gloss 질문 검증이 필요하다.
- OpenPose confidence의 MediaPipe 환경 정량 검증은 사용자(CV 담당)의 단순 후속 고려사항이다. 현재는 기존 보정기로 confidence를 계산해 반환하며 `transferred_openpose15_unvalidated` 상태를 표시한다. 미검증을 API 연동·응답의 필수 선행조건으로 두지 않는다. 로컬 보관 `cv_ai_ignore/implementation_problem.md`를 참고한다.
- 입력 거부/표정 관측 실패/저신뢰 상태를 정상 빈 문장이나 평서문으로 바꾸지 않는다. CTC emission span은 물리적인 단어 경계가 아니다.
- 문장 종료 후 전체 입력으로 확정한다. 고립 단어1초 윈도우 누적이나 LLM의 누락 gloss 추측을 기본 경로로 넣지 않는다.
- 종료→음성 재생3초는 전체 경로를 아직 측정하지 않았다. 위 모델 latency만으로 서비스 보장을 하지 않는다.
- 데이터/모델/decoder/시간 정책/보정 파일을 바꾸면 새 버전으로 평가한다. Test를 보정·threshold 학습에 사용하지 않는다.

이전 설계/CPU·GPU 보고서/개발 검사·backend·실험 이력은 로컬 `cv_ai_ignore/`로 통합했다. 이 폴더는 Git에서 제외되므로 새 clone에 포함되지 않는다. 현재 runtime에서 사용하지 않는 문서를 root에 새로 복제하지 않는다. Notion의 과거 역할별 귀속은 접근 불가로 확인하지 못했으며 인수인계 내용은 실제 코드·산출물 기준이다.

## CV 내부 API 서비스

JPEG 스트림용 Protobuf/gRPC 서비스는 [연결·실행 안내](contracts/README.md), [검증 기록](ai/config/cv-service-verification.json)을 따른다. 세부 계획은 로컬 `cv_ai_ignore/api_spec_implementation.md`로 이동했다. `stream_extractor.py`, `stream_session.py`, `inference_worker.py`, `result_adapter.py`, `cv_service.py`와 `contracts/proto/cv/v1/cv_service.proto`가 실행 자산이다. TCN seed42를 공유하며 문장별 추적 상태·중복/순서/FLUSH/취소·선택적 prefix preview를 관리한다.

새 촬영 경로는 시각 반올림을 허용하는 `mediapipe-capture15-nearest-grid-v1-restore30` 정책을 사용한다. 기존 benchmark 캐시·가중치·보정 파일과 당시 runtime 스냅샷을 보존했다. 현재 MediaPipe에서도 `glosses`, 기존 보정기로 추정한 `confidence`, 유효한 `is_question`을 반환한다. 미검증 여부만으로 FALLBACK을 강제하지 않으며 QA·빈 gloss·기존 저신뢰 기준은 유지한다. backend 코드·공통 STOMP 봉투·DB ACK·LLM/TTS는 수정하지 않았다. 개인 표정 calibration과 MediaPipe 전용 확률 보정은 별도 구현하지 않았다.

## 이번까지 진행한 작업과 담당

학습·GPU/15fps 비교, TCN 기본값 선택, 문장/토큰 confidence 보정, 질문 분류기 학습·개발/Test 평가, MediaPipe 매핑/전처리와 JPEG 스트리밍 서비스, 순서/중복/취소/종료 관리, Protobuf 계약/실행 예제를 구현했다. 입력·출력·회귀 검증 기록은 위 문서에 보존한다. **MediaPipe confidence 정량 검증은 사용자(CV 담당자)가 필요에 따라 수행할 단순 고려사항이며, 현재 confidence 반환이나 API 연동을 차단하는 요구사항이 아니다.**

정상 최종 응답은 `TRANSFERRED_OPENPOSE15_UNVALIDATED` 상태와 수치 confidence를 함께 반환한다. prefix preview도 추정값을 반환하지만 `PARTIAL_NOT_CALIBRATED`/`is_final=false`로 구분한다. 입력 거절·질문 비활성/관측 불가에서는 필요한 optional 값을 미설정한다. 이 정책 변경은 MediaPipe 검증 완료를 뜻하지 않는다.

## 저장소 정리와 로컬 보관

공유 인수인계 문서명은 `cv_ai.md`다. `ai_cv_ignore/`의 자료는 `cv_ai_ignore/`로 통합했고, 같은 경로에 파일이 있으면 수정 시각이 최신인 내용을 우선 유지하는 원칙을 적용했다. 실제 통합 시 중복 상대 경로는 없었다. `sms-demo/`, `api_spec_implementation.md`, `implementation_problem.md`도 이 보관 폴더로 이동했다.

`cv_ai_ignore/`는 로컬에 보존하되 `.gitignore` 등록과 기존 추적 해제로 GitHub에서 제외했다. 실행 코드·공통 CV proto·배포 설정·평가 evidence·이 문서와 `bench_mark_final.md`는 계속 추적한다. 세부 보관 자료가 없어도 공유 서비스 설치/연결과 현재 한계를 파악할 수 있도록 핵심 내용은 이 문서와 서비스 안내에 유지한다. 가중치·특징·원시 실험 산출물도 별도 전달 대상이다.

'''
    (ROOT/'cv_ai.md').write_text(handover.rstrip()+'\n')
    print('Rendered benchmark and handover from',experiment)


if __name__=='__main__':main()
