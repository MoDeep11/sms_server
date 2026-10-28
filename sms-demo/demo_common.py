"""Laptop entry point shared by the three sentence CTC model demos."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {
    "bilstm": "sentence-bilstm-gpu-benchmark-v1",
    "tcn": "sentence-tcn-gpu-benchmark-v1",
    "stgcn": "sentence-stgcn-gpu-seed42-v1",
}


def _runtime() -> Path:
    for source in (HERE / "runtime", HERE.parent / "ai" / "src",
                   HERE.parent / "sms_server" / "ai" / "src"):
        if (source / "cv_pipeline").is_dir():
            sys.path.insert(0, str(source))
            return source
    raise RuntimeError("CV runtime이 없습니다. sms_server/sms-demo/prepare_demo.py로 데모를 준비하세요.")


def _checkpoint(model: str, diagnostic: bool) -> Path:
    packaged = HERE / "models" / model / "best.pt"
    if packaged.is_file():
        return packaged
    for server in (HERE.parent, HERE.parent / "sms_server"):
        root = server / "ai" / "artifacts" / RUNS[model] / "runs"
        formal = root / model / "seed-42" / "best.pt"
        if formal.is_file():
            return formal
        candidate = root / "diagnostic-overfit20-v2" / "best.pt"
        if model == "stgcn" and diagnostic and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{model} 정식 seed-42 모델이 없습니다. --checkpoint로 파일을 지정하세요. "
        + "prepare_demo.py로 최신 모델 파일을 포함한 패키지를 준비하세요."
    )


def _predict_capture(session, *, video: Path | None, camera: int, max_frames: int) -> dict | None:
    import cv2
    import numpy as np
    import mediapipe as mp
    from cv_pipeline.preprocess import assemble_74, MEDIAPIPE_MAPPING_VERSION
    from cv_pipeline.webcam_demo import _landmarks_to_pixels

    session.input_source = "mediapipe"
    if video is not None:
        from cv_pipeline.extract_mediapipe import extract_video_timed
        xy, masks, times = extract_video_timed(video, target_fps=15.)
        session.start(video.stem)
        for coords, mask, timestamp in zip(xy, masks, times):
            session.append_landmarks(coords, mask, float(timestamp))
        return session.finish()
    holistic_api = getattr(getattr(mp, "solutions", None), "holistic", None)
    if holistic_api is None:
        raise RuntimeError("MediaPipe Holistic이 필요합니다. requirements-camera.txt로 설치하세요.")
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"카메라를 열 수 없습니다: {camera}")
    capture.set(cv2.CAP_PROP_FPS, 15)
    active, recorded, started, next_sample = False, 0, 0., 0.
    print("SPACE: 문장 시작/종료 | r: 초기화 | q/ESC: 종료", flush=True)
    try:
        with holistic_api.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                  refine_face_landmarks=True, min_detection_confidence=.5,
                                  min_tracking_confidence=.5) as holistic:
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("카메라 프레임을 읽지 못했습니다.")
                now = time.monotonic()
                if active and now >= next_sample:
                    next_sample = started + (int((now-started)*15)+1)/15
                    height, width = frame.shape[:2]
                    result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    pose_points = getattr(result.pose_landmarks, "landmark", None)
                    xy, mask = assemble_74(
                        _landmarks_to_pixels(result.left_hand_landmarks,width,height),
                        _landmarks_to_pixels(result.right_hand_landmarks,width,height),
                        _landmarks_to_pixels(result.face_landmarks,width,height),
                        _landmarks_to_pixels(result.pose_landmarks,width,height),
                        mapping_version=MEDIAPIPE_MAPPING_VERSION,
                        pose_visibility=np.asarray([p.visibility for p in pose_points]) if pose_points else None)
                    session.append_landmarks(xy,mask,now-started)
                    recorded += 1
                display = cv2.flip(frame,1)
                status = f"RECORDING {recorded} frames - SPACE to finish" if active else "SPACE to start | q to quit"
                cv2.putText(display,status,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,0),2,cv2.LINE_AA)
                cv2.imshow("SMS sentence demo 15fps",display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"),27):
                    session.reset()
                    return None
                if key == ord("r"):
                    session.reset(); active,recorded=False,0
                if key == ord(" "):
                    if active:
                        if not recorded:
                            print("아직 수집된 프레임이 없습니다.",flush=True)
                            continue
                        return session.finish()
                    session.start("webcam-sentence")
                    active,recorded,started=True,0,time.monotonic()
                    next_sample=started
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main(model: str) -> int:
    parser = argparse.ArgumentParser(description=f"SMS {model.upper()} 문장 수어 모델 로컬 테스트")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="카메라 번호. 입력 생략 시 0")
    source.add_argument("--video", type=Path, help="한 문장을 촬영한 동영상")
    source.add_argument("--features", type=Path, help="canonical74/common2d74 문장 NPZ")
    source.add_argument("--sample", action="store_true", help="포함된 validation NPZ로 실행")
    source.add_argument("--sample-question", action="store_true", help="포함된 질문 validation 예제")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--profile", type=Path, help="checkpoint와 일치하는 inference profile")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=1800)
    parser.add_argument("--output", type=Path, help="결과 JSON 저장 경로 (기존 파일 덮어쓰기 금지)")
    parser.add_argument("--list-labels", action="store_true")
    parser.add_argument("--allow-diagnostic", action="store_true", help="정식 학습 전 진단 모델 실행을 명시적으로 허용")
    args = parser.parse_args()
    if args.threads < 1 or args.max_frames < 1:
        parser.error("threads와 max-frames는 양수여야 합니다.")
    try:
        if args.output and args.output.exists():
            raise FileExistsError(f"이미 존재하는 출력: {args.output}")
        _runtime()
        import torch
        from cv_pipeline.sentence_session import SentenceSession
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        checkpoint = args.checkpoint or _checkpoint(model, args.allow_diagnostic)
        profile = args.profile or HERE / "models" / model / "inference-profile.json"
        if not profile.is_file():
            for root in (HERE.parent,HERE.parent / "sms_server"):
                candidate = root / "ai/artifacts/cv15-final-v2/profiles" / f"{model}-seed-42.json"
                if candidate.is_file():
                    profile = candidate
                    break
        if not profile.is_file() and not args.allow_diagnostic:
            raise FileNotFoundError("평가를 완료한 inference profile이 필요합니다. 최신 prepare_demo.py로 패키지를 준비하세요.")
        session = SentenceSession(checkpoint, device=args.device, max_frames=args.max_frames,
                                  profile=profile if profile.is_file() else None)
        if session.checkpoint["model_name"] != model:
            raise ValueError(f"{model} 실행기에 다른 모델의 checkpoint를 지정했습니다.")
        diagnostic = bool(session.checkpoint.get("config", {}).get("diagnostic_samples"))
        if diagnostic and not args.allow_diagnostic:
            raise ValueError("진단 모델입니다. 정식 결과로 사용할 수 없습니다. 시험하려면 --allow-diagnostic을 지정하세요.")
        if args.list_labels:
            print(json.dumps(list(session.id_to_gloss.values()), ensure_ascii=False, indent=2))
            return 0
        started = time.perf_counter()
        if args.features or args.sample or args.sample_question:
            sample_name = "question.npz" if args.sample_question else "sentence.npz"
            result = session.predict_file(args.features or HERE / "samples" / sample_name)
        else:
            result = _predict_capture(session, video=args.video, camera=args.camera or 0,
                                      max_frames=args.max_frames)
        if result is None:
            return 0
        result.update(model=model, checkpoint=str(checkpoint.resolve()),
                      model_status="diagnostic_only" if diagnostic else "trained",
                      device=str(session.device), elapsed_seconds=round(time.perf_counter() - started, 4))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if args.output:
            from cv_pipeline.sentence_runtime import write_json
            write_json(args.output, result)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"실행 실패: {exc}", file=sys.stderr)
        return 1
