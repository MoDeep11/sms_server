"""Laptop entry point shared by the three sentence CTC model demos."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {
    "bilstm": "sentence-benchmark-v1",
    "tcn": "sentence-tcn-benchmark-v1",
    "stgcn": "sentence-stgcn-benchmark-v1",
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
        + ("ST-GCN은 정식 학습 미완료입니다. 진단 모델만 시험하려면 --allow-diagnostic을 사용하세요."
           if model == "stgcn" else "prepare_demo.py로 모델 파일을 복사하세요.")
    )


def _predict_capture(session, *, video: Path | None, camera: int, max_frames: int) -> dict | None:
    import cv2
    import mediapipe as mp
    from cv_pipeline.preprocess import assemble_74
    from cv_pipeline.webcam_demo import _landmarks_to_pixels

    holistic_api = getattr(getattr(mp, "solutions", None), "holistic", None)
    if holistic_api is None:
        raise RuntimeError("MediaPipe Holistic이 필요합니다. requirements-camera.txt로 설치하세요.")
    capture = cv2.VideoCapture(str(video) if video else camera)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"입력을 열 수 없습니다: {video if video else camera}")
    try:
        capture.set(cv2.CAP_PROP_FPS, 30)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not 0 < fps < 1000:
            fps = 30.0
        frame_index, recorded, last_sample = 0, 0, -float("inf")
        last_video_ms = -float("inf")
        observed, missing_run = 0, 0
        active = video is not None
        if active:
            session.start(video.stem)
        print("SPACE: 문장 시작/종료 | r: 초기화 | q/ESC: 종료", flush=True)
        with holistic_api.Holistic(
            static_image_mode=False, model_complexity=1, smooth_landmarks=True,
            refine_face_landmarks=True, min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if video and recorded:
                        if observed / recorded < 0.8:
                            raise ValueError("검출된 프레임 비율이 80% 미만입니다. 손과 상체를 보이게 촬영하세요.")
                        return session.finish()
                    if video:
                        raise ValueError("동영상에서 프레임을 읽지 못했습니다.")
                    raise RuntimeError("카메라 프레임을 읽지 못했습니다.")
                now = time.monotonic()
                video_ms = frame_index * 1000.0 / fps
                frame_index += 1
                due = video_ms - last_video_ms >= 1000 / 30 - 1e-6 if video else now - last_sample >= 1 / 30
                if active and due:
                    last_sample, last_video_ms = now, video_ms
                    height, width = frame.shape[:2]
                    result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    xy, mask = assemble_74(
                        _landmarks_to_pixels(result.left_hand_landmarks, width, height),
                        _landmarks_to_pixels(result.right_hand_landmarks, width, height),
                        _landmarks_to_pixels(result.face_landmarks, width, height),
                        _landmarks_to_pixels(result.pose_landmarks, width, height),
                    )
                    session.append_landmarks(xy, mask)
                    recorded += 1
                    observed += int(mask.any())
                    missing_run = 0 if mask.any() else missing_run + 1
                    if missing_run > 30:
                        raise ValueError("30프레임 넘게 landmark가 없습니다. 촬영 범위를 확인하세요.")
                    if recorded >= max_frames:
                        raise ValueError("문장이 최대 프레임 수에 도달했습니다. 더 짧게 촬영하세요.")
                if video:
                    continue
                # Flip the preview only; anatomical left/right stays unchanged for inference.
                display = cv2.flip(frame, 1)
                status = f"RECORDING {recorded} frames - SPACE to finish" if active else "SPACE to start | q to quit"
                cv2.putText(display, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 220, 0), 2, cv2.LINE_AA)
                cv2.imshow("SMS sentence demo", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    session.reset()
                    return None
                if key == ord("r"):
                    session.reset()
                    active, recorded, observed, missing_run = False, 0, 0, 0
                if key == ord(" "):
                    if active:
                        if not recorded:
                            print("아직 수집된 프레임이 없습니다.", flush=True)
                            continue
                        if observed / recorded < 0.8:
                            raise ValueError("검출된 프레임 비율이 80% 미만입니다.")
                        return session.finish()
                    session.start("webcam-sentence")
                    active, recorded, observed, missing_run = True, 0, 0, 0
                    last_sample = -float("inf")
    finally:
        capture.release()
        if video is None:
            cv2.destroyAllWindows()


def main(model: str) -> int:
    parser = argparse.ArgumentParser(description=f"SMS {model.upper()} 문장 수어 모델 로컬 테스트")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="카메라 번호. 입력 생략 시 0")
    source.add_argument("--video", type=Path, help="한 문장을 촬영한 동영상")
    source.add_argument("--features", type=Path, help="canonical74/common2d74 문장 NPZ")
    source.add_argument("--sample", action="store_true", help="포함된 validation NPZ로 실행")
    parser.add_argument("--checkpoint", type=Path)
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
        session = SentenceSession(checkpoint, device=args.device, max_frames=args.max_frames)
        if session.checkpoint["model_name"] != model:
            raise ValueError(f"{model} 실행기에 다른 모델의 checkpoint를 지정했습니다.")
        diagnostic = bool(session.checkpoint.get("config", {}).get("diagnostic_samples"))
        if diagnostic and not args.allow_diagnostic:
            raise ValueError("진단 모델입니다. 정식 결과로 사용할 수 없습니다. 시험하려면 --allow-diagnostic을 지정하세요.")
        if args.list_labels:
            print(json.dumps(list(session.id_to_gloss.values()), ensure_ascii=False, indent=2))
            return 0
        started = time.perf_counter()
        if args.features or args.sample:
            result = session.predict_file(args.features or HERE / "samples" / "sentence.npz")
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
