"""Train-data-only TITAN Xp acceptance gate; never initializes a formal run."""
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai/src"))
import torch
from cv_pipeline.sequence import SentenceFeatureDataset, collate_sentences, file_sha256, greedy_ctc_decode
from cv_pipeline.sentence_runtime import capture_rng, restore_rng, load_sentence_checkpoint, write_json
from cv_pipeline.train_sequence import ctc_loss, seed_everything

OUTPUT = ROOT / "ai/artifacts/sentence-stgcn-benchmark-v2"


def checked_step(model, optimizer, batch, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
    loss = ctc_loss(logits, batch, device).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("nonfinite model after optimizer step")
    torch.cuda.synchronize(device)
    return {"loss": float(loss.detach()), "gradient_norm": float(norm)}


def main():
    if torch.__version__ != "2.9.1+cu126" or torch.cuda.device_count() != 2:
        raise RuntimeError("require the pinned CUDA build and both physical GPUs")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source = OUTPUT / "runs/stgcn/seed-42/last.pt"
    snapshot = OUTPUT / "compatibility/source-seed42-epoch22.pt"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        import shutil
        shutil.copy2(source, snapshot)
    snapshot_hash = file_sha256(snapshot)
    cpu, state = load_sentence_checkpoint(snapshot, torch.device("cpu"))
    vocabulary = state["gloss_to_id"]
    id_to_gloss = {v: k for k, v in vocabulary.items()}
    dataset = SentenceFeatureDataset(Path(state["config"]["manifest"]), "train", vocabulary)
    samples = [dataset[i] for i in range(4)]
    batch = collate_sentences(samples)
    audit = json.loads((OUTPUT / "runs/stgcn/seed-42/data-audit.json").read_text())
    lengths = audit["train"]["lengths"]
    longest = dataset[max(range(len(lengths)), key=lengths.__getitem__)]
    stress = collate_sentences([longest] * 16)
    with torch.inference_mode():
        cpu_logits = cpu(batch["features"], batch["frame_mask"])
        cpu_loss = float(ctc_loss(cpu_logits, batch, torch.device("cpu")).mean())
    rows = {}
    for index in range(2):
        device = torch.device(f"cuda:{index}")
        torch.cuda.set_device(device)
        seed_everything(731)
        torch.cuda.reset_peak_memory_stats(device)
        model = copy.deepcopy(cpu).to(device).eval()
        with torch.inference_mode():
            logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
            error = float((cpu_logits - logits.cpu()).abs().max())
            torch.testing.assert_close(logits.cpu(), cpu_logits, atol=1e-3, rtol=1e-3)
            gpu_loss = float(ctc_loss(logits, batch, device).mean())
            if abs(gpu_loss - cpu_loss) > 1e-3:
                raise ValueError("CPU/GPU CTC loss differs beyond tolerance")
            if greedy_ctc_decode(logits, batch["input_lengths"], id_to_gloss) != greedy_ctc_decode(cpu_logits, batch["input_lengths"], id_to_gloss):
                raise ValueError("CPU/GPU greedy glosses differ on validation panel")
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
        before = model.ctc_head.weight.detach().clone()
        started = time.perf_counter()
        step = checked_step(model, optimizer, stress, device)
        elapsed = time.perf_counter() - started
        if torch.equal(before, model.ctc_head.weight):
            raise ValueError("optimizer did not change parameters")
        # Save exactly what a training resume needs; weights, Adam moments, RNG.
        checkpoint = {**state, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng(), "compatibility_only": True,
            "config": {**state["config"], "diagnostic_samples": len(samples), "compatibility_only": True}}
        saved = OUTPUT / f"compatibility/gpu-{index}-roundtrip.pt"
        torch.save(checkpoint, saved)
        continued = checked_step(model, optimizer, batch, device)
        expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        restored, loaded = load_sentence_checkpoint(saved, device)
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=.0003, weight_decay=.0001)
        resumed_optimizer.load_state_dict(loaded["optimizer_state"])
        restore_rng(loaded["rng_state"])
        replayed = checked_step(restored, resumed_optimizer, batch, device)
        for key, value in restored.state_dict().items():
            torch.testing.assert_close(value.cpu(), expected[key], atol=1e-5, rtol=1e-4)
        # A checkpoint produced on the GPU must load in the frozen CPU runtime.
        cpu_restored, _ = load_sentence_checkpoint(saved, torch.device("cpu"))
        with torch.inference_mode():
            cpu_export_logits = cpu_restored(batch["features"], batch["frame_mask"])
        if not torch.isfinite(cpu_export_logits).all():
            raise ValueError("GPU checkpoint could not be used on CPU")
        rows[str(index)] = {"name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)), "passed": True,
            "max_abs_logit_error_vs_cpu": error, "cpu_ctc_loss": cpu_loss, "gpu_ctc_loss": gpu_loss,
            "stress_shape": list(stress["features"].shape), "stress_step": step,
            "stress_step_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "continued_step": continued, "replayed_step": replayed,
            "roundtrip_sha256": file_sha256(saved), "greedy_arrays_equal": True,
            "optimizer_rng_resume_equal_within_tolerance": True, "cpu_checkpoint_load": True}
        cpu_check = subprocess.run([str(ROOT / ".venv/bin/python"), "-c",
            "import json,sys,torch; from pathlib import Path; "
            "from cv_pipeline.sentence_runtime import load_sentence_checkpoint; "
            "m,s=load_sentence_checkpoint(Path(sys.argv[1]),torch.device('cpu')); "
            "assert all(torch.isfinite(p).all() for p in m.parameters()); "
            "print(json.dumps({'torch':torch.__version__,'loaded':True}))", str(saved)],
            env={**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True, text=True, check=True)
        rows[str(index)]["original_cpu_runtime_load"] = json.loads(cpu_check.stdout)
        print(json.dumps({"gpu": index, **rows[str(index)]}), flush=True)
        del model, optimizer, checkpoint, restored, resumed_optimizer, loaded, cpu_restored, expected
        gc.collect()
        torch.cuda.empty_cache()
        # Exercise the exact executable/visibility/wrapper that formal GPU runs use.
        from run_sentence_stgcn_campaign import train_args
        cli_output = OUTPUT / f"compatibility/cli-gpu-{index}"
        cli_args = list(map(str, train_args(cli_output, 731)))
        cli_args[cli_args.index("--device") + 1] = "cuda"
        cli_args[cli_args.index("--epochs") + 1] = "2"
        cli_args += ["--diagnostic-samples", "20"]
        command = [sys.executable, "-u", str(ROOT / "ai/scripts/stgcn_training_runtime.py"), *cli_args]
        cli_env = {**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "CUDA_VISIBLE_DEVICES": str(index)}
        log = OUTPUT / f"compatibility/cli-gpu-{index}.log"
        with log.open("a") as handle:
            if (cli_output / "last.pt").exists():
                command += ["--resume", str(cli_output / "last.pt")]
            subprocess.run(command, env=cli_env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
            replay = command if "--resume" in command else command + ["--resume", str(cli_output / "last.pt")]
            subprocess.run(replay, env=cli_env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
        cli_history = json.loads((cli_output / "history.json").read_text())
        cli_config = json.loads((cli_output / "config.json").read_text())
        if (len(cli_history) != 2 or cli_config["device_resolved"] != "cuda"
                or cli_config["diagnostic_samples"] != 20
                or any(row["invalid_alignments"] or row["nonfinite_batches"] for row in cli_history)):
            raise ValueError("actual GPU training CLI did not pass")
        rows[str(index)]["actual_training_cli"] = {"epochs": 2, "samples": 20,
            "physical_gpu": index, "resume": "already_completed", "log_sha256": file_sha256(log)}
    contract = json.loads((OUTPUT / "protocol/common-contract.json").read_text())
    hashes = {p.name: file_sha256(p) for p in sorted((ROOT / "ai/src/cv_pipeline").glob("*.py"))}
    if hashes != contract["source_code_sha256"] or file_sha256(snapshot) != snapshot_hash:
        raise ValueError("source contract or compatibility snapshot changed")
    from datetime import datetime, timezone
    write_json(OUTPUT / "protocol/gpu-compatibility.json", {"passed": True,
        "created_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "compiled_arches": torch.cuda.get_arch_list(), "devices": rows,
        "source_checkpoint_sha256": snapshot_hash, "source_epoch": state["epoch"],
        "train_ids": [s["sample_id"] for s in samples], "stress_train_id": longest["sample_id"],
        "source_code_sha256": hashes, "runtime_sha256": file_sha256(ROOT / "ai/scripts/stgcn_training_runtime.py"),
        "verifier_sha256": file_sha256(Path(__file__)),
        "training_only": True, "formal_initialization": "scratch; never use compatibility weights",
        "precision": "float32", "autocast": False, "test_data_accessed": False})


if __name__ == "__main__":
    main()
