"""Phase 0 — environment card: hardware, software versions, chosen resolutions / batch sizes, and the
GPU-memory budget of every stage (peak VRAM parsed from the stage logs, once those exist).

    nvidia-smi / torch.cuda ──┐
    package versions ─────────┼─► outputs/phase0/env.json
    configs/*.yaml (res, bs) ─┤
    outputs/logs/*.log peaks ─┴─► figures/phase0/phase0_environment_card.png

              24 GiB ┤.................................  ← one RTX 4090
                     │ ███████████ 12.5  ControlNet train (bs 8, 512²)
                     │ █████ 5.9         LoRA train
                     │ ███ 4.0           render (bs 8, 25 steps)
                     │ ███ 3.7           ViT (bs 64, 224²)
                     └──────────────────────────────── GiB

Everything that trains (ControlNet, LoRA, U-Net segmenter, ViT) runs on CUDA; the CPU only does geometry,
mask fitting and figures.

Usage:  python -m src.phase0_env
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "phase0"
OUT = ROOT / "outputs" / "phase0"
LOGS = ROOT / "outputs" / "logs"

PKGS = ["torch", "torchvision", "diffusers", "transformers", "accelerate", "peft", "torch-fidelity",
        "scikit-image", "opencv-python-headless", "numpy", "pandas", "matplotlib"]

# stage → (log file, regex for the peak VRAM line, what is resident)
PEAKS = [
    ("ControlNet train", "phase2_controlnet_train.log", r"peak ([0-9.]+) GiB"),
    ("UNet LoRA train", "phase2_lora_train.log", r"peak ([0-9.]+) GiB"),
    ("U-Net segmenter train", "phase5_segmenter.log", r"peak ([0-9.]+) GiB"),
    ("render (SD1.5 + ControlNet)", "phase4_cn_0_2000_s0.log", r"peak ([0-9.]+) GiB"),
    ("render (+ LoRA)", "phase4_cn_lora_0_2000.log", r"peak ([0-9.]+) GiB"),
    ("ViT train (DINOv2-S/14)", "phase6_e_real.log", r"VRAM ([0-9.]+) GiB"),
]


def versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def hardware() -> dict:
    import torch
    hw = {"cpu_count": os.cpu_count(), "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
          "gpus": []}
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        hw["gpus"].append({"index": i, "name": p.name, "total_GiB": round(p.total_memory / 2**30, 2),
                           "capability": f"{p.major}.{p.minor}"})
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        hw["driver"] = drv[0] if drv else None
    except (OSError, subprocess.SubprocessError):
        hw["driver"] = None
    mem = Path("/proc/meminfo").read_text() if Path("/proc/meminfo").exists() else ""
    m = re.search(r"MemTotal:\s+(\d+) kB", mem)
    hw["ram_GiB"] = round(int(m.group(1)) / 2**20, 1) if m else None
    du = shutil.disk_usage(ROOT)
    hw["disk_free_GiB"], hw["disk_total_GiB"] = round(du.free / 2**30, 1), round(du.total / 2**30, 1)
    return hw


def choices() -> dict:
    """Resolution / batch size / steps per stage, read from the configs (the Phase 0 decisions)."""
    def y(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())
    cn, lo, rd, sg, vt = (y("phase2_controlnet.yaml"), y("phase2_lora.yaml"), y("phase4_render.yaml"),
                          y("phase5_segmenter.yaml"), y("phase6_vit.yaml"))

    def find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        return None
    return {
        "ControlNet train": f"{cn.get('resolution')}², batch {find(cn, 'batch_size')}, {find(cn, 'max_steps')} steps",
        "UNet LoRA train": f"512², batch {find(lo, 'batch_size')}, {find(lo, 'max_steps')} steps",
        "render": f"512², batch {find(rd, 'batch_size')}, {find(rd, 'steps')} UniPC steps, fp16",
        "U-Net segmenter": f"{find(sg, 'crop')}² crops, batch {find(sg, 'batch_size')}, {find(sg, 'epochs')} epochs",
        "ViT": f"224² crops, batch {find(vt, 'batch_size')}, {find(vt, 'steps')} steps",
    }


def peaks() -> list[tuple[str, float | None]]:
    rows = []
    for label, log, rx in PEAKS:
        f = LOGS / log
        vals = [float(v) for v in re.findall(rx, f.read_text(errors="ignore"))] if f.exists() else []
        rows.append((label, max(vals) if vals else None))
    return rows


def figure(env: dict) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.05, 1]})
    a0.axis("off")
    hw, sw, ch = env["hardware"], env["software"], env["choices"]
    lines = ["HARDWARE"]
    for g in hw["gpus"]:
        lines.append(f"  cuda:{g['index']}  {g['name']}  {g['total_GiB']:.1f} GiB  (sm {g['capability']})")
    lines += [f"  driver {hw.get('driver')}  ·  CUDA (torch) {hw['torch_cuda']}",
              f"  {hw['cpu_count']} CPUs  ·  RAM {hw['ram_GiB']} GiB  ·  disk free {hw['disk_free_GiB']} / "
              f"{hw['disk_total_GiB']} GiB", "", "SOFTWARE (conda env cs441final, user site disabled)"]
    keys = list(sw)
    for k in range(0, len(keys), 3):
        lines.append("  " + "   ".join(f"{p} {sw[p]}" for p in keys[k:k + 3]))
    lines += ["", "CHOSEN SETTINGS (configs/*.yaml)"] + [f"  {k}: {v}" for k, v in ch.items()]
    lines += ["", "All training (ControlNet, LoRA, segmenter, ViT) runs on CUDA; seeds fixed (0, 1, 2)."]
    a0.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9.2,
            transform=a0.transAxes)
    a0.set_title("Environment", fontsize=12, loc="left")
    pk = [(l, v) for l, v in env["peak_vram_GiB"]]
    ys = range(len(pk))
    total = min(g["total_GiB"] for g in hw["gpus"]) if hw["gpus"] else 24.0
    a1.barh(list(ys), [v or 0 for _, v in pk], color=["#4C72B0" if v else "#cccccc" for _, v in pk])
    for y_, (l, v) in zip(ys, pk):
        a1.text((v or 0) + 0.3, y_, f"{v:.1f} GiB" if v else "not run yet", va="center", fontsize=9)
    a1.axvline(total, color="crimson", ls="--", lw=1.5)
    a1.text(total - 0.3, len(pk) - 0.5, f"one GPU = {total:.1f} GiB", color="crimson", ha="right", fontsize=9)
    a1.set_yticks(list(ys), [l for l, _ in pk])
    a1.invert_yaxis()
    a1.set_xlim(0, total * 1.08)
    a1.set_xlabel("peak allocated VRAM per process (GiB; torch allocator, from the stage logs)")
    a1.set_title("GPU memory budget per stage (one process)", fontsize=12)
    fig.suptitle("Phase 0 — setup: hardware, software and the per-stage GPU memory budget", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = FIG / "phase0_environment_card.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    env = {"hardware": hardware(), "software": versions(), "choices": choices(), "peak_vram_GiB": peaks()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "env.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env, indent=1))
    print("wrote", figure(env))


if __name__ == "__main__":
    main()
