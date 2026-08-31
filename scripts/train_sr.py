#!/usr/bin/env python
"""Train the SR model zoo sequentially on the local GPU (resumable; safe to re-run).

Queue (each step skipped if its final checkpoint already exists):
  1. srresnet_u_x12_s{0,1,2}  — heteroscedastic MC-dropout CNN, 3 seeds (deep ensemble).
  2. rrdb_x12_pre             — ESRGAN-style generator, L1 pretrain.
  3. rrdb_x12_gan             — adversarial fine-tune from the pretrain (hallucination-prone).
  4. srresnet_u_x4_s0         — ×4 variant for the scale-degradation curve (E1).

Run:  PYTHONPATH=src micromamba run -n hzrdmp python scripts/train_sr.py [--epochs N] [--only NAME]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from lunar_traversability.superres.train import train_rrdb, train_srresnet_u

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data/interim/tiles"
CKPT = ROOT / "checkpoints"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--gan-epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--only", default=None, help="run only the job with this name")
    args = ap.parse_args()

    jobs = []
    for seed in (0, 1, 2):
        jobs.append((f"srresnet_u_x12_s{seed}", lambda s=seed: train_srresnet_u(
            TILES, CKPT / f"srresnet_u_x12_s{s}", scale=12, epochs=args.epochs,
            batch=args.batch, seed=s)))
    jobs.append(("rrdb_x12_pre", lambda: train_rrdb(
        TILES, CKPT / "rrdb_x12_pre", scale=12, epochs=args.epochs // 2 + 10,
        batch=max(4, args.batch // 2), gan_weight=0.0)))
    jobs.append(("rrdb_x12_gan", lambda: train_rrdb(
        TILES, CKPT / "rrdb_x12_gan", scale=12, epochs=args.gan_epochs,
        batch=max(4, args.batch // 2), gan_weight=5e-3,
        init_from=CKPT / "rrdb_x12_pre" / "best.pt")))
    jobs.append(("srresnet_u_x4_s0", lambda: train_srresnet_u(
        TILES, CKPT / "srresnet_u_x4_s0", scale=4, epochs=args.epochs,
        batch=args.batch, seed=0)))

    for name, fn in jobs:
        if args.only and name != args.only:
            continue
        done = (CKPT / name / "done.flag")
        if done.exists():
            print(f"[skip] {name} (done)")
            continue
        t0 = time.time()
        print(f"[start] {name}", flush=True)
        fn()
        done.write_text(f"finished in {time.time() - t0:.0f}s\n")
        print(f"[done] {name} in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
