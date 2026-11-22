"""Export the dream to ONNX for the play page and check PyTorch/ONNX parity.

  python scripts/export_dream_onnx.py                       # random weights (wiring only)
  python scripts/export_dream_onnx.py --weights weights_60000.pt

Writes denoiser.onnx, scoreboard.onnx and model.json to web/play/model/ (gitignored), then runs the
same inputs and noise through PyTorch and ONNX Runtime and prints the max abs differences.
Needs DIAMOND's blocks: set DIAMOND_SRC to the pinned checkout's src/ (default: third_party/diamond/src).
"""
import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("DIAMOND_SRC", str(ROOT / "third_party" / "diamond" / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="weights_<step>.pt from a dream run (default: random weights)")
    ap.add_argument("--out", default=str(ROOT / "web" / "play" / "model"))
    ap.add_argument("--seed", type=int, default=0, help="seed for random weights")
    a = ap.parse_args()

    from dreamcrafter.export.dream_onnx import export, load_dream, parity, random_dream

    if a.weights:
        den, sb, meta = load_dream(a.weights)
        meta = {"weights": pathlib.Path(a.weights).name, "step": meta["step"]}
    else:
        den, sb = random_dream(a.seed)
        meta = {"weights": f"random (seed {a.seed})", "step": 0}
    export(den, sb, a.out, meta)
    for f in ("denoiser.onnx", "scoreboard.onnx"):
        print(f"{f}: {(pathlib.Path(a.out) / f).stat().st_size / 1e6:.2f} MB")
    r = parity(den, sb, a.out)
    print(f"parity (PyTorch vs ONNX Runtime CPU, 3 input sets):")
    print(f"  denoise() max abs diff        {r['denoise']:.2e}")
    print(f"  3-step frame max abs diff     {r['frame']:.2e}  ({r['frame_levels_off']} of {r['pixels_checked']} values off by one 8-bit level)")
    print(f"  scoreboard: numbers differing {r['sb_state_mismatch']}, reward {r['sb_reward']:.2e}, P(end) {r['sb_end']:.2e}")
    ok = r["denoise"] < 1e-3 and r["sb_state_mismatch"] == 0
    print("OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
