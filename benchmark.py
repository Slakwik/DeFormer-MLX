"""Profile one 4 s window with an installed build and compare raw samples."""
import argparse
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("app", type=Path)
parser.add_argument("wav", type=Path, help="Stereo 44100 Hz WAV")
parser.add_argument("--model", default="s", choices=["s", "m"])
parser.add_argument("--mode", default="balanced", choices=["eco", "balanced", "max"])
parser.add_argument("--runs", default=2, type=int)
target = parser.add_mutually_exclusive_group()
target.add_argument("--save", type=Path, help="Save reference samples (.npy)")
target.add_argument("--compare", type=Path, help="Require exact sample equality")
args = parser.parse_args()
resources = args.app.resolve() / "Contents" / "Resources"
sys.path[:0] = [str(resources / "core"), str(resources / "packages")]
import soundfile as sf
from network import Network, np, mx

samples, rate = sf.read(args.wav, frames=176400, dtype="float32")
if samples.shape != (176400, 2) or rate != 44100 or args.runs < 1:
    parser.error("Use a stereo 44100 Hz WAV of at least four seconds and one or more runs.")
net = Network(args.model, args.mode)
reference = np.load(args.compare, allow_pickle=False) if args.compare else None
for run in range(args.runs):
    marks = [time.perf_counter()]
    def mark(_):
        marks.append(time.perf_counter())
    result = net.predict(samples.T.copy(), list(range(12)), mark)
    end = time.perf_counter()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite samples")
    split = 1 + net.cfg["n_demix_layers"]
    print(f"run={run+1} encode={marks[1]-marks[0]:.3f}s "
          f"demix={marks[split]-marks[1]:.3f}s decode={end-marks[split]:.3f}s "
          f"total={end-marks[0]:.3f}s peak={mx.get_peak_memory()/1e9:.3f}GB", flush=True)
    if reference is None:
        reference = result
        if args.save:
            with args.save.open("xb") as file:
                np.save(file, result, allow_pickle=False)
    else:
        np.testing.assert_array_equal(reference, result)
        print("All 12 stereo stems match the reference.")
