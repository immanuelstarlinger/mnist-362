"""Verify one included program locally with pinned benchmark and interpreter files."""

import json
import argparse, hashlib, os, subprocess, sys, tempfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from reproduction.data import mnist

ROOT = Path(__file__).resolve().parent
RUNNER = "https://raw.githubusercontent.com/paperpaper886/mnist-byte-golf-bench/c3ba9f390b811a86a77c479929c320d5ca96d34e/auto/answers.py"
JELLY = "https://raw.githubusercontent.com/DennisMitchell/jellylanguage/70c9fd93ab009c05dc396f8cc091f72b212fb188/jelly/"
HASHES = {
    "answers.py": "2f56becbb86acfa3ae437d5a5c030c35f50bb4c685eaa9e7938f1c79351ba322",
    "jelly/__init__.py": "176166bf18a23e2d279828e5af4e320917a011e19c36b83140df8df9ba2e29cc",
    "jelly/interpreter.py": "b6ff8d28c77ea153876594acf2ce0c35d2a5177136816ea56f01ee3b330a9af5",
    "jelly/utils.py": "1489ed4a63c55a1b445406bbd49f7f17f108c9b70984ad4dc2eeb858574439af",
}


def checked(name, data):
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise SystemExit("Unexpected SHA-256 for " + name)
    return data


def fetch(folder, name):
    f = folder / name
    if f.exists():
        return checked(name, f.read_bytes())
    url = RUNNER if name == "answers.py" else JELLY + f.name
    with urlopen(url, timeout=60) as response:
        data = checked(name, response.read())
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / ".cache",
        help="Location of the original Keras mnist.npz archive",
    )
    parser.add_argument(
        "--tools",
        type=Path,
        default=ROOT / ".cache",
        help="Directory with answers.py and jelly/ or destination for missing files",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--quick", type=int, metavar="N", help="Only run the first N test images"
    )
    parser.add_argument(
        "--size", type=int, choices=[362], default=362
    )
    args = parser.parse_args()
    if args.workers < 1 or args.quick is not None and not 1 <= args.quick <= 10000:
        parser.error("Invalid number of workers or images")
    record = json.loads((ROOT / "results.json").read_text())[str(args.size)]
    file = ROOT / record["file"]
    pred = file.with_suffix(".pred")
    HASHES[file.name] = record["sha256"]
    HASHES[pred.name] = record["predictions_sha256"]
    raw = checked(file.name, file.read_bytes())
    truth = checked(pred.name, pred.read_bytes())
    if len(raw) != args.size:
        raise SystemExit("Size mismatch")
    print("Entry", len(raw), "bytes", HASHES[file.name], flush=True)
    x, y = mnist(args.data / "mnist.npz")
    size = args.quick or len(y)
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        for sub in ["jelly", "input", "output"]:
            (d / sub).mkdir()
        for name in HASHES:
            if name.endswith(".py"):
                (d / name).write_bytes(fetch(args.tools, name))
        (d / file.name).write_bytes(raw)
        x[:size].tofile(d / "input" / "test")
        subprocess.run(
            [
                sys.executable,
                "answers.py",
                file.name,
                "jelly",
                "input",
                "output",
                "test",
            ],
            cwd=d,
            env={**os.environ, "JELLY": str(d), "WORKERS": str(args.workers)},
            check=True,
        )
        predictions = (d / "output" / "test").read_bytes()
    if predictions != truth[:size]:
        raise SystemExit("The recorded predictions differ from this run.")
    p = np.frombuffer(predictions, dtype=np.uint8)
    correct = int((p == y[:size]).sum())
    print(f"MNIST {correct}/{size} = {correct/size:.2%}, invalid {(p>9).sum()}")
    if size == 10000 and correct != record["correct"]:
        raise SystemExit("Score mismatch")


if __name__ == "__main__":
    main()
