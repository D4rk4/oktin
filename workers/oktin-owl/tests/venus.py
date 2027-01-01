"""Evaluate the three UI-Venus grounding examples against the local point worker."""

import argparse
import base64
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def evaluate(root, port):
    cases = json.loads((root / "annotations/test_samples.json").read_text())
    if not cases:
        raise ValueError("empty test set")
    hits = 0
    images = (root / "images").resolve()
    for case in cases:
        path = (images / case["img_filename"]).resolve()
        if not path.is_relative_to(images):
            raise ValueError("invalid test image path")
        body = {"target": case["instruction"], "png": base64.b64encode(path.read_bytes()).decode()}
        request = Request(
            f"http://127.0.0.1:{port}/v1/point",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        elapsed = (time.monotonic() - start) * 1000
        if [result["width"], result["height"]] != case["img_size"]:
            raise ValueError("image and annotation dimensions differ")
        if result["requires_review"] is not True:
            raise ValueError("expected a proposal requiring review")
        x0, y0, x1, y1 = case["bbox"]
        xy = result["xy"]
        hit = xy is not None and x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1
        hits += hit
        print(f"{case['id']}  {xy}  {elapsed:.0f} ms  {'hit' if hit else 'miss'}")
    print(f"{hits}/{len(cases)} hits")
    return hits == len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_cases", type=Path)
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    raise SystemExit(0 if evaluate(args.test_cases, args.port) else 1)
