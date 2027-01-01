#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Re-export the verified AlphaDou bidding checkpoint using its original GPL source.

This is an independent reproduction helper, NOT the original conversion script.
It expects a local checkout of the upstream source and the original checkpoint.
The generated file can differ in serialization from the historical ONNX export.
See MODEL_SOURCES.md and preserve the GPL-3.0 upstream license and attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

SOURCE_BLOB = "e12e39aa7e6beaeebce20d23a4c4e11bdb3e01bb"
WEIGHTS_BLOB = "955beab580925b281149d2a80bb5094feab5dbb9"


def git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path,
                        help="Checkout of RuBP17/AlphaDou at 13e740c08c3b653c2bef6ca345fc8fa6adc7d362")
    parser.add_argument("--output", type=Path, default=Path("bid_sl.reproduced.onnx"))
    args = parser.parse_args()
    source = args.upstream / "baseline" / "SLModel" / "BidModel.py"
    weights = args.upstream / "baseline" / "SLModel" / "bid_weights_new.pkl"
    if git_blob_sha(source) != SOURCE_BLOB or git_blob_sha(weights) != WEIGHTS_BLOB:
        parser.error("Source/weights do not match the audited upstream revision.")
    if args.output.exists() or args.output.suffix.lower() != ".onnx":
        parser.error("Choose a new .onnx output path; refusing to overwrite existing files.")

    import torch
    import onnx
    import numpy as np
    from onnx import numpy_helper

    spec = importlib.util.spec_from_file_location("audited_alphadou_bid_model", source)
    if spec is None or spec.loader is None:
        parser.error("Cannot load verified upstream source.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = module.Net2().cpu()
    model.load_state_dict(state, strict=True)
    model.eval()

    torch.onnx.export(
        model, (torch.zeros(1, 60, dtype=torch.float32),), str(args.output),
        opset_version=18, input_names=["x"], output_names=["values"],
        dynamic_axes={"x": {0: "batch"}, "values": {0: "batch"}},
        dynamo=False,
    )
    graph = onnx.load(str(args.output), load_external_data=False)
    onnx.checker.check_model(graph)
    weights_in_graph = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}
    tensors = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    if len(tensors) != 12:
        raise RuntimeError("Unexpected upstream architecture")
    for name, arr in tensors.items():
        out = weights_in_graph.get(name)
        if out is None or not np.array_equal(arr, out):
            raise RuntimeError(f"Export failed tensor verification: {name}")
    print(f"ONNX validated; 12 source tensors identical: {args.output}")


if __name__ == "__main__":
    main()
