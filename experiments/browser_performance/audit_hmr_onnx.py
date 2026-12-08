#!/usr/bin/env python3
"""Static ONNX type/operator audit for the main worktree's HMR models.

Requires the small `onnx` Python package for protobuf parsing; no model conversion occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_model(path: Path, supported_ops: set[str]) -> dict:
    model = onnx.load(path, load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(model)
    values = list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)
    types = {
        value.name: TensorProto.DataType.Name(value.type.tensor_type.elem_type)
        for value in values if value.type.HasField("tensor_type")
    }
    types.update({tensor.name: TensorProto.DataType.Name(tensor.data_type) for tensor in inferred.graph.initializer})
    operators = Counter(node.op_type for node in inferred.graph.node)
    fp16_nodes = []
    for node in inferred.graph.node:
        input_types = sorted({types.get(name, "unknown") for name in node.input if name})
        output_types = sorted({types.get(name, "unknown") for name in node.output})
        if "FLOAT16" in input_types or "FLOAT16" in output_types:
            fp16_nodes.append({
                "name": node.name,
                "op_type": node.op_type,
                "input_types": input_types,
                "output_types": output_types,
            })
    missing = sorted(op for op in operators if op not in supported_ops)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "opsets": [{"domain": item.domain or "ai.onnx", "version": item.version} for item in model.opset_import],
        "node_count": len(model.graph.node),
        "operator_counts": dict(sorted(operators.items())),
        "initializer_dtype_counts": dict(sorted(Counter(TensorProto.DataType.Name(t.data_type) for t in model.graph.initializer).items())),
        "operators_missing_from_webgpu_table": missing,
        "fp16_nodes_by_operator": dict(sorted(Counter(row["op_type"] for row in fp16_nodes).items())),
        "fp16_nodes": fp16_nodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--webgpu-ops", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = args.webgpu_ops.read_text(encoding="utf-8")
    supported = {
        line.split("|")[1].strip() for line in table.splitlines()
        if line.strip().startswith("|") and len(line.split("|")) > 2
        and line.split("|")[1].strip() not in {"OpType", "Operator", ""}
    }
    payload = {
        "onnx_python_version": onnx.__version__,
        "webgpu_operator_table": str(args.webgpu_ops),
        "interpretation": "Static capability candidates only. The local Chromium runtime separately confirmed InstantHMR session creation fails on a FLOAT16 Transpose because its WebGPU adapter lacks shader-f16.",
        "models": [audit_model(args.model_dir / name, supported) for name in ("instanthmr.onnx", "mhr_body.onnx")],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "models": [{
            "file": row["file"],
            "node_count": row["node_count"],
            "operators_missing_from_webgpu_table": row["operators_missing_from_webgpu_table"],
            "fp16_nodes_by_operator": row["fp16_nodes_by_operator"],
            "fp16_transposes": [item["name"] for item in row["fp16_nodes"] if item["op_type"] == "Transpose"],
        } for row in payload["models"]],
    }, indent=2))


if __name__ == "__main__":
    main()
