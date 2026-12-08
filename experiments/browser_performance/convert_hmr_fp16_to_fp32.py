#!/usr/bin/env python3
"""Convert FLOAT16 tensors and Cast nodes in an ONNX graph to FLOAT for WebGPU adapters without shader-f16."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, numpy_helper


def convert_tensor(tensor: TensorProto) -> bool:
    if tensor.data_type != TensorProto.FLOAT16:
        return False
    name = tensor.name
    value = numpy_helper.to_array(tensor).astype("float32")
    replacement = numpy_helper.from_array(value, name=name)
    tensor.CopyFrom(replacement)
    return True


def convert_sparse(sparse) -> bool:
    return convert_tensor(sparse.values)


def convert_graph(graph) -> dict[str, int]:
    counts = {"initializers": 0, "constant_tensors": 0, "value_types": 0, "cast_nodes": 0}
    for tensor in graph.initializer:
        counts["initializers"] += int(convert_tensor(tensor))
    for sparse in graph.sparse_initializer:
        counts["initializers"] += int(convert_sparse(sparse))
    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
            counts["value_types"] += 1
    for node in graph.node:
        if node.op_type == "Cast":
            for attribute in node.attribute:
                if attribute.name == "to" and attribute.i == TensorProto.FLOAT16:
                    attribute.i = TensorProto.FLOAT
                    counts["cast_nodes"] += 1
        for attribute in node.attribute:
            if attribute.HasField("t"):
                counts["constant_tensors"] += int(convert_tensor(attribute.t))
            for tensor in attribute.tensors:
                counts["constant_tensors"] += int(convert_tensor(tensor))
            if attribute.HasField("sparse_tensor"):
                counts["constant_tensors"] += int(convert_sparse(attribute.sparse_tensor))
            if attribute.HasField("g"):
                nested = convert_graph(attribute.g)
                counts = {key: counts[key] + nested[key] for key in counts}
            for nested_graph in attribute.graphs:
                nested = convert_graph(nested_graph)
                counts = {key: counts[key] + nested[key] for key in counts}
    return counts


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.input)
    counts = convert_graph(model.graph)
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model)
    if any(value.type.tensor_type.elem_type == TensorProto.FLOAT16
           for value in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info)
           if value.type.HasField("tensor_type")):
        raise RuntimeError("FLOAT16 values remain after conversion")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, args.output)
    print(json.dumps({
        "input": str(args.input), "input_sha256": sha256(args.input),
        "output": str(args.output), "output_sha256": sha256(args.output),
        "bytes_before": args.input.stat().st_size, "bytes_after": args.output.stat().st_size,
        "converted_counts": counts, "remaining_fp16_initializers": sum(t.data_type == TensorProto.FLOAT16 for t in model.graph.initializer),
    }, indent=2))


if __name__ == "__main__":
    main()
