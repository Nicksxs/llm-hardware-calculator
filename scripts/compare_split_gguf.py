#!/usr/bin/env python3
"""Verify a real split GGUF against pinned upstream GGUFReader and its original.

Pass all shard paths in order. The native CLI enters through the last shard
and must discover the rest. The independent reader opens each file separately.
Both the original and the supplied shards must use the same stored tensors;
the optional plan check also requires a supported dense model.
"""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
import json

from compare_gguf import REVISION, load_reader, require, sha256, strict_json


def run(binary, command, path, *options):
    result = subprocess.run([str(binary), command, str(path), *options, "--json"],
                            capture_output=True, text=True, check=True, timeout=60)
    require(not result.stderr, "unexpected CLI stderr")
    return strict_json(result.stdout)


def regroup(rows, key):
    bytes_by_key = Counter()
    counts = Counter()
    elements = Counter()
    for row in rows:
        group = key(row)
        bytes_by_key[group] += int(row["byte_size"])
        elements[group] += int(row["element_count"])
        counts[group] += 1
    return {name: (counts[name], elements[name], bytes_by_key[name]) for name in counts}


def amounts(row):
    return row["tensor_count"], int(row["stored_elements"]), int(row["payload_bytes"])


def verify_accounting(doc, paths, rows, header_offsets):
    artifact = doc["artifact"]
    require(artifact["complete"], "inventory unexpectedly incomplete")
    require(artifact["file_count"] == len(paths), "file count mismatch")
    require(artifact["tensor_count"] == len(rows), "tensor count mismatch")
    require(int(artifact["file_size"]) == sum(path.stat().st_size for path in paths), "file size mismatch")
    storage = artifact["storage_accounting"]
    payload = sum(int(row["byte_size"]) for row in rows)
    require(artifact["total_tensor_bytes"] == str(payload), "artifact payload mismatch")
    require(amounts(storage["total"]) == (len(rows), sum(int(r["element_count"]) for r in rows), payload), "total accounting mismatch")
    types = {g["type_id"]: amounts(g["inventory"]) for g in storage["by_storage_type"]}
    require(types == regroup(rows, lambda r: r["type_id"]), "storage type totals mismatch")
    def group(row):
        matched = re.match(r"^(blk\.(?:0|[1-9][0-9]*))\..+", row["name"])
        return matched[1] if matched else "non_block"
    groups = {name: amounts(row) for name, row in storage["by_name_group"].items()}
    require(groups == regroup(rows, group), "name group totals mismatch")
    headers = padding = 0
    for i, (path, offset, part) in enumerate(zip(paths, header_offsets, storage["files"], strict=True), 1):
        part_rows = [row for row in rows if row["file_index"] == i]
        checksum = sum(int(row["byte_size"]) for row in part_rows)
        header = min(offset, path.stat().st_size)
        gap = path.stat().st_size - header - checksum
        require(part["index"] == i and Path(part["path"]).resolve() == path, "file identity mismatch")
        require(part["data_offset"] == str(offset), "file-local data offset mismatch")
        require(part["header_region_bytes"] == str(header), "file header size mismatch")
        require(part["data_region_non_payload_bytes"] == str(gap), "file non-payload bytes mismatch")
        require(amounts(part["inventory"]) == (len(part_rows), sum(int(r["element_count"]) for r in part_rows), checksum), "per-file amounts mismatch")
        require(int(part["io"]["max_read_end"]) <= offset, "CLI read tensor payload")
        headers += header
        padding += gap
    require(storage["header_region_bytes"] == str(headers), "combined header size mismatch")
    require(storage["data_region_non_payload_bytes"] == str(padding), "combined non-payload bytes mismatch")
    return {
        "serialized_bytes": artifact["file_size"], "tensor_count": len(rows),
        "tensor_payload_bytes": str(payload), "stored_elements": storage["total"]["stored_elements"],
        "header_region_bytes": str(headers), "data_region_non_payload_bytes": str(padding),
        "directory_bytes_read": artifact["io"]["bytes_read"], "storage_types": list(storage["by_storage_type"]),
    }


def reference(reader_class, paths):
    rows = []
    offsets = []
    for i, path in enumerate(paths, 1):
        reader = reader_class(path)
        offsets.append(int(reader.data_offset))
        for tensor in reader.tensors:
            rows.append({
                "name": tensor.name, "dimensions": [str(int(d)) for d in tensor.shape],
                "type_id": int(tensor.tensor_type), "type_name": tensor.tensor_type.name,
                "offset": str(int(tensor.field.parts[-1][0])),
                "absolute_offset": str(int(tensor.data_offset)),
                "element_count": str(int(tensor.n_elements)), "byte_size": str(int(tensor.n_bytes)),
                "file_index": i,
            })
    return rows, offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calculator", required=True, type=Path)
    parser.add_argument("--gguf-python", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--shard", required=True, action="append", type=Path)
    parser.add_argument("--verify-plan", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    binary = args.calculator.resolve()
    original = args.original.resolve()
    shards = [path.resolve() for path in args.shard]
    require(len(shards) >= 2, "provide at least two shards")
    reader_class, numpy_version, _ = load_reader(args.gguf_python.resolve())
    docs = []
    summaries = []
    for paths in ([original], shards):
        doc = run(binary, "inspect", paths[-1])
        rows, offsets = reference(reader_class, paths)
        require(doc["tensors"] == rows, "tensor descriptors differ from upstream GGUFReader")
        docs.append(doc)
        summaries.append({
            **verify_accounting(doc, paths, rows, offsets),
            "files": [{"name": p.name, "sha256": sha256(p)} for p in paths],
        })
    def identity(doc):
        return {row["name"]: tuple(row[k] for k in ("dimensions", "type_id", "element_count", "byte_size"))
                for row in doc["tensors"]}
    require(identity(docs[0]) == identity(docs[1]), "split/non-split tensor inventory differs")
    require(docs[0]["artifact"]["architecture"] == docs[1]["artifact"]["architecture"], "split architecture metadata differs")
    plan_checks = []
    if args.verify_plan:
        for slots in (0, 1, None):
            flags = ["--vram", "16GiB", "--ram", "64GiB", "--context", "8192"]
            if slots is not None:
                flags += ["--n-gpu-layers", str(slots)]
            whole = run(binary, "plan", original, *flags)
            split = run(binary, "plan", shards[-1], *flags)
            require(whole["profile"] == split["profile"] and whole["fit"] == split["fit"], "split changed profile or placement")
            p = whole["fit"]["plan"]
            require(p is not None, "example budgets should fit these models")
            plan_checks.append({key: p[key] for key in (
                "n_gpu_layers", "cpu_weight_bytes", "gpu_weight_bytes", "duplicated_bytes", "allocated_kv_bytes"
            )})
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "gguf_reader_revision": REVISION,
        "numpy_version": numpy_version, "calculator_sha256": sha256(binary),
        "architecture": docs[0]["artifact"]["architecture"], "all_tensor_descriptors_match": True,
        "original": summaries[0], "split": summaries[1], "equal_dense_placement_cases": plan_checks,
        "scope": "GGUF structure and storage accounting, plus optional equality of planner output; not tensor-content equivalence, inference or device measurements",
    }
    # Exclusive creation prevents overwriting any supplied input or existing evidence.
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(report, indent=2, allow_nan=False), file=out)
    print(f"{summaries[1]['tensor_count']} tensors across {len(shards)} shards match upstream; {len(plan_checks)} equal plan cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
