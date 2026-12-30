#!/usr/bin/env python3
"""Audit temporal reconstruction or lighting histories in a raw guest graph.jsonl capture.

Resource IDs are local to a single Frame Graph capture. The graph exposes only
short shader IDs, so a match never substitutes for the runtime digest, Metal
allocation and lifetime checks in metal_graphics/temporal_reconstruction.hpp.
"""
import sys

# Keep inspect.py out of the standard library search path.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

import argparse
from collections import defaultdict
import json
from pathlib import Path

CHAIN = {
    "11bbed94ee7a3243": "reproject",
    "488b12f581b37bfc": "reject",
    "731a39171b568298": "motion_write",
    "456f02b52910aabc": "color_write",
    "e535cfd7baac93b8": "reactive",
    "22f4971293b8fdcc": "resolve",
    "3c0e984537499224": "composite",
}
# Metal texture slot: (role, pixel format, descriptor offset in root table 1).
# The stencil view alone comes from root table 0 and shares the depth allocation.
SLOTS = {
    0: ("exposure", 125, 288),
    1: ("color", 115, 224),
    2: ("depth", 260, 128),
    3: ("reactive", 70, 160),
    4: ("motion", 65, 320),
    5: ("retention", 10, 416),
    6: ("history", 115, 448),
    7: ("stencil", 261, 352),
    8: ("mask", 10, 352),
    9: ("confidence", 10, 96),
    15: ("output", 115, 640),
    16: ("next_confidence", 10, 576),
    18: ("next_history", 115, 544),
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def audit(frame, nodes, resources, accesses, previous):
    """Require graph connectivity, rather than counting occurrences of a shader ID."""
    stages = {}
    for node in nodes.values():
        pipeline = node.get("pipeline", {})
        name = CHAIN.get(pipeline.get("cs") or pipeline.get("ps"))
        if name:
            require(name not in stages, f"ambiguous {name}")
            stages[name] = node
    for name in CHAIN.values():
        require(name in stages, f"missing {name}")
    ordered = [stages[name] for name in CHAIN.values()]
    ids = [node["pass"] for node in ordered]
    require(ids == sorted(ids), "out-of-order passes")
    require(len({(p["queue"], p["command"]) for p in ordered}) == 1, "split command")
    require(all(p.get("status") == p.get("command_status") == "completed" for p in ordered),
            "incomplete command")
    resolve = stages["resolve"]
    pivot = resolve["pass"]
    pipeline = resolve["pipeline"]
    require(not pipeline["indirect"] and [pipeline[f"arg{i}"] for i in range(5)] ==
            [240, 135, 1, 0, 0] and resolve["compute_walks"] == 1, "different dispatch")
    require(resolve["unresolved_images"] == 8, "optional slots changed")
    require(any(n["type"] == "barrier" and stages["reactive"]["pass"] < i < pivot
                for i, n in nodes.items()), "missing reactive barrier")
    require(any(n["type"] == "barrier" and pivot < i < stages["composite"]["pass"]
                for i, n in nodes.items()), "missing output barrier")

    def views(stage, kind="resolved shader texture"):
        rows = [r for r in stages[stage]["bindings"] if r.get("evidence") == kind]
        table = {r["slot"]: r for r in rows}
        require(len(table) == len(rows), f"duplicate {stage} binding")
        return table

    images = views("resolve")
    require(images.keys() == SLOTS.keys(), "unexpected texture slots")
    buffers = views("resolve", "resolved shader buffer")
    require(buffers.keys() == set(range(5)), "unexpected constant buffers")
    for slot, length in enumerate((16, 16, 288, 208, 480)):
        b = buffers[slot]
        require(not b["writable"] and b["length"] == length and
                0 <= b["offset"] <= resources[b["resource"]]["width"] - length,
                f"invalid buffer {slot}")

    # The 208-byte constants containing jitter are copied on the GPU. The
    # destination is stale on the CPU until completion. Identify the exact
    # same-command upload rather than recommending a readback or a wait.
    b3 = buffers[3]
    uploads = [p for p in nodes.values() if stages["color_write"]["pass"] < p["pass"]
               < stages["reactive"]["pass"] and p.get("label") == "buffer copy"]
    require(len(uploads) == 1, "missing or ambiguous constant upload")
    upload = uploads[0]
    require(upload["command"] == resolve["command"] and len(upload["bindings"]) == 2,
            "incomplete constant upload")
    src, dst = sorted(upload["bindings"], key=lambda a: a["access"])
    require(src["access"] == "read" and dst["access"] == "write" and
            src["resource"] != dst["resource"] and src["length"] == dst["length"] == 208 and
            all(dst[key] == b3[key] for key in ("resource", "offset", "length")),
            "unrelated constant upload")

    links = {}
    allocations = set()
    for slot, (role, fmt, offset) in SLOTS.items():
        row = images[slot]
        obj = resources[row["resource"]]
        shape = (1920, 1080) if slot in (6, 9, 15, 16, 18) else (1280, 720)
        if slot == 0:
            shape = (1, 1)
        require((obj["width"], obj["height"]) == shape and obj["type"] == "texture" and
                row["view_format"] == fmt and row["origin_offset"] == offset and
                row["origin_slot"] == (0 if slot == 7 else 1) and not row["heap"] and
                row["stage"] == "compute" and row["walk"] == 1 and not row["atomic"] and
                row["writable"] == int(slot >= 15) and row["mip"] == row["slice"] == 0 and
                row["view_levels"] == row["view_layers"] == row["samples"] == 1,
                f"unexpected {role} view")
        allocation = obj["allocation"]
        require(allocation and (allocation not in allocations if slot != 7 else
                                 row["resource"] == links["depth"]), f"unexpected {role} alias")
        allocations.add(allocation)
        links[role] = row["resource"]

    def edge(stage, slot, resource, write=False):
        row = views(stage)[slot]
        require(row["resource"] == resource and row["writable"] == int(write),
                f"{stage} slot {slot} disconnected")

    edge("reproject", 0, links["motion"])
    edge("reproject", 1, links["depth"])
    splat = views("reproject")[3]["resource"]
    edge("reproject", 2, splat, True)
    edge("reproject", 3, splat, True)
    edge("reject", 4, splat)
    edge("reject", 0, links["depth"])
    edge("reject", 1, links["motion"])
    rejected = views("reject")[6]["resource"]
    edge("reject", 6, rejected, True)
    edge("reactive", 0, rejected)
    # The indirect pass can change motion after reprojection. Reading a texture
    # at reproject time is therefore not equivalent to reading it at resolve.
    edge("motion_write", 6, links["motion"], True)
    edge("reactive", 1, links["motion"])
    edge("reactive", 5, links["reactive"], True)
    edge("reactive", 6, links["retention"], True)
    edge("composite", 0, links["output"])
    for role, writer in (("color", "color_write"), ("motion", "motion_write"),
                         ("reactive", "reactive"), ("retention", "reactive")):
        writes = [p for p, write in accesses[links[role]] if p < pivot and write]
        require(writes and writes[-1] == stages[writer]["pass"], f"unexpected {role} writer")
    after = [item for item in accesses[links["output"]] if item[0] > pivot]
    require(after and after[0] == (stages["composite"]["pass"], False), "unexpected output use")

    for role in ("history", "confidence", "next_history", "next_confidence"):
        require(not any(write and p != pivot for p, write in accesses[links[role]]),
                f"intervening {role} write")

    # A match proves that the observed history allocations rotate. Camera
    # cuts and exposure discontinuities still need live guest constants.
    same = previous and previous["frame"] + 1 == frame
    for old, new in (("next_history", "history"), ("next_confidence", "confidence"),
                     ("history", "next_history"), ("confidence", "next_confidence")):
        same = same and previous["resources"][old] == links[new]
    return {"frame": frame, "matched": True, "history": "connected" if same else "reset",
            "passes": dict(zip(CHAIN.values(), ids)), "resources": links,
            "constant_upload": {"pass": upload["pass"], "source": src["resource"],
                                "offset": src["offset"], "length": src["length"]}}


# Probe histories are resolved before opaque lighting. Screen radiance is
# cached later and can only supply the next frame's ray requests.
LIGHTING = {
    "cb6adcc6da2613ff": "rays",
    "191ecaed66eea3b1": "sun",
    "0b922bb75dab88ed": "alpha",
    "34fb51b8a0312e82": "probes",
    "71883e40620a567a": "statistics",
    "dce085c07b9414b6": "filter",
    "6fad2980c2774c90": "reflections",
    "1cd9bc634417a981": "opaque",
    "b7de1a805fbbac3c": "air",
    "e6d8226a6870f577": "radiance",
}

# (pass, texture slot, root table, byte offset, Metal format, writable).
# Equal names require the same captured resource, including depth/stencil
# views and packed uint writes later read as RGB9E5.
LIGHT_VIEWS = {
    "sun_atlas": [("sun", 19, 0, 864, 250, 0), ("sun", 20, 0, 864, 250, 0)],
    "visibility": [("sun", 26, 0, 2016, 10, 1), ("opaque", 14, 0, 3040, 10, 0)],
    "depth": [("probes", 0, 0, 2752, 260, 0), ("probes", 10, 0, 1856, 261, 0),
              ("opaque", 2, 0, 1728, 261, 0), ("opaque", 15, 0, 3520, 260, 0)],
    "albedo": [("opaque", 6, 0, 2336, 71, 0)],
    "normals": [("opaque", 0, 0, 4672, 70, 0)],
    "previous_diffuse": [("probes", 16, 1, 288, 93, 0)],
    "diffuse": [("probes", 1, 1, 736, 53, 1), ("probes", 3, 1, 704, 53, 1),
                ("opaque", 30, 0, 4032, 93, 0)],
    "previous_specular": [("probes", 22, 1, 160, 93, 0), ("statistics", 11, 1, 256, 93, 0),
                          ("filter", 5, 1, 192, 53, 1), ("filter", 6, 1, 160, 53, 1),
                          ("reflections", 1, 1, 64, 93, 0)],
    "specular": [("probes", 23, 1, 608, 53, 1), ("probes", 24, 1, 800, 53, 1),
                 ("statistics", 13, 1, 576, 53, 1), ("statistics", 14, 1, 512, 53, 1),
                 ("filter", 1, 1, 64, 93, 0),
                 ("reflections", 2, 1, 192, 53, 1), ("reflections", 3, 1, 160, 53, 1),
                 ("opaque", 29, 0, 1824, 93, 0)],
    "alpha": [("alpha", 2, 1, 96, 92, 1)],
    "air": [("air", 5, 1, 128, 92, 1)],
    "radiance": [("rays", 5, 1, 256, 92, 0), ("radiance", 2, 1, 64, 92, 1)],
}


def audit_lighting(frame, nodes, resources, accesses, previous):
    stages = {}
    views = {}
    for node in nodes.values():
        pipeline = node.get("pipeline", {})
        name = LIGHTING.get(pipeline.get("cs") or pipeline.get("ps"))
        if not name:
            continue
        require(name not in stages, f"ambiguous {name}")
        require(node.get("status") == node.get("command_status") == "completed",
                f"incomplete {name}")
        stages[name] = node["pass"]
        stage = "fragment" if name == "opaque" else "compute"
        for row in node["bindings"]:
            if row.get("evidence") != "resolved shader texture" or row.get("stage") != stage:
                continue
            key = name, row["slot"]
            require(key not in views, f"duplicate {name} t{key[1]}")
            views[key] = row
    for name in LIGHTING.values():
        require(name in stages, f"missing {name}")
    ordered = [stages[n] for n in ("rays", "probes", "statistics", "filter", "reflections",
                                    "opaque", "radiance")]
    require(ordered == sorted(ordered) and stages["sun"] < stages["opaque"], "out-of-order lighting")

    links = {}
    for role, expected in LIGHT_VIEWS.items():
        for name, slot, root, offset, fmt, write in expected:
            row = views.get((name, slot))
            require(row and (row["origin_slot"], row["origin_offset"], row["view_format"],
                             row["writable"], row["mip"], row["slice"]) ==
                    (root, offset, fmt, write, 0, 0), f"unexpected {role} view at {name} t{slot}")
            rid = row["resource"]
            require(links.setdefault(role, rid) == rid, f"broken {role} link at {name} t{slot}")
            require(resources[rid]["type"] == "texture", f"missing {role} texture")

    def extent(key):
        tex = resources[links[key]]
        return tex["width"], tex["height"]

    allocations = {resources[rid]["allocation"] for rid in links.values()}
    require(all(allocations) and len(allocations) == len(links), "unexpected lighting resource alias")
    width, height = extent("depth")
    for role in ("visibility", "albedo", "normals", "previous_diffuse", "diffuse",
                 "previous_specular", "specular"):
        require(extent(role) == (width, height), f"different {role} dimensions")
    require(extent("radiance") == ((width + 1) // 2, (height + 1) // 2), "radiance dimensions")
    atlas = extent("sun_atlas")
    require(atlas[1] == atlas[0] * 4, "unexpected shadow cascades")

    def writers(role, before):
        return {p for p, write in accesses[links[role]] if write and p < stages[before]}

    # Several tiled sun variants bind the same UAV. Keep empty and unknown
    # grids separate. A binding alone is not evidence that a tile was shaded.
    sun_dispatches = {}
    for pid in sorted(writers("visibility", "opaque")):
        if pid < stages["sun"]:
            continue
        node = nodes[pid]
        require(node["type"] == "compute" and node.get("status") == "completed",
                f"unexpected visibility writer {pid}")
        grid = [node.get(f"metal_groups_{axis}") for axis in "xyz"]
        sun_dispatches[pid] = None if None in grid else grid[0] * grid[1] * grid[2]
    require(stages["sun"] in sun_dispatches, "missing visibility output")
    for role, producer in (("diffuse", "probes"), ("specular", "reflections")):
        require(max(writers(role, "opaque"), default=None) == stages[producer],
                f"unexpected {role} writer before opaque lighting")
    # The filter reuses the previous specular image as scratch *after*
    # statistics. UpdateHistory reads the filtered result, not raw history.
    require(not writers("previous_diffuse", "probes"), "overwritten diffuse history")
    require(writers("previous_specular", "reflections") == {stages["filter"]},
            "unexpected specular scratch writer")
    require(writers("specular", "filter") == {stages["probes"], stages["statistics"]},
            "unexpected reflection input writer")
    require(not writers("radiance", "rays"), "overwritten radiance history")
    # Match the previous frame only when all three final outputs survived
    # until their next use. A gap or a camera cut may legitimately reset them.
    same = previous and previous["frame"] + 1 == frame and previous["preserved"]
    for role in ("diffuse", "specular", "radiance"):
        key = role if role == "radiance" else "previous_" + role
        same = same and previous["resources"][role] == links[key]
    preserved = all(not any(write and p > stages[producer] for p, write in accesses[links[role]])
                    for role, producer in (("diffuse", "probes"), ("specular", "reflections"),
                                           ("radiance", "radiance")))
    return {"frame": frame, "matched": True, "history": "connected" if same else "reset",
            "passes": stages, "resources": links, "preserved": preserved,
            "scene_size": (width, height), "sun_atlas": atlas, "visibility_groups": sun_dispatches}


def inspect_graph(stream, lighting=False):
    chain, check = (LIGHTING, audit_lighting) if lighting else (CHAIN, audit)
    resources = {}
    nodes = {}
    accesses = defaultdict(list)
    previous = frame = None

    def finish():
        try:
            report = check(frame, nodes, resources, accesses, previous)
        except (ValueError, KeyError) as error:
            report = {"frame": frame, "matched": False, "history": "reset", "reason": str(error)}
        # A completed command can still be missing its dispatches, including
        # the native resolve after a fully connected lighting chain.
        incomplete = []
        for node in nodes.values():
            status = node.get("status")
            if status in ("deferred", "refused", "failed") or node.get("command_status") == "failed":
                incomplete.append({"pass": node["pass"], "shader": node.get("shader"),
                                   "status": "failed" if node.get("command_status") == "failed" else status,
                                   "reason": node.get("reason")})
        if incomplete:
            report["incomplete_passes"] = incomplete
        return report

    for line in stream:
        row = json.loads(line)
        event = row.get("event")
        if event == "resource":
            resources[row["id"]] = row
        elif event == "pass":
            require("pass" in row, "expected raw graph.jsonl, not an exported analysis")
            node = row
            if frame is not None and frame != node["frame"]:
                result = finish()
                yield result
                previous = result if result["matched"] else None
                nodes.clear()
                accesses.clear()
            frame = node["frame"]
            nodes[node["pass"]] = dict(node, bindings=[])
        elif event == "pipeline":
            nodes[row["pass"]]["shader"] = row.get("cs") or row.get("ps") or row.get("vs")
            if row.get("cs") in chain or row.get("ps") in chain:
                nodes[row["pass"]]["pipeline"] = row
        elif event == "access":
            node = nodes[row["pass"]]
            if "pipeline" in node or row.get("evidence") == "buffer copy":
                node["bindings"].append(row)
            if "resource" in row:
                write = bool(row.get("writable")) or row["access"] in ("write", "read_write")
                accesses[row["resource"]].append((row["pass"], write))
    if frame is not None:
        yield finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="Raw guest graph.jsonl capture")
    parser.add_argument("--lighting", action="store_true",
                        help="follow sun visibility, probe, reflection and radiance histories before upscaling")
    args = parser.parse_args()
    try:
        with args.graph.open("rb") as graph:
            for record in inspect_graph(graph, args.lighting):
                print(json.dumps(record))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
