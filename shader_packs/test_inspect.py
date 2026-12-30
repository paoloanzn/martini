"""Exercise the CLI against a tiny synthetic capture, without a game install."""
import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest


class Inspection(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.log = self.root / "probe.log"
        self.kernel = self.root / "test.metal"
        self.kernel.write_bytes(b"    return;\r\n")
        self.short = "0123456789abcdef"
        self.entry = dict(shader=self.short * 4, interface="f" * 64, threads=[8, 8, 1])
        manifest = dict(version=1, kernels=[dict(self.entry, source=self.kernel.name)])
        (self.root / "pack.json").write_text(json.dumps(manifest))
        self.header = (
            "shader interface: " + json.dumps(self.entry) + "\n"
            f"shader pack: checking={self.short} body={hashlib.sha256(self.kernel.read_bytes()).hexdigest()}\n"
        )
        self.check = f"shader check: frame=4 shader={self.short} bytes=256 outputs=1 mismatches=0 completed=1 grid=4x2x1\n"

    def inspect(self, *args, status=0):
        script = Path(__file__).with_name("inspect.py")
        result = subprocess.run([sys.executable, str(script), "--pack", str(self.root), *args, str(self.root)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout

    def test_exact_source(self):
        self.log.write_text(self.header + self.check)
        self.assertIn("source=match", self.inspect("--require-verified"))
        self.kernel.write_bytes(b"    return;\n")
        self.assertIn("source=MISMATCH", self.inspect("--require-verified", status=1))

    def test_missing_and_failed_checks(self):
        for line in ("", f"shader check: skipped={self.short} unsupported output\n",
                     self.check.replace("completed=1", "completed=0"), self.check.replace(" completed=1", ""),
                     self.check.replace("bytes=256", "bytes=0"), self.check.replace("mismatches=0", "mismatches=1"),
                     "shader pack: rejected, using translation\n"):
            with self.subTest(line=line):
                self.log.write_text(self.header + line)
                self.inspect("--require-verified", status=1)
        self.log.write_text(self.header + self.check + "shader pack: compile failed=0123456789abcdef\n")
        self.inspect(status=1)

    def test_missing_source_record(self):
        self.log.write_text(self.header)
        (self.root / "stale.log").write_text(self.check)
        self.inspect("--require-verified", status=1)
        self.log.write_text(self.header.splitlines()[1] + "\n" + self.check)
        (self.root / "stale.log").write_text(self.header.splitlines()[0] + "\n")
        self.inspect("--require-verified", status=1)

    def test_export_and_raw_graph(self):
        fields = {"frame": 32, "ts_ns": 10, "command": 1, "pass": 17, "cpu_ns": 143000,
                  "metal_groups_x": 2, "metal_groups_y": 0, "metal_groups_z": 4}
        pipeline = dict(cs=self.short, indirect=1)
        rows = [dict(fields, event="pass"), dict(pipeline, event="pipeline", **{"pass": 17}),
                dict(event="pass", pipeline=pipeline, fields={k: str(v) for k, v in fields.items()}),
                dict(event="pass", pipeline=pipeline, fields=dict(frame=33, ts_ns=12)),
                dict(event="pass", pipeline=dict(cs=self.short, arg0=1, arg1=2, arg2=3), fields=dict(ts_ns=13))]
        self.log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self.inspect()
        self.assertRegex(report, self.short + r"\s+3\s+1\s+1\s+0")
        self.assertIn("1/2 indirect grids confirmed empty", report)
        self.assertIn("0.143 ms total CPU time", report)

    def test_no_double_count(self):
        other = "fedcba9876543210"
        calls = [(1, self.short), (1, self.short), (2, self.short), (2, other)]
        self.log.write_text(self.header + "".join(
            f"compute stage: frame=4 command=5 sample={i} shader={key}\n" for i, key in calls))
        rows = [dict(event="route_start", frame=3)]
        rows += [dict(event="interval", frame=4, command=5, stage="gpu_compute", amount=i,
                      start_ns=100, ts_ns=100 + i * 1000000) for i in (1, 2)]
        (self.root / "probe.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self.inspect("--route")
        self.assertRegex(report, self.short + r"\s+0\s+0\s+0\s+3\s+1\.0000")
        self.assertIn("Mixed-ID GPU intervals held separately: 2.0000 ms/frame", report)
        entry = json.loads(self.inspect("--entry", self.short))
        self.assertEqual(entry, dict(self.entry, source=self.short + ".metal"))


class Reconstruction(unittest.TestCase):
    """Simulate frame rotation and hazards without touching GPU or guest data."""

    def setUp(self):
        module = runpy.run_path(str(Path(__file__).with_name("temporal_reconstruction.py")))
        self.inspect = module["inspect_graph"]
        self.slots = module["SLOTS"]
        self.shaders = list(module["CHAIN"])

    def frame(self, frame, swap=False, reset=False):
        rows = []
        ids = {i: i + 1 for i in self.slots}
        ids[7] = ids[2]
        if swap:
            ids[6], ids[18] = ids[18], ids[6]
            ids[9], ids[16] = ids[16], ids[9]
        if reset:
            ids[6] = ids[1]

        def access(index, slot, resource, write=False, evidence="resolved shader texture", **fields):
            rows.append({"event": "access", "pass": index, "slot": slot, "resource": resource,
                         "writable": int(write), "evidence": evidence, "access": "binding", **fields})

        def node(index, kind="compute", shader=None, reads=(), writes=()):
            rows.append({"event": "pass", "pass": index, "type": kind, "frame": frame,
                         "status": "completed", "command_status": "completed", "queue": 1,
                         "command": frame, "unresolved_images": 8, "compute_walks": 1})
            if shader is not None:
                rows.append({"event": "pipeline", "pass": index,
                             "ps" if kind == "render" else "cs": self.shaders[shader],
                             "indirect": 0, "arg0": 240, "arg1": 135, "arg2": 1, "arg3": 0, "arg4": 0})
            for slot, resource in reads:
                access(index, slot, resource)
            for slot, resource in writes:
                access(index, slot, resource, True)

        node(1, shader=0, reads=[(0, ids[4]), (1, ids[2])], writes=[(2, 51), (3, 51)])
        node(2, shader=1, reads=[(0, ids[2]), (1, ids[4]), (4, 51)], writes=[(6, 52)])
        node(3, shader=2, writes=[(6, ids[4])])
        node(4, "render", shader=3)
        access(4, 0, ids[1], True, "render attachment")
        node(5, "copy")
        rows[-1]["label"] = "buffer copy"
        for resource, mode in [(88, "read"), (93, "write")]:
            access(5, 0, resource, evidence="buffer copy", length=208, offset=0, access=mode)
        node(6, shader=4, reads=[(0, 52), (1, ids[4])], writes=[(5, ids[3]), (6, ids[5])])
        node(7, "barrier")
        node(8, shader=5)
        for i, size in enumerate((16, 16, 288, 208, 480)):
            rows.append(dict(event="resource", id=90 + i, width=size))
            access(8, i, 90 + i, evidence="resolved shader buffer", length=size, offset=0)
        for i, (_, fmt, offset) in self.slots.items():
            w, h = (1920, 1080) if i in (6, 9, 15, 16, 18) else (1280, 720)
            if i != 7 and not (reset and i == 6):
                rows.append(dict(event="resource", id=ids[i], allocation=ids[i], type="texture",
                                 width=w if i else 1, height=h if i else 1))
            access(8, i, ids[i], i >= 15, view_format=fmt, origin_slot=int(i != 7),
                   origin_offset=offset, heap=0, walk=1, stage="compute", atomic=0,
                   mip=0, slice=0, view_levels=1, view_layers=1, samples=1)
        node(9, "barrier")
        node(10, "render", shader=6, reads=[(0, ids[15])])
        return rows

    def result(self, *frames):
        return list(self.inspect(json.dumps(row).encode() for rows in frames for row in rows))

    def test_history(self):
        frames = self.result(self.frame(1), self.frame(2, True), self.frame(3, True),
                             self.frame(5), self.frame(6, reset=True), self.frame(7, True))
        self.assertEqual([f["matched"] for f in frames], [True] * 4 + [False, True])
        self.assertEqual([f["history"] for f in frames], ["reset", "connected"] + ["reset"] * 4)

    def test_fallback(self):
        for event, index, field, value in [("pass", 7, "type", "copy"),
                                           ("pipeline", 8, "indirect", 1),
                                           ("access", 5, "offset", 4),
                                           ("access", 10, "resource", 99),
                                           ("pass", 10, "command", 2)]:
            with self.subTest(field=field):
                rows = self.frame(1)
                row = next(r for r in reversed(rows) if r["event"] == event and r["pass"] == index)
                row[field] = value
                self.assertFalse(self.result(rows)[0]["matched"])

    def test_texture_hazards(self):
        for slot, change, reason in [(15, {"resource": 7}, "output alias"),
                                      (16, {"view_format": 115}, "confidence view"),
                                      (4, {"mip": 1}, "motion view"),
                                      (18, {"slot": 17}, "texture slots")]:
            with self.subTest(slot=slot):
                rows = self.frame(1)
                row = next(r for r in rows if r.get("pass") == 8 and r.get("slot") == slot
                           and "view_format" in r)
                row.update(change)
                self.assertIn(reason, self.result(rows)[0]["reason"])
        rows = self.frame(1)
        rows.append({"event": "access", "pass": 10, "resource": 19, "access": "write"})
        self.assertIn("intervening next_history write", self.result(rows)[0]["reason"])


class Lighting(unittest.TestCase):
    def setUp(self):
        module = runpy.run_path(str(Path(__file__).with_name("temporal_reconstruction.py")))
        self.inspect = module["inspect_graph"]
        self.shaders = module["LIGHTING"]
        self.links = module["LIGHT_VIEWS"]

    def frame(self, frame):
        rows = []
        resources = dict(zip(self.links, range(1, len(self.links) + 1)))
        if frame % 2 == 0:
            for role in ("diffuse", "specular"):
                older = "previous_" + role
                resources[role], resources[older] = resources[older], resources[role]
        for role, rid in resources.items():
            shape = {"sun_atlas": (640, 2560), "radiance": (640, 360)}.get(role, (1280, 720))
            rows.append(dict(event="resource", id=rid, allocation=rid, type="texture",
                             width=shape[0], height=shape[1]))
        for pid, (shader, name) in enumerate(self.shaders.items(), 1):
            pixel = name == "opaque"
            ref = {"pass": pid}
            rows.append(dict(ref, event="pass", frame=frame, type="render" if pixel else "compute",
                             command_status="completed", status="completed"))
            rows.append(dict(ref, event="pipeline", **{"ps" if pixel else "cs": shader}))
            for role, views in self.links.items():
                for owner, slot, root, offset, fmt, write in views:
                    if owner == name:
                        rows.append(dict(ref, event="access", evidence="resolved shader texture",
                                         resource=resources[role], stage="fragment" if pixel else "compute",
                                         slot=slot, origin_slot=root, origin_offset=offset, view_format=fmt,
                                         writable=write, access="binding", mip=0, slice=0))
        return rows

    def result(self, *frames):
        return list(self.inspect((json.dumps(r) for rows in frames for r in rows), lighting=True))

    def test_histories(self):
        rows = self.result(self.frame(1), self.frame(2), self.frame(4))
        self.assertTrue(all(r["matched"] for r in rows))
        self.assertEqual([r["history"] for r in rows], ["reset", "connected", "reset"])
        self.assertEqual(list(rows[0]["visibility_groups"].values()), [None])
        self.assertEqual(rows[1]["scene_size"], (1280, 720))

    def test_stencil_and_filter(self):
        rows = self.frame(1)
        stencil = next(r for r in rows if r.get("origin_offset") == 1856)
        self.assertEqual(stencil["view_format"], 261)
        stencil["view_format"] = 260
        self.assertIn("unexpected depth view", self.result(rows)[0]["reason"])
        rows = self.frame(1)
        scratch = next(r for r in rows if r.get("slot") == 5 and r.get("origin_offset") == 192)
        scratch["resource"] += 1
        self.assertIn("broken previous_specular link", self.result(rows)[0]["reason"])

    def test_allocation_alias(self):
        rows = self.frame(1)
        rows[0]["allocation"] = rows[1]["allocation"]
        self.assertIn("lighting resource alias", self.result(rows)[0]["reason"])

    def test_deferred_native_resolve(self):
        rows = self.frame(1)
        rows.append({"event": "pass", "frame": 1, "pass": 11, "type": "compute",
                     "status": "deferred", "command_status": "completed",
                     "reason": "pipeline unavailable or held"})
        rows.append({"event": "pipeline", "pass": 11, "cs": "df11dcd012cd7382"})
        first, second = self.result(rows, self.frame(2))
        self.assertTrue(first["matched"])
        self.assertEqual(first["incomplete_passes"], [
            {"pass": 11, "shader": "df11dcd012cd7382", "status": "deferred",
             "reason": "pipeline unavailable or held"}])
        self.assertNotIn("incomplete_passes", second)

    def test_history_overwrite(self):
        rows = self.frame(1)
        light = next(r for r in rows if r.get("origin_offset") == 704)
        rows.append({"event": "access", "pass": 10, "resource": light["resource"], "access": "write"})
        result = self.result(rows, self.frame(2))
        self.assertFalse(result[0]["preserved"])
        self.assertEqual(result[1]["history"], "reset")
        rows[-1]["pass"] = 6
        self.assertIn("unexpected diffuse writer", self.result(rows)[0]["reason"])


if __name__ == "__main__":
    unittest.main()
