#!/usr/bin/env python3
"""The runner without the title: supervision over a fake process, and reports on made-up frames."""
import contextlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenario"))
sys.dont_write_bytecode = True
import run  # noqa: E402


def control(folder, sequence, stage, run_index=0, arm=1):
    check = 14695981039346656037
    for word in (run.MAGIC, sequence, run_index, arm << 32 | stage, 0):
        check = (check ^ word) * 1099511628211 % 2**64
    (folder / "control").write_bytes(run.CONTROL.pack(run.MAGIC, sequence, 0, run_index, arm, stage, 0, 0, check))


def session(folder, milliseconds, failed=()):
    """Four ABBA pairs of 100 frames; milliseconds[arm] is each side's frame and GPU time."""
    folder.mkdir()
    (folder / "session.txt").write_text("runs 4\ncompare 1\nstreams 0\nscene demo\n")
    rows = ["scene,run,arm,stage,failed,sequence,frame,ns,gpu_ns,draws,dispatches,passes"]
    now = 0
    for index in range(8):
        arm = 1 if index % 4 in (1, 2) else 0
        for frame in range(100):
            step = int((milliseconds[arm] + index * 0.05 + frame % 3 * 0.1) * 1e6)
            now += step
            stage = run.MEASURE if frame > 3 else run.SETTLE
            rows.append(f"0,{index},{arm},{stage},{int(index in failed)},{index},{frame},{now},{step},900,50,30")
    rows.append("0,7,0,3,0,7")  # The title may die in the middle of a line.
    (folder / "frames.csv").write_text("\n".join(rows))
    return folder


def text(*arguments):
    with contextlib.redirect_stdout(io.StringIO()):
        run.report(*arguments)
    return (arguments[0] / "report.md").read_text()


def main():
    with tempfile.TemporaryDirectory() as name:
        root = Path(name).resolve()
        faster = session(root / "faster", (30, 27))
        same = session(root / "same", (30, 30), failed=(0,))

        report = text(faster, None)
        assert "GPU time -9" in report or "GPU time -10" in report, report
        assert "faster" in report and "| 7 | off |" in report, report
        report = text(same, faster)
        assert "no clear difference" in report and "0 FAILED" in report, report
        assert "Against the baseline" in report and "slower" in report, report

        pixels = bytes([0, 128, 255, 255] * 6)  # Orange as BGRA.
        (faster / "picture-0-1.bgra").write_bytes(b"\x03\0\0\0\x02\0\0\0" + pixels)
        assert "picture-0-1.png" in text(faster, None)
        assert (faster / "picture-0-1.png").read_bytes().startswith(b"\x89PNG")

        quiet = contextlib.redirect_stdout(io.StringIO())
        with quiet:
            control(root, 9, run.DONE)
            process = subprocess.Popen(["true"])
            process.wait()
            assert run.supervise(process, root, ["demo"], 5) == ""
            control(root, 3, run.MEASURE)
            assert "ended by itself" in run.supervise(process, root, ["demo"], 5)
            waiting = subprocess.Popen(["sleep", "30"])
            assert "too long" in run.supervise(waiting, root, ["demo"], 1)
            waiting.kill()
            waiting.wait()
        (root / "control").write_bytes(b"\0" * run.CONTROL.size)
        assert run.read_control(root) is None

        repository = root / "repository"
        (repository / ".git").mkdir(parents=True)
        try:
            run.new_folder(repository / "out")
        except SystemExit as refused:
            assert "repository" in str(refused)
        else:
            raise AssertionError("a session inside a repository must be refused")
    print("PASS: runner")


if __name__ == "__main__":
    main()
