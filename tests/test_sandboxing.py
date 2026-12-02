"""
test_sandboxing.py

The test files must never touch the data they are run next to. Inside the
processor container BASE_DIR is /data - the live database, media and models -
so a test that keeps an inherited BASE_DIR and then cleans up after itself
deletes all of it. That happened on 2026-11-27 (FLEET-709).

Two checks:
  - no test file inherits BASE_DIR or DB_PATH with setdefault, or deletes
    whatever os.environ points at
  - the files that clean up a sandbox, run with BASE_DIR and DB_PATH aimed
    at a directory holding a marker file, leave that marker where it was

Run:  python3 tests/test_sandboxing.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent

# The files whose main() removes a sandbox directory when it finishes.
CLEANS_UP = ["test_clipqueue.py", "test_ingest.py"]

UNSAFE = [
    (re.compile(r'os\.environ\.setdefault\(\s*["\'](BASE_DIR|DB_PATH)["\']'),
     "inherits {0} with setdefault - inside the container that is the live data"),
    (re.compile(r'rmtree\(\s*os\.environ'),
     "deletes whatever os.environ points at"),
]


def test_no_test_file_inherits_or_deletes_the_data_dir():
    problems = []
    for path in sorted(TESTS.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for pattern, message in UNSAFE:
                match = pattern.search(line)
                if match:
                    problems.append(f"{path.name}:{number} " + message.format(*match.groups()))
    assert not problems, "\n  " + "\n  ".join(problems)


def test_cleanup_leaves_an_inherited_data_dir_alone():
    for name in CLEANS_UP:
        live = Path(tempfile.mkdtemp(prefix="pretend-live-data-"))
        try:
            (live / "marker.txt").write_text("keep")
            (live / "scout.db").write_text("keep")
            env = dict(os.environ, BASE_DIR=str(live), DB_PATH=str(live / "scout.db"))
            result = subprocess.run([sys.executable, str(TESTS / name)], cwd=REPO, env=env,
                                    capture_output=True, text=True, timeout=300)
            assert "passed" in result.stdout, f"{name} did not run: {result.stderr[-400:]}"
            assert (live / "marker.txt").exists(), f"{name} deleted the BASE_DIR it inherited"
            assert (live / "scout.db").read_text() == "keep", f"{name} touched the DB_PATH it inherited"
        finally:
            shutil.rmtree(live, ignore_errors=True)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for test in tests:
        try:
            test(); print(f"  PASS  {test.__name__}")
        except AssertionError as error:
            failures += 1; print(f"  FAIL  {test.__name__}: {error}")
        except Exception as error:                        # noqa: BLE001
            failures += 1; print(f"  ERROR {test.__name__}: {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
