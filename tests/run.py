"""run.py - runs every test of the server and the SDK at the same time and prints what failed. No GPU; under a minute.

usage: python tests/run.py [<folder with the programs>]   (build/main/bin)
"""
import os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build" / "main" / "bin"
EXE = ".exe" if os.name == "nt" else ""
PROGRAMS = """json_tests base_tests text_tests http_tests border_tests table_tests turns_tests watch_tests fake_tests translate_tests
              writer_tests tools_tests stops_tests media_tests gbnf_tests schema_tests call_grammar_tests grammar_cross_tests
              structured_tests"""
TESTS = {name: [BIN / (name + EXE)] for name in PROGRAMS.split()}
TESTS["fetch_tests"] = [BIN / ("fetch_tests" + EXE), sys.executable]
for name in ("serve_tests", "switch_tests", "reply_tests", "access_tests"):
    TESTS[name] = [sys.executable, "-IB", ROOT / "tests" / "server" / (name + ".py"), BIN]
TESTS["install_tests"] = [sys.executable, "-IB", ROOT / "tests" / "installer" / "install_tests.py", BIN]
TESTS["kernel_list_tests"] = [sys.executable, "-IB", ROOT / "tests" / "tools" / "kernel_list_tests.py"]
TESTS["text_rules"] = [sys.executable, "-IB", ROOT / "tests" / "text_rules.py"]

start = time.time()
running = {}
for name, command in TESTS.items():
    log = open(BIN / (name + ".log"), "w+", encoding="utf-8", errors="replace")
    running[name] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log
failed = 0
for name, (process, log) in running.items():
    code = process.wait()
    log.seek(0)
    text = log.read()
    log.close()
    print(f"{name}: {'passed' if code == 0 else f'FAILED (exit code {code})'}")
    if code:
        failed += 1
        lines = [line for line in text.splitlines() if "FAILED" in line or "error" in line.lower()] or text.splitlines()
        print("\n".join("    " + line for line in lines[-20:]))
print(f"{len(TESTS) - failed} of {len(TESTS)} test programs passed in {time.time() - start:.0f} s; "
      f"their output: {BIN / '<name>.log'}")
sys.exit(1 if failed else 0)
