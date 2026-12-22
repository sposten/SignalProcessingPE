"""Run every Python block in the guide and compare it with the output printed below it.

    python run_guide.py            # check: any difference is an error
    python run_guide.py --fill     # maintainer: fill in output blocks that contain only @@

Each block runs on its own, from this folder, the way a reader would run it.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
GUIDE = HERE.parent / "pro-enough-signal-processing-guide.md"
BLOCK = re.compile(r"^(?P<q>(?:> )?)```python\n(?P<code>.*?)^(?:> )?```\n"
                   r"(?P<gap>\s*)(?:^(?:> )?```text\n(?P<out>.*?)^(?:> )?```\n)?", re.S | re.M)


def main():
    fill = "--fill" in sys.argv
    sys.path.insert(0, str(HERE))
    text, pieces, at, bad, count = GUIDE.read_text(), [], 0, 0, 0
    for m in BLOCK.finditer(text):
        code = m["code"].replace("\n> ", "\n").removeprefix("> ") if m["q"] else m["code"]
        line = text[:m.start()].count("\n") + 1
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, f"guide line {line}", "exec"), {"__name__": "guide"})
        except Exception as e:
            print(f"line {line}: {type(e).__name__}: {e}")
            bad += 1
        count += 1
        got = "\n".join(s.rstrip() for s in buf.getvalue().splitlines()) + "\n"
        if m["out"] is None:
            if buf.getvalue():
                print(f"line {line}: prints something but shows no output:\n{got}")
                bad += 1
            continue
        if fill and m["out"].strip() == "@@":
            pieces += [text[at:m.start("out")], got]
            at = m.end("out")
            print(f"--- line {line}\n{got}", end="")
        elif m["out"] != got:
            print(f"line {line}: MISMATCH\n--- guide\n{m['out']}--- actual\n{got}")
            bad += 1
    if fill:
        GUIDE.write_text("".join(pieces) + text[at:])
    print(f"{count} blocks run, {bad} problems")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
