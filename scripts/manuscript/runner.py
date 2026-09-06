import runpy, pathlib
SP = pathlib.Path(__file__).parent
g = {}
for part in ("build_paper.py", "part2.py", "part3.py", "part4.py"):
    code = (SP / part).read_text(encoding="utf-8")
    exec(compile(code, part, "exec"), g)
