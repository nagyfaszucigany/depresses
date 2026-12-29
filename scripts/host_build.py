#!/usr/bin/env python3

import pathlib
import subprocess
import sys


def split_top(text):
    parts = []
    depth = 0
    current = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def rewrite_launches(source):
    out = []
    index = 0
    while True:
        start = source.find("<<<", index)
        if start < 0:
            out.append(source[index:])
            break
        cursor = start - 1
        while cursor >= 0 and source[cursor] in " \t\n":
            cursor -= 1
        end_name = cursor + 1
        while cursor >= 0 and (source[cursor].isalnum() or source[cursor] == "_"):
            cursor -= 1
        name = source[cursor + 1:end_name]
        out.append(source[index:cursor + 1])
        if not name:
            raise SystemExit("launch without kernel name at offset %d" % start)
        depth = 0
        probe = start + 3
        config_end = -1
        while probe < len(source):
            ch = source[probe]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == ">" and depth == 0 and source[probe:probe + 3] == ">>>":
                config_end = probe
                break
            probe += 1
        if config_end < 0:
            raise SystemExit("unterminated launch config for %s" % name)
        config = source[start + 3:config_end]
        args_start = config_end + 3
        while args_start < len(source) and source[args_start] in " \t\n":
            args_start += 1
        if source[args_start] != "(":
            raise SystemExit("launch of %s has no argument list" % name)
        depth = 0
        args_end = args_start
        while args_end < len(source):
            ch = source[args_end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            args_end += 1
        args = source[args_start + 1:args_end]
        parts = [part.strip() for part in split_top(config)]
        if len(parts) == 2:
            grid, block = parts
            smem = "0"
        elif len(parts) == 3:
            grid, block, smem = parts
        else:
            raise SystemExit("launch of %s has %d config fields" % (name, len(parts)))
        call = "::jaide_launch(%s, %s, (size_t)(%s), %s" % (grid, block, smem, name)
        if args.strip():
            call += ", " + args
        call += ")"
        out.append(call)
        index = args_end + 1
    return "".join(out)


def rewrite_dynamic_shared(source):
    lines = source.splitlines()
    result = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("extern __shared__"):
            prefix = line[:len(line) - len(line.lstrip())]
            body = stripped[len("extern __shared__"):].strip()
            body = body.rstrip(";").strip()
            decl = body.split("[")[0].strip()
            kind, name = decl.rsplit(" ", 1)
            result.append(prefix + "%s *%s = ::hostrt::dynamic_smem();" % (kind, name))
        else:
            result.append(line)
    return "\n".join(result) + "\n"


def rewrite_includes(source):
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped in ("#include <cuda_runtime.h>", "#include <cublas_v2.h>"):
            if '#include "host_cuda.h"' not in lines:
                lines.append('#include "host_cuda.h"')
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def transform(source):
    return rewrite_launches(rewrite_dynamic_shared(rewrite_includes(source)))


def main():
    root = pathlib.Path(sys.argv[1])
    binary = pathlib.Path(sys.argv[2])
    out_dir = binary.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in ("kernels", "engine"):
        source = (root / "src/unified/cuda" / (name + ".cu")).read_text()
        path = out_dir / (name + ".cpp")
        path.write_text(transform(source))
        sources.append(path)
    print("host sources written to %s" % out_dir)
    compiler = sys.argv[3] if len(sys.argv) > 3 else "g++"
    command = [
        compiler,
        "-std=c++17",
        "-O2",
        "-w",
        "-I",
        str(root / "src/unified/cuda"),
        "-I",
        str(root / "src/unified/cuda/host"),
        str(sources[0]),
        str(sources[1]),
        "-o",
        str(binary),
    ]
    completed = subprocess.run(command)
    if completed.returncode != 0:
        raise SystemExit("host build failed")
    print("host binary %s" % binary)


if __name__ == "__main__":
    main()
