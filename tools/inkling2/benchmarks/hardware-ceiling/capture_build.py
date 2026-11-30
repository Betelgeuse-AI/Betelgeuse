#!/usr/bin/env python3
"""Build an isolated bel-server with diagnostic-only DSpark route and proposal capture."""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one source anchor: {before!r}")
    return text.replace(before, after, 1)


def main():
    root = Path(__file__).resolve().parents[4]
    build = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ink = root / "tools/inkling2"
    text = (ink / "ink2_engine.cu").read_text()
    text = replace_once(text, '    const char* oracle_dump_dir = std::getenv("INK2_ORACLE_DUMP_DIR");',
                        '    const bool ceiling_trace = std::getenv("INK2_CEILING_TRACE");\n'
                        '    const char* oracle_dump_dir = std::getenv("INK2_ORACLE_DUMP_DIR");')
    anchor = '                bool go = max_new > 0 && !stop.load();'
    text = replace_once(text, anchor, '''
                if (ceiling_trace && E.slot_of && E.cnt) {
                    int slots[NL * NE];
                    float counts[NL * NE];
                    CK(cudaMemcpy(slots, E.slot_of, sizeof(slots), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(counts, E.cnt, sizeof(counts), cudaMemcpyDeviceToHost));
                    std::fprintf(stderr, "CEILING_CACHE %zu %d %d", pr.size(), E.nslot_nv, E.nslot_mx);
                    for (int k = 0; k < NL * NE; ++k) {
                        if (slots[k] >= 0) std::fprintf(stderr, " %d/%d", k, slots[k]);
                    }
                    std::fputc('\\n', stderr);
                    std::fprintf(stderr, "CEILING_FREQUENCY");
                    for (float value : counts) std::fprintf(stderr, " %.8g", value);
                    std::fputc('\\n', stderr);
                }
''' + anchor)
    anchor = '                    g_slide_last_pos = pos - 1;\n                    commit_ms'
    text = replace_once(text, anchor, '''
                    if (ceiling_trace) {
                        int routes[NCALLS * DBLK * TOPK];
                        const int size = NCALLS * T * TOPK;
                        CK(cudaMemcpy(routes, V.ids, size * sizeof(int), cudaMemcpyDeviceToHost));
                        std::fprintf(stderr, "CEILING_ROUND %d %d %d %d", pos - used, T, used, accepted);
                        for (int row = 0; row < T; ++row) std::fprintf(stderr, " %d", proposals[row]);
                        std::fputs(" |", stderr);
                        for (int row = 0; row < T; ++row) std::fprintf(stderr, " %d", best[row]);
                        std::fputs(" |", stderr);
                        for (int i = 0; i < size; ++i) std::fprintf(stderr, " %d", routes[i]);
                        std::fputc('\\n', stderr);
                    }
''' + anchor)
    diagnostic = out / "ink2_engine.cu"
    diagnostic.write_text(text)
    obj = out / "ink2_engine.cu.o"
    subprocess.run([
        os.environ.get("CUDACXX", "/opt/cuda/bin/nvcc"), "-O3", "-DNDEBUG", "-std=c++20",
        "--generate-code=arch=compute_86,code=[compute_86,sm_86]", "-Xcompiler=-fPIC",
        "--default-stream=per-thread", "-I", str(ink), "-c", str(diagnostic), "-o", str(obj),
    ], check=True)
    server_build = build / "tools/server"
    link = shlex.split((server_build / "CMakeFiles/llama-server-impl.dir/link.txt").read_text())
    link = [arg for arg in link if not arg.startswith("-Wl,--dependency-file=")]
    link[link.index("-o") + 1] = str(out / "libllama-server-impl.so")
    link.insert(link.index("../inkling2/libink2-engine.a"), str(obj))
    subprocess.run(link, cwd=server_build, check=True)
    shutil.copy2(build / "bin/bel-server", out / "bel-server")


if __name__ == "__main__":
    main()
