#!/bin/sh
set -eu

# Package the validated Linux x86-64 SM86 binaries. Usage:
#   package_release.sh <build-dir> <validation-dir> <output-dir>

BUILD=$1
VALIDATION=$2
OUT=$3
NAME=betelgeuse-v0.8.0-linux-x86_64-sm86
STAGE=$OUT/$NAME

if [ ! -x "$BUILD/bin/bel-server" ] || [ ! -x "$BUILD/bin/bel-cli" ]; then
    printf 'missing release binaries in %s/bin\n' "$BUILD" >&2
    exit 2
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/docs" "$STAGE/licenses" "$STAGE/validation"

cp -a "$BUILD"/bin/bel-server "$BUILD"/bin/bel-cli "$BUILD"/bin/bel-inkling2 "$STAGE/bin/" 2>/dev/null || true
cp tools/ux/betelgeuse.py "$STAGE/bin/betelgeuse"
chmod +x "$STAGE/bin/betelgeuse"
for lib in "$BUILD"/bin/lib*.so "$BUILD"/bin/lib*.so.*; do
    [ -e "$lib" ] || continue
    cp -a "$lib" "$STAGE/bin/"
done

cp LICENSE AUTHORS README.md RELEASE_NOTES.md "$STAGE/"
cp scripts/install.sh "$STAGE/install.sh"
cp scripts/install.ps1 "$STAGE/docs/install.ps1"
chmod +x "$STAGE/install.sh"
cp docs/betelgeuse.md docs/install.md docs/build.md docs/OPTIMISATION-MASTER.md docs/research-handover.md "$STAGE/docs/"
mkdir -p "$STAGE/docs/reports"
cp docs/reports/README.md "$STAGE/docs/reports/"
cp LICENSE AUTHORS licenses/LICENSE-jsonhpp "$STAGE/licenses/"
cp tools/inkling2/LICENSE.Strata tools/inkling2/CONTRIBUTING.md "$STAGE/licenses/"
cp tools/inkling2/benchmarks/v0.8.0-release-validation/LICENSE-CUDA-NOTICE.txt "$STAGE/licenses/"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cp "$VALIDATION"/results.json "$SCRIPT_DIR/RESULTS.md" "$STAGE/validation/"

cat > "$STAGE/run" <<'EOF'
#!/bin/sh
set -eu
if [ "$#" -lt 1 ]; then
    printf 'Usage: ./run bel-server|bel-cli|bel-inkling2 [arguments]\n' >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
program=$1
shift
case "$program" in
    */*|.*) printf 'Expected a binary name, not a path\n' >&2; exit 2 ;;
esac
export LD_LIBRARY_PATH="$root/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$root/bin/$program" "$@"
EOF
chmod +x "$STAGE/run"

cat > "$STAGE/README.txt" <<'EOF'
Betelgeuse v0.8.0 - Linux x86-64 / CUDA SM86 release

This is an independent fork, not an upstream llama.cpp release. No model
weights, routing traces, prompts or credentials are bundled. The original
Inkling 2 Mini safetensors checkpoint is required.

The simplest path is the user CLI:

    ./bin/betelgeuse doctor
    ./bin/betelgeuse pull inkling-2-mini
    ./bin/betelgeuse run inkling-2-mini
    ./bin/betelgeuse serve inkling-2-mini

Run engine binaries through the launcher so the bundled libraries are used:

    ./run bel-server --help
    ./run bel-cli --help
    ./run bel-inkling2 --help

Oracle-enabled ordinary decoding can also be started directly:

    hf download Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle \
      best_coda_tap01_i8.bin best_pre_tap6_i8.bin --local-dir ./inkling2-oracle
    INK2_ORACLE=1 \
    INK2_ORACLE_CODA="$PWD/inkling2-oracle/best_coda_tap01_i8.bin" \
    INK2_ORACLE_PRE="$PWD/inkling2-oracle/best_pre_tap6_i8.bin" \
    ./run bel-server -m <checkpoint-dir> -c 16896 -t 5 \
      --host 127.0.0.1 --port 8080 \
      --cache-type-k q8_0 --cache-type-v q4_0 -fa on

See docs/betelgeuse.md for build flags, environment settings and validation,
docs/install.md for installation, and docs/research-handover.md for excluded
experimental work. Fresh release measurements are in validation/RESULTS.md.

Build environment: GCC 16.1.1, glibc 2.43, CUDA 13.3, driver 610.43.02.
The CUDA runtime, driver and liburing are not bundled. Only SM86 is supported.
Other platforms require a source build and independent validation.

Verify integrity with: sha256sum -c SHA256SUMS
EOF

cd "$OUT/$NAME"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
cd "$OUT"
tar -czf "$NAME.tar.gz" "$NAME"
sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256"
printf 'package: %s/%s.tar.gz\n' "$OUT" "$NAME"
