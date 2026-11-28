#!/bin/sh
# Betelgeuse installer. Installs to the user's data directory; no root needed.

set -eu

VERSION=v0.8.0
REPO=Betelgeuse-AI/Betelgeuse
ARCHIVE=betelgeuse-v0.8.0-linux-x86_64-sm86.tar.gz
BASE=https://github.com/$REPO/releases

MODE=prebuilt
LATEST=0
CHECK=0
WITH_MODEL=0
DEST=""

die() { printf 'betelgeuse installer: %s\n' "$1" >&2; exit 1; }

while [ "$#" -gt 0 ]; do
    case "$1" in
        --source) MODE=source ;;
        --prebuilt) MODE=prebuilt ;;
        --latest) LATEST=1 ;;
        --check) CHECK=1 ;;
        --with-model) WITH_MODEL=1 ;;
        --dir) shift; DEST=${1:-} ;;
        -h|--help)
            printf 'Usage: sh install.sh [--prebuilt|--source] [--latest] [--check] [--with-model] [--dir PATH]\n'
            exit 0 ;;
        *) die "unknown option $1" ;;
    esac
    shift
done

uname_s=$(uname -s)
uname_m=$(uname -m)
data_root=${XDG_DATA_HOME:-$HOME/.local/share}
install_dir=${DEST:-$data_root/betelgeuse/$VERSION}
bin_dir=${XDG_BIN_HOME:-$HOME/.local/bin}

printf 'Betelgeuse %s installer\n' "$VERSION"
printf '  This computer: %s %s\n' "$uname_s" "$uname_m"

gpu_name=""
compute_cap=""
driver=""
vram_mib=""
if command -v nvidia-smi >/dev/null 2>&1; then
    line=$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
    if [ -n "$line" ]; then
        gpu_name=$(printf '%s\n' "$line" | cut -d, -f1 | sed 's/^[ \t]*//;s/[ \t]*$//')
        compute_cap=$(printf '%s\n' "$line" | cut -d, -f2 | tr -d ' ')
        vram_mib=$(printf '%s\n' "$line" | cut -d, -f3 | tr -d ' ')
        driver=$(printf '%s\n' "$line" | cut -d, -f4 | tr -d ' ')
    fi
fi
if [ -n "$gpu_name" ]; then
    printf '  GPU: %s, SM %s, %s MiB, driver %s\n' "$gpu_name" "$compute_cap" "$vram_mib" "$driver"
else
    printf '  GPU: no NVIDIA GPU detected\n'
fi

ram_gib=""
if [ -r /proc/meminfo ]; then
    ram_kib=$(awk '/^MemTotal:/ { print $2 }' /proc/meminfo)
    ram_gib=$((ram_kib / 1024 / 1024))
    printf '  System memory: %s GiB\n' "$ram_gib"
fi
if [ -r /proc/cpuinfo ]; then
    flags=$(grep -m1 '^flags' /proc/cpuinfo || true)
    case "$flags" in
        *avx2*) printf '  CPU: AVX2 supported\n' ;;
        *) printf '  CPU: AVX2 not reported\n' ;;
    esac
fi

if [ "$CHECK" -eq 1 ]; then
    printf '  Mode: %s\n' "$MODE"
    printf '  Install directory: %s\n' "$install_dir"
    printf 'Check only. Nothing was installed.\n'
    exit 0
fi

if [ "$MODE" = source ]; then
    for tool in git cmake c++ python3; do
        command -v "$tool" >/dev/null 2>&1 || die "$tool is needed for a source build"
    done
    if [ "$uname_s" != Linux ]; then
        die "source builds on $uname_s are documented at docs/betelgeuse.md; this script supports Linux source builds"
    fi
    command -v nvcc >/dev/null 2>&1 || nvcc=$(find /opt/cuda/bin -maxdepth 1 -name nvcc -type f 2>/dev/null | head -n 1 || true)
    [ -n "$nvcc" ] || die "CUDA nvcc is needed for the native engine; see docs/betelgeuse.md"
    arch=$compute_cap
    [ -n "$arch" ] || arch=86
    arch=${arch%.*}${arch#*.}
    src_dir=$data_root/betelgeuse/src-$VERSION
    if [ ! -d "$src_dir/.git" ]; then
        printf '  Fetching source %s\n' "$VERSION"
        git clone --depth 1 --branch "$VERSION" "https://github.com/$REPO.git" "$src_dir"
    fi
    printf '  Building SM%s from source\n' "$arch"
    cmake -S "$src_dir" -B "$src_dir/build" \
        -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DGGML_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_ARCHITECTURES="$arch" \
        -DLLAMA_BUILD_INKLING2_ENGINE=ON -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
    cmake --build "$src_dir/build" --target bel-server bel-cli llama-ink2 -j
    mkdir -p "$bin_dir"
    wrapper=$bin_dir/betelgeuse
    printf '#!/bin/sh\nexec python3 "%s/tools/ux/betelgeuse.py" "$@"\n' "$src_dir" > "$wrapper"
    chmod +x "$wrapper"
    printf 'Installed source build. Run: betelgeuse pull inkling-2-mini\n'
    printf '  Binaries: %s/build/bin\n' "$src_dir"
    case ":$PATH:" in
        *":$bin_dir:"*) ;;
        *) printf '  Add %s to PATH, or run %s/betelgeuse directly.\n' "$bin_dir" "$bin_dir" ;;
    esac
    exit 0
fi

if [ "$uname_s" != Linux ] || [ "$uname_m" != x86_64 ]; then
    die "no prebuilt binary for $uname_s $uname_m; use --source on Linux or see docs/install.md for other platforms"
fi
if [ "$compute_cap" != 8.6 ]; then
    die "the published binary is SM86 only (detected SM ${compute_cap:-unknown}); use --source to build for this GPU"
fi
if [ -n "$driver" ]; then
    oldest=$(printf '%s\n%s\n' 580 "$driver" | sort -V | head -n 1)
    [ "$oldest" = 580 ] || die "NVIDIA driver $driver is too old for CUDA 13.3; upgrade to 580 or newer"
fi
if [ -n "$ram_gib" ] && [ "$ram_gib" -lt 12 ]; then
    printf '  Warning: less than 12 GiB system memory; generation may be constrained.\n'
fi

if [ "$LATEST" -eq 1 ]; then
    asset_url=$BASE/latest/download/$ARCHIVE
    sum_url=$BASE/latest/download/$ARCHIVE.sha256
else
    asset_url=$BASE/download/$VERSION/$ARCHIVE
    sum_url=$BASE/download/$VERSION/$ARCHIVE.sha256
fi
asset_url=${BETELGEUSE_ARCHIVE_URL:-$asset_url}
sum_url=${BETELGEUSE_CHECKSUM_URL:-$sum_url}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM
printf '  Downloading %s\n' "$ARCHIVE"
for url in "$asset_url"; do
    curl -fL --retry 3 --connect-timeout 15 --max-time 900 "$url" -o "$tmp/$ARCHIVE" || die "download failed"
done
curl -fL --retry 3 --connect-timeout 15 --max-time 120 "$sum_url" -o "$tmp/$ARCHIVE.sha256" || die "checksum download failed"
printf '  Verifying checksum\n'
(cd "$tmp" && sha256sum -c "$ARCHIVE.sha256") || die "checksum mismatch; nothing was installed"

mkdir -p "$(dirname "$install_dir")" "$bin_dir"
incoming=$install_dir.incoming
rm -rf "$incoming"
mkdir -p "$incoming"
tar -xzf "$tmp/$ARCHIVE" -C "$incoming" --strip-components=1
chmod +x "$incoming/bin/betelgeuse"
rm -rf "$install_dir"
mv "$incoming" "$install_dir"
ln -sfn "$install_dir/bin/betelgeuse" "$bin_dir/betelgeuse"
printf 'Installed. Run: betelgeuse pull inkling-2-mini\n'
printf '  Install directory: %s\n' "$install_dir"
case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) printf '  Add %s to PATH, or run %s/betelgeuse directly.\n' "$bin_dir" "$bin_dir" ;;
esac

if [ "$WITH_MODEL" -eq 1 ]; then
    "$bin_dir/betelgeuse" pull inkling-2-mini
fi
