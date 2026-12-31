#!/bin/sh
set -eu

REPOSITORY=${BETELGEUSE_REPOSITORY:-Betelgeuse-AI/Betelgeuse}
VERSION=latest
BACKEND=auto
INSTALL_DIR=${BETELGEUSE_INSTALL_DIR:-"$HOME/.local/opt/betelgeuse"}
CPU_ONLY=0
UNINSTALL=0

usage() {
    cat <<'EOF'
Usage: install.sh [--backend NAME] [--version VERSION] [--install-dir DIR] [--cpu-only] [--uninstall]
Backends are selected only when a matching verified archive exists in the release manifest.
Configuration and downloaded models are stored outside the install directory and are preserved.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --backend) BACKEND=$2; shift 2 ;;
        --version) VERSION=$2; shift 2 ;;
        --install-dir) INSTALL_DIR=$2; shift 2 ;;
        --cpu-only) CPU_ONLY=1; BACKEND=cpu; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$UNINSTALL" -eq 1 ]; then
    rm -rf "$INSTALL_DIR/bin" "$INSTALL_DIR/lib" "$INSTALL_DIR/build-info.json" \
        "$INSTALL_DIR/README.md" "$INSTALL_DIR/LICENSE" "$INSTALL_DIR/RELEASE_NOTES.md" \
        "$INSTALL_DIR/THIRD_PARTY_LICENSES" "$INSTALL_DIR/LICENSE.Strata" "$INSTALL_DIR/licenses" \
        "$INSTALL_DIR/CONTRIBUTING-Inkling.md" "$INSTALL_DIR/NVIDIA-EULA.txt" "$INSTALL_DIR/NVIDIA-LICENSE" \
        "$INSTALL_DIR/LICENSE.cpp-httplib" "$INSTALL_DIR/LICENSE.jsonhpp" "$INSTALL_DIR/LICENSE.BasinKV" "$INSTALL_DIR/AUTHORS" "$INSTALL_DIR/install.sh" "$INSTALL_DIR/docs/guides/nemochonk.md"
    echo "Removed Betelgeuse binaries from $INSTALL_DIR. User data was left untouched."
    exit 0
fi

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)
case "$OS" in linux) OS=linux ;; darwin) OS=macos ;; *) echo "Unsupported operating system: $OS" >&2; exit 3 ;; esac
case "$ARCH" in amd64|x86_64) ARCH=x86_64 ;; arm64|aarch64) ARCH=aarch64 ;; esac

if [ "$BACKEND" = auto ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d '[:space:]')
        DRIVER_MAJOR=${DRIVER%%.*}
        CAPABILITY=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')
        case "$DRIVER_MAJOR" in ''|*[!0-9]*) echo "Could not read the NVIDIA driver version." >&2; exit 4 ;; esac
        [ "$DRIVER_MAJOR" -ge 580 ] || { echo "CUDA 13 requires NVIDIA driver 580 or newer; found $DRIVER." >&2; exit 4; }
        [ "$CAPABILITY" = "8.6" ] || { echo "This verified archive targets SM86; detected compute capability ${CAPABILITY:-unknown}." >&2; exit 4; }
        BACKEND=cuda13
    else
        echo "No supported NVIDIA CUDA installation was detected. This release has no CPU-only fallback." >&2
        exit 4
    fi
fi

if [ "$VERSION" = latest ]; then
    RELEASE_JSON=$(curl --fail --location --silent --show-error "https://api.github.com/repos/$REPOSITORY/releases/latest")
    VERSION=$(printf '%s' "$RELEASE_JSON" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\{0,1\}\([^"]*\)".*/\1/p' | head -n 1)
    [ -n "$VERSION" ] || { echo "Could not determine the latest Betelgeuse release." >&2; exit 5; }
fi
VERSION=${VERSION#v}
TAG="v$VERSION"
BASE="https://github.com/$REPOSITORY/releases/download/$TAG"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/betelgeuse-install.XXXXXX")
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
curl --fail --location --silent --show-error "$BASE/install-manifest.txt" -o "$TMP/install-manifest.txt"
ROW=$(awk -F '\t' -v os="$OS" -v arch="$ARCH" -v backend="$BACKEND" '$1 !~ /^#/ && NF >= 8 && $2 == os && $3 == arch && $4 == backend { print; exit }' "$TMP/install-manifest.txt")
if [ -z "$ROW" ]; then
    echo "No verified $OS/$ARCH/$BACKEND artifact is available in $TAG." >&2
    exit 5
fi
ARTIFACT=$(printf '%s\n' "$ROW" | cut -f1)
EXPECTED=$(printf '%s\n' "$ROW" | cut -f6)
curl --fail --location --show-error "$BASE/$ARTIFACT" -o "$TMP/$ARTIFACT"
if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL=$(sha256sum "$TMP/$ARTIFACT" | awk '{print $1}')
else
    ACTUAL=$(shasum -a 256 "$TMP/$ARTIFACT" | awk '{print $1}')
fi
[ "$ACTUAL" = "$EXPECTED" ] || { echo "SHA-256 verification failed for $ARTIFACT" >&2; exit 6; }
mkdir -p "$TMP/unpacked" "$INSTALL_DIR"
case "$ARTIFACT" in *.tar.gz) tar -xzf "$TMP/$ARTIFACT" -C "$TMP/unpacked" ;; *.zip) unzip -q "$TMP/$ARTIFACT" -d "$TMP/unpacked" ;; *) echo "Unsupported archive: $ARTIFACT" >&2; exit 7 ;; esac
mkdir -p "$INSTALL_DIR/docs/guides"
for item in bin lib licenses AUTHORS install.sh docs/guides/nemochonk.md LICENSE.BasinKV build-info.json README.md LICENSE RELEASE_NOTES.md THIRD_PARTY_LICENSES LICENSE.Strata CONTRIBUTING-Inkling.md NVIDIA-EULA.txt NVIDIA-LICENSE LICENSE.cpp-httplib LICENSE.jsonhpp; do
    if [ -e "$TMP/unpacked/$item" ]; then
        rm -rf "$INSTALL_DIR/$item"
        cp -a "$TMP/unpacked/$item" "$INSTALL_DIR/$item"
    fi
done
echo "Installed Betelgeuse $VERSION ($BACKEND) in $INSTALL_DIR"
echo "Run: $INSTALL_DIR/bin/betelgeuse models"
case ":$PATH:" in
    *":$INSTALL_DIR/bin:"*) ;;
    *)
        case "$(basename -- "${SHELL:-sh}")" in
            fish) echo "Add to PATH (fish): fish_add_path $INSTALL_DIR/bin" ;;
            zsh)  echo "Add to PATH (zsh): export PATH=\"$INSTALL_DIR/bin:$PATH\" && echo 'export PATH=\"$INSTALL_DIR/bin:$PATH\"' >> ~/.zshrc" ;;
            *)    echo "Add to PATH (bash): export PATH=\"$INSTALL_DIR/bin:$PATH\" && echo 'export PATH=\"$INSTALL_DIR/bin:$PATH\"' >> ~/.bashrc" ;;
        esac
        ;;
esac
