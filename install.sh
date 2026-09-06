#!/usr/bin/env bash
# Install the samwise CLI from the latest GitHub release.
#
#   curl -fsSL https://raw.githubusercontent.com/Theoistic/Samwise/main/install.sh | bash
#
# Environment:
#   SAMWISE_VERSION      install a specific version (e.g. 0.1.0) instead of the latest
#   SAMWISE_INSTALL_DIR  where to put the binary (default: /usr/local/bin if writable, else ~/.local/bin)
set -euo pipefail

REPO="Theoistic/Samwise"
VERSION="${SAMWISE_VERSION:-}"
INSTALL_DIR="${SAMWISE_INSTALL_DIR:-}"

case "$(uname -s)" in
  Linux)  os="unknown-linux-gnu" ;;
  Darwin) os="apple-darwin" ;;
  MINGW*|MSYS*|CYGWIN*)
    echo "On Windows use PowerShell: irm https://raw.githubusercontent.com/$REPO/main/install.ps1 | iex" >&2
    exit 1 ;;
  *) echo "unsupported OS: $(uname -s) — build from source with: cargo install samwise-cli" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64)  arch="x86_64" ;;
  arm64|aarch64) arch="aarch64" ;;
  *) echo "unsupported architecture: $(uname -m) — build from source with: cargo install samwise-cli" >&2; exit 1 ;;
esac
target="${arch}-${os}"

if [ -z "$VERSION" ]; then
  VERSION="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
    | grep -m1 '"tag_name"' | sed -E 's/.*"v?([^"]+)".*/\1/')"
  [ -n "$VERSION" ] || { echo "could not determine the latest release" >&2; exit 1; }
fi
VERSION="${VERSION#v}"
name="samwise-${VERSION}-${target}"
url="https://github.com/$REPO/releases/download/v${VERSION}/${name}.tar.gz"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "downloading $url"
curl -fsSL "$url" -o "$tmp/samwise.tar.gz"
tar -xzf "$tmp/samwise.tar.gz" -C "$tmp"
bin="$tmp/$name/samwise"
[ -f "$bin" ] || { echo "archive did not contain $name/samwise" >&2; exit 1; }

if [ -z "$INSTALL_DIR" ]; then
  if [ -w /usr/local/bin ]; then INSTALL_DIR="/usr/local/bin"; else INSTALL_DIR="$HOME/.local/bin"; fi
fi
mkdir -p "$INSTALL_DIR"
install -m 755 "$bin" "$INSTALL_DIR/samwise"
echo "installed samwise $VERSION to $INSTALL_DIR/samwise"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) echo "note: $INSTALL_DIR is not on your PATH. Add it with:"
     echo "  export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac
"$INSTALL_DIR/samwise" --version
