#!/usr/bin/env sh
# Unsloth Foundation Toolkit bootstrap — Linux / macOS / WSL2
#   curl -fsSL https://raw.githubusercontent.com/AES256Afro/Unsloth-Foundation-Toolkit/main/scripts/install.sh | sh
set -eu

REPO="https://github.com/AES256Afro/Unsloth-Foundation-Toolkit"
DIR="${UFT_HOME:-$HOME/.uft}"

echo "== Unsloth Foundation Toolkit bootstrap =="

# 1. python3 present?
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found. Install Python 3.11+ first." >&2
  exit 1
fi

# 2. get the toolkit (git clone or tarball fallback)
if command -v git >/dev/null 2>&1; then
  if [ -d "$DIR/.git" ]; then
    git -C "$DIR" pull --ff-only || true
  else
    git clone --depth 1 "$REPO" "$DIR"
  fi
else
  echo "git not found — downloading tarball…"
  mkdir -p "$DIR"
  curl -fsSL "$REPO/archive/refs/heads/main.tar.gz" \
    | tar xz -C "$DIR" --strip-components=1
fi

# 3. install the uft CLI (user-level, no deps needed)
python3 -m pip install --user --quiet --break-system-packages "$DIR" 2>/dev/null \
  || python3 -m pip install --user --quiet "$DIR"

echo ""
echo "Installed. Run:"
echo "  uft doctor        # diagnose this machine"
echo "  uft install       # get the correct Unsloth install plan"
echo ""
# 4. run the doctor immediately so the user gets instant value
python3 -m uft doctor || true
