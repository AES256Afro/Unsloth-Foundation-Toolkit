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

# 3. old pip (e.g. Apple's stock 3.9) can't read modern pyproject metadata
#    and silently installs an empty "UNKNOWN-0.0.0" — upgrade it first.
python3 -m pip install --user --quiet --upgrade pip 2>/dev/null || true

# 4. install the uft CLI (user-level, no deps needed)
python3 -m pip install --user --quiet --break-system-packages "$DIR" 2>/dev/null \
  || python3 -m pip install --user --quiet "$DIR"

# 5. make sure the user-scripts dir is on PATH (macOS puts it off-PATH)
USERBASE="$(python3 -m site --user-base 2>/dev/null || true)"
if [ -n "$USERBASE" ] && ! command -v uft >/dev/null 2>&1; then
  echo ""
  echo "NOTE: add this to your shell profile so 'uft' is on PATH:"
  echo "  export PATH=\"$USERBASE/bin:\$PATH\""
  echo "Until then you can always use:  python3 -m uft <command>"
fi

echo ""
echo "Installed. Run:"
echo "  uft setup         # guided setup — walks you through everything"
echo "  uft doctor        # diagnose this machine"
echo ""
# 6. run the doctor immediately so the user gets instant value
python3 -m uft doctor || true
