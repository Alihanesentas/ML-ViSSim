#!/bin/zsh
# macOS Finder launcher. Keep the terminal open while using the local lab.
set -eu
cd "${0:A:h}"
for candidate in /opt/homebrew/bin/python3 /usr/local/bin/python3 "$(command -v python3 || true)"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3,12))'; then
        exec "$candidate" start.py --library
    fi
done
echo "ML-ViSSim requires Python 3.12 or newer. See README.md."
exit 1
