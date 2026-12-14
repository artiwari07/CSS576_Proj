#!/bin/sh
# Starts the spam check app. The first run creates .venv and installs the packages.
set -e
cd "$(dirname "$0")"

supported() { "$1" -c 'import sys; sys.exit(not (3, 9) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null; }

if [ ! -x .venv/bin/python ]; then
    for py in python3.12 python3.11 python3.10 python3.9 python3 /usr/bin/python3; do
        if supported "$py"; then found="$py"; break; fi
    done
    if [ -z "$found" ]; then
        echo "Python 3.9 to 3.12 is needed (the model's packages do not install on 3.13 or newer)."
        exit 1
    fi
    "$found" -m venv .venv
fi

if ! cmp -s src/app/requirements.txt .venv/installed-app.txt; then
    echo "Installing packages (first run only)..."
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -r src/app/requirements.txt
    cp src/app/requirements.txt .venv/installed-app.txt
fi

exec .venv/bin/python -m streamlit run src/app/main.py
