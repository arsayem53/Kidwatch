#!/usr/bin/env bash
# Starts KidWatch and opens the dashboard in your browser.
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then
  echo "No virtual environment yet. Run these once:"
  echo "  python3 -m venv venv"
  echo "  venv/bin/pip install -r requirements.txt"
  exit 1
fi
fuser -k 5000/tcp 2>/dev/null && sleep 1
(sleep 3; xdg-open http://localhost:5000) >/dev/null 2>&1 &
exec venv/bin/python app.py "$@"
