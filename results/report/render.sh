#!/usr/bin/env bash
# Rebuild data.json and render partial_results.html from the template.
set -e; cd "$(dirname "$0")"
$HOME/envs/pytorch/bin/python build_data.py
$HOME/envs/pytorch/bin/python - <<'PY'
import json, subprocess
t = open("partial_results.template.html").read()
stamp = subprocess.check_output(["bash", "-c", "TZ=America/Los_Angeles date '+%b %-d, %Y, %-I:%M %p %Z'"]).decode().strip()
d = open("data.json").read().replace("</", "<\\/")
open("partial_results.html", "w").write(t.replace("__DATA__", d).replace("__STAMP__", stamp))
PY
