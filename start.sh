#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python -u bot.py
