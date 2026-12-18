#!/bin/sh
set -eu
exec python /tests/grade.py /app/decoder.py /logs/verifier
