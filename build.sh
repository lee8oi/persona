#!/bin/sh
# build.sh — build the persona binary for testing.
# Stdlib only (no external deps), so a plain go build suffices.
set -eu

cd "$(dirname "$0")"

# Fail fast on correctness issues before producing the binary.
gofmt -l . | grep -q . && { echo "gofmt: files need formatting:"; gofmt -l .; exit 1; }
go vet ./...
go test ./...

go build -o persona .
echo "built ./persona"
