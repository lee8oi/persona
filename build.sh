#!/bin/sh
# build.sh — build the persona binary for testing.
# Stdlib only (no external deps), so a plain go build suffices.
set -eu

cd "$(dirname "$0")"

# Fail fast on correctness issues before producing the binary.
unformatted=$(gofmt -l .)
if [ -n "$unformatted" ]; then
	echo "gofmt: files need formatting:"
	echo "$unformatted"
	exit 1
fi
go vet ./...
go test ./...

go build -o persona .
echo "built ./persona"
