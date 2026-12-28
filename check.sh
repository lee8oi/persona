#!/bin/bash
# check.sh — soak-test health check for the persona archive.
#
# Verifies that archives under ~/.local/share/persona/<name>/archive/ are
# growing as expected between runs, that every line parses as a valid
# archived message or session-end marker, and that the losslessness
# invariants hold (grow-only; no content shrinks between snapshots).
#
# State: a snapshot of per-file line counts is kept in check.state (next to
# this script, gitignored) so "growth" means growth since the last run.
# Delete check.state to reset the baseline.
#
# Usage:
#   ./check.sh                 run all checks, write snapshot
#   ./check.sh --reset         discard the snapshot and re-baseline
#   ./check.sh -h|--help       this text
#
# Exit codes: 0 = healthy, 1 = a check failed, 2 = usage error.
set -u

DATA_ROOT="${HOME}/.local/share/persona"
STATE_FILE="$(dirname "$0")/check.state"

# Colors/spinners kept off; plain text for terminal or log capture.
PASS=0; FAIL=0; WARN=0

ok()   { printf '  ok:   %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  FAIL: %s\n' "$1"; FAIL=$((FAIL+1)); }
warn() { printf '  warn: %s\n' "$1"; WARN=$((WARN+1)); }

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
	sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
	exit 0
fi
if [ $# -gt 1 ]; then
	echo "usage: $(basename "$0") [--reset]" >&2
	exit 2
fi
if [ "${1:-}" = "--reset" ]; then
	rm -f "$STATE_FILE"
	echo "snapshot reset: this run re-baselines line counts"
fi

# ---------------------------------------------------------------------------
# 1. Structural checks on every archive file: every line must be either a
#    valid JSON message ({time,role,content}) or a readable marker line
#    ("<RFC3339> <note>"). Anything else counts as corruption. Consecutive
#    duplicate JSON lines are reported as a warning only — the documented
#    benign failure mode of archive-before-save crash ordering.
# ---------------------------------------------------------------------------
echo "== archive structure =="

FOUND_ANY=0
for archive_dir in "$DATA_ROOT"/*/archive; do
	[ -d "$archive_dir" ] || continue
	FOUND_ANY=1
	for f in "$archive_dir"/*.jsonl; do
		[ -e "$f" ] || continue
		result=$(python3 - "$f" <<'PY'
import json, sys
path = sys.argv[1]
msgs = markers = bad_lines = dups = empty_roles = 0
prev = None
seen_ids = set()
iddups = 0
with open(path, encoding="utf-8", errors="replace") as fh:
    for lineno, raw in enumerate(fh, 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(obj, dict) or not {"time", "role", "content"} <= set(obj):
                bad_lines += 1
                continue
            if not obj.get("role"):
                empty_roles += 1
            if prev == line:
                dups += 1
            prev = line
            mid = obj.get("id")
            if mid:
                if mid in seen_ids:
                    iddups += 1
                seen_ids.add(mid)
            msgs += 1
        else:
            # marker: RFC3339 timestamp, space, note text
            parts = line.split(" ", 1)
            if len(parts) == 2 and len(parts[0]) >= 20 and parts[0][4] == "-" and parts[0][7] == "-":
                markers += 1
            else:
                bad_lines += 1
            prev = None
print(f"{msgs} {markers} {bad_lines} {dups} {empty_roles} {iddups}")
PY
		) || {
			bad "${f#$HOME/}: python3 failed while checking this archive"
			continue
		}
		read -r msgs markers bad_lines dups empty_roles iddups <<<"$result"
		rel="${f#$HOME/}"
		if [ "$bad_lines" -gt 0 ]; then
			bad "$rel: $bad_lines unparseable/corrupt line(s)"
		else
			ok "$rel: $msgs messages, $markers marker(s), all lines valid"
		fi
		[ "$dups" -gt 0 ] && warn "$rel: $dups consecutive duplicate line(s) (benign crash artifact, but worth knowing)"
		[ "${iddups:-0}" -gt 0 ] && warn "$rel: $iddups duplicate message id(s) (crash re-append; readers collapse these)"
		[ "$empty_roles" -gt 0 ] && warn "$rel: $empty_roles message(s) with empty role"
	done
done

if [ "$FOUND_ANY" -eq 0 ]; then
	echo "  note: no archive directories/files yet — nothing archived,"
	echo "        expected during the first stretch of the soak."
fi

# ---------------------------------------------------------------------------
# 2. Growth check: compare message-line counts per archive file against the
#    last snapshot. Archives are append-only; any file with FEWER valid
#    message lines than before indicates data loss and is a hard failure.
#    New files and grown files are reported as progress. Equal counts are
#    fine (no trims or /new events since last run).
# ---------------------------------------------------------------------------
echo
echo "== growth vs. last snapshot =="

# Snapshot format: <sha-free path> <msgcount>, one per line.
declare -A PREV
if [ -f "$STATE_FILE" ]; then
	while read -r p c; do
		[ -n "$p" ] && PREV["$p"]="$c"
	done <"$STATE_FILE"
fi

TMP_STATE="$(mktemp)"
declare -A SEEN
for archive_dir in "$DATA_ROOT"/*/archive; do
	[ -d "$archive_dir" ] || continue
	for f in "$archive_dir"/*.jsonl; do
		[ -e "$f" ] || continue
		SEEN["$f"]=1
		count=$(grep -c '^{' "$f" || true)
		prev="${PREV[$f]:-}"
		if [ -z "$prev" ]; then
			ok "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$f"): new, $count message(s)"
		elif [ "$count" -lt "$prev" ]; then
			bad "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$f"): SHRANK ($prev -> $count) — possible data loss"
		elif [ "$count" -gt "$prev" ]; then
			ok "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$f"): grew $prev -> $count"
		else
			ok "$(basename "$(dirname "$(dirname "$f")")")/$(basename "$f"): unchanged ($count)"
		fi
		printf '%s %s\n' "$f" "$count" >>"$TMP_STATE"
	done
done
for p in "${!PREV[@]}"; do
	if [ -z "${SEEN[$p]:-}" ]; then
		bad "${p#$HOME/}: archive deleted since last snapshot (was ${PREV[$p]} message(s))"
	fi
done

if [ "$FAIL" -eq 0 ]; then
	mv "$TMP_STATE" "$STATE_FILE"
else
	rm -f "$TMP_STATE"
	echo "  note: snapshot not updated because a check failed"
fi

# ---------------------------------------------------------------------------
# 3. Installed-binary sanity: the system persona should run, report a
#    version, and the model it defaults to should exist in the local store.
# ---------------------------------------------------------------------------
echo
echo "== binary & server =="

if command -v persona >/dev/null 2>&1; then
	v=$(persona -version 2>/dev/null) && ok "installed persona reports version: $v" \
		|| bad "'persona -version' failed on the installed binary"
else
	warn "'persona' not on PATH (can't check installed version)"
fi

if curl -sf --max-time 3 http://localhost:11434/api/tags >/dev/null 2>&1; then
	ok "Ollama reachable on localhost:11434"
	default_model=$(curl -sf --max-time 3 http://localhost:11434/api/tags | python3 -c 'import json,sys; print("\n".join(m["name"] for m in json.load(sys.stdin)["models"]))')
	if printf '%s' "$default_model" | grep -q '^qwen3:8b'; then
		ok "qwen3:8b present in model store (init-template default)"
	else
		warn "qwen3:8b not found in store; personas created with the init template will need -model"
	fi
else
	bad "Ollama not reachable on localhost:11434 — chat, trim-archival, and /recall -use are dead"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo
echo "summary: $PASS passed, $WARN warning(s), $FAIL failed"
[ "$FAIL" -eq 0 ]
