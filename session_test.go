package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

// ---------------------------------------------------------------------------
// session.go: save/load round-trip and atomicity
// ---------------------------------------------------------------------------

func TestSaveLoadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "2026-12-09-120000.json")
	s := &Session{
		Persona:  "testbot",
		Model:    "qwen3:8b",
		System:   "sys",
		Summary:  "sum",
		Evicted:  4,
		Archived: true,
		Messages: []Message{
			{Role: "user", Content: "hello"},
			{Role: "assistant", Content: "hi"},
		},
		Inject: []Message{{Role: "system", Content: "ephemeral"}},
	}
	if err := s.Save(path); err != nil {
		t.Fatalf("Save: %v", err)
	}
	got, err := LoadSession(path)
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	if got.Persona != "testbot" || got.Model != "qwen3:8b" || got.System != "sys" ||
		got.Summary != "sum" || got.Evicted != 4 || !got.Archived {
		t.Errorf("round-trip lost fields: %+v", got)
	}
	if len(got.Messages) != 2 || got.Messages[0].Content != "hello" {
		t.Errorf("round-trip lost messages: %+v", got.Messages)
	}
	if got.Inject != nil {
		t.Errorf("Inject must never persist, got %v", got.Inject)
	}
}

// TestSaveUnwritablePathErrors pins the failure mode the REPL loop treats
// as exit-grade since the mid-loop save check: Save must return a real
// error when the target cannot be written.
func TestSaveUnwritablePathErrors(t *testing.T) {
	dir := t.TempDir()
	// A read-only parent directory makes the temp-file write inside Save fail.
	ro := filepath.Join(dir, "ro")
	if err := os.Mkdir(ro, 0o500); err != nil {
		t.Fatal(err)
	}
	s := &Session{Persona: "p", Model: "m", System: "s"}
	if err := s.Save(filepath.Join(ro, "s.json")); err == nil {
		t.Error("Save to a read-only directory must error")
	}
}

func TestSaveOverwriteAtomic(t *testing.T) {
	// A save over an existing file must leave either the old or the new
	// complete file, never a truncated mix. Temp+rename guarantees this;
	// pin that no ".tmp" litter remains after a successful save.
	dir := t.TempDir()
	path := filepath.Join(dir, "s.json")
	s := &Session{Persona: "p", Model: "m", System: "s"}
	if err := s.Save(path); err != nil {
		t.Fatal(err)
	}
	s.Messages = []Message{{Role: "user", Content: strings.Repeat("z", 100000)}}
	if err := s.Save(path); err != nil {
		t.Fatal(err)
	}
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Errorf("temp file litter: %s", e.Name())
		}
	}
	if _, err := LoadSession(path); err != nil {
		t.Errorf("load after overwrite failed: %v", err)
	}
}

// ---------------------------------------------------------------------------
// session.go: findLatestSession sort (regression guard for ef8bf35)
// ---------------------------------------------------------------------------

func writeSessionFile(t *testing.T, dir, name string, msgs []Message, modAge time.Duration) {
	t.Helper()
	data, _ := json.Marshal(&Session{Persona: "p", Model: "m", System: "s", Messages: msgs})
	if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
		t.Fatal(err)
	}
	if modAge > 0 {
		past := time.Now().Add(-modAge)
		if err := os.Chtimes(filepath.Join(dir, name), past, past); err != nil {
			t.Fatal(err)
		}
	}
}

func TestFindLatestSessionTimestampedWins(t *testing.T) {
	dir := t.TempDir()
	writeSessionFile(t, dir, "zebra.json", nil, 0)                  // legacy plain name, newest mtime
	writeSessionFile(t, dir, "2026-01-01-000001.json", nil, 0)      // old timestamp
	writeSessionFile(t, dir, "2026-12-09-120000.json", nil, 0)      // newest timestamp, fresh session
	writeSessionFile(t, dir, "2026-12-09-120000-save.json", nil, 0) // same second, /save copy
	latest, ok := findLatestSession(dir)
	if !ok {
		t.Fatal("no session found")
	}
	// Tie at same second: name-descending so the fresh session beats its
	// save copy ("." sorts after "-").
	if filepath.Base(latest) != "2026-12-09-120000.json" {
		t.Errorf("latest = %s, want 2026-12-09-120000.json (fresh wins same-second tie)", filepath.Base(latest))
	}
}

func TestFindLatestSessionLegacyByMtime(t *testing.T) {
	dir := t.TempDir()
	writeSessionFile(t, dir, "zebra.json", nil, 2*time.Hour)
	writeSessionFile(t, dir, "alpha.json", nil, 1*time.Hour)
	latest, ok := findLatestSession(dir)
	if !ok || filepath.Base(latest) != "alpha.json" {
		t.Errorf("latest = %v %s, want alpha.json by mtime", ok, latest)
	}
}

func TestFindLatestSessionTimestampBeatsLegacy(t *testing.T) {
	// Even a legacy file with a FRESHER mtime than the timestamped file
	// must lose: parsed timestamps outrank mtime-only files.
	dir := t.TempDir()
	writeSessionFile(t, dir, "2026-10-01-000001.json", nil, 24*time.Hour)
	writeSessionFile(t, dir, "zebra.json", nil, 0) // mtime now
	latest, ok := findLatestSession(dir)
	if !ok || filepath.Base(latest) != "2026-10-01-000001.json" {
		t.Errorf("latest = %v %s, want timestamped file despite older mtime", ok, latest)
	}
}

func TestFindLatestSessionEmpty(t *testing.T) {
	if _, ok := findLatestSession(t.TempDir()); ok {
		t.Error("empty dir must yield no session")
	}
}

// ---------------------------------------------------------------------------
// session.go: archive read/write and path mapping
// ---------------------------------------------------------------------------

func TestArchivePathForMapping(t *testing.T) {
	got := archivePathFor("/home/u/.local/share/persona/marcus/sessions/2026-12-09-120000.json")
	want := "/home/u/.local/share/persona/marcus/archive/2026-12-09-120000.jsonl"
	if got != want {
		t.Errorf("archivePathFor = %s, want %s", got, want)
	}
}

func TestAppendArchiveLineFormat(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	msgs := []Message{
		{Role: "user", Content: "hello"},
		{Role: "assistant", Content: "multi\nline\ncontent"},
	}
	if err := appendArchive(path, msgs, 0); err != nil {
		t.Fatalf("appendArchive: %v", err)
	}
	lines := readArchiveLines(path)
	if len(lines) != 2 {
		t.Fatalf("read %d lines, want 2", len(lines))
	}
	if lines[0].Role != "user" || lines[0].Content != "hello" {
		t.Errorf("line 0 = %+v", lines[0])
	}
	if lines[1].Content != "multi\nline\ncontent" {
		t.Errorf("multiline content corrupted: %q", lines[1].Content)
	}
	if lines[0].Time == "" {
		t.Error("archive time must be set")
	}
	var raw map[string]string
	if err := json.Unmarshal([]byte(readRawFirstLine(t, path)), &raw); err != nil {
		t.Errorf("archive line is not valid JSON: %v", err)
	}
}

func readRawFirstLine(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.SplitN(string(data), "\n", 2)[0]
}

func TestAppendArchiveAppendsNotOverwrites(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	if err := appendArchive(path, []Message{{Role: "user", Content: "one"}}, 0); err != nil {
		t.Fatal(err)
	}
	if err := appendArchive(path, []Message{{Role: "user", Content: "two"}}, 1); err != nil {
		t.Fatal(err)
	}
	lines := readArchiveLines(path)
	if len(lines) != 2 || lines[0].Content != "one" || lines[1].Content != "two" {
		t.Errorf("append ordering broken: %+v", lines)
	}
}

func TestReadArchiveLinesTolerance(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	content := strings.Join([]string{
		`{"time":"2026-12-09T12:00:00Z","role":"user","content":"good"}`,
		`2026-12-09T12:01:00Z --- session archived at /new ---`, // marker: skipped
		`{"time":"2026-12-09T12:02:00Z","role":"user` + ",\x60", // torn tail: skipped
		`{"time":"2026-12-09T12:03:00Z","role":"user","content":"after"}`,
		``, // empty: skipped
	}, "\n")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	lines := readArchiveLines(path)
	if len(lines) != 2 {
		t.Fatalf("tolerant reader returned %d lines, want 2", len(lines))
	}
	if lines[0].Content != "good" || lines[1].Content != "after" {
		t.Errorf("tolerance changed content: %+v", lines)
	}
}

func TestReadArchiveLinesMissingFile(t *testing.T) {
	if got := readArchiveLines(filepath.Join(t.TempDir(), "nope.jsonl")); len(got) != 0 {
		t.Errorf("missing file must yield nil, got %v", got)
	}
}

// ---------------------------------------------------------------------------
// session.go: recallCommand matching semantics (via the scan internals the
// command drives; output goes to stdout, so assert on staged Inject)
// ---------------------------------------------------------------------------

func TestRecallUseStagesInject(t *testing.T) {
	dir := t.TempDir()
	seed := strings.Join([]string{
		`{"time":"t","role":"user","content":"The Widget Report covers quarterly widgets"}`,
		`{"time":"t","role":"assistant","content":"widgets are our business"}`,
		`{"time":"t","role":"user","content":"unrelated smalltalk"}`,
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(dir, "2026-12-09-120000.jsonl"), []byte(seed), 0o644); err != nil {
		t.Fatal(err)
	}

	var inject []Message
	recallCommand(dir, "-use widget", &inject)
	if len(inject) == 0 {
		t.Fatal("-use staged no excerpt")
	}
	for _, m := range inject {
		if m.Role != "system" {
			t.Errorf("injected excerpt role = %s, want system", m.Role)
		}
	}

	inject = nil
	recallCommand(dir, "widget nonexistentterm", &inject) // AND-match must fail
	if len(inject) != 0 {
		t.Errorf("AND-match violation: staged %v on non-matching terms", inject)
	}

	// Multibyte content longer than the multi-excerpt clip cap must stage a
	// rune-boundary-safe excerpt: valid UTF-8, ending in the ellipsis.
	// All runes are 3-byte so a naive byte cut at the cap (2000; 2000 % 3
	// != 0) lands mid-rune. Needs TWO matching messages so staging takes
	// the clipped multi-hit path; a single hit stages whole.
	long := "存储问题。" + strings.Repeat("详细记录", 500) // well over 2000 bytes
	seedLong := `{"time":"t","role":"user","content":"` + long + `"}` + "\n" +
		`{"time":"t","role":"assistant","content":"` + long + `"}` + "\n"
	f, err := os.OpenFile(filepath.Join(dir, "2026-12-09-120000.jsonl"), os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(seedLong); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	inject = nil
	recallCommand(dir, "-use 详细记录", &inject)
	if len(inject) == 0 {
		t.Fatal("long multibyte excerpts not staged")
	}
	if !utf8.ValidString(inject[0].Content) {
		t.Errorf("staged excerpt is not valid UTF-8 (rune split): %q", inject[0].Content[len(inject[0].Content)-100:])
	}
	if !strings.Contains(inject[0].Content, "存储问题。") || !strings.HasSuffix(strings.TrimSpace(inject[0].Content), "...") {
		t.Errorf("staged excerpt unexpectedly truncated/altered: %q", inject[0].Content[len(inject[0].Content)-40:])
	}

	// Single-hit staging: a long matching message must be staged WHOLE,
	// not head-clipped. The verbose-persona scenario from the soak: the
	// payload of a substantive reply lives past any reasonable excerpt
	// cap, so the sole hit rides in full (bounded by injectBudget).
	dir2 := t.TempDir()
	solo := "intro preamble padding " + strings.Repeat("detail ", 700) + "THE BOOK LIST PAYLOAD"
	seedSolo := `{"time":"t","role":"assistant","content":"` + solo + `"}` + "\n"
	if err := os.WriteFile(filepath.Join(dir2, "2026-12-09-120000.jsonl"), []byte(seedSolo), 0o644); err != nil {
		t.Fatal(err)
	}
	inject = nil
	recallCommand(dir2, "-use preamble", &inject)
	if len(inject) == 0 {
		t.Fatal("single long hit not staged")
	}
	if !strings.Contains(inject[0].Content, "THE BOOK LIST PAYLOAD") {
		t.Error("single-hit excerpt was clipped: the payload past the old cap must stage whole")
	}
	if strings.Contains(inject[0].Content, "...") {
		t.Error("single-hit whole staging must not append a truncation ellipsis")
	}
}
