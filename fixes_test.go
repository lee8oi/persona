package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTornArchiveTailDoesNotSwallowNextAppend(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	good := `{"time":"t","role":"user","content":"kept"}` + "\n"
	torn := `{"time":"t","role":"assistant","content":"cut`
	if err := os.WriteFile(path, []byte(good+torn), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := appendArchive(path, []Message{{Role: "user", Content: "next"}}, 1); err != nil {
		t.Fatal(err)
	}
	lines := readArchiveLines(path)
	if len(lines) != 2 || lines[0].Content != "kept" || lines[1].Content != "next" {
		t.Fatalf("torn tail swallowed the next record: %+v", lines)
	}
}

func TestTornMarkerTailRepaired(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	if err := os.WriteFile(path, []byte("2026-01-01T00:00:00Z partial"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := archiveMarker(path, "--- session archived at /new ---"); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	if strings.Contains(string(data), "partial") {
		t.Fatalf("torn marker fragment kept: %q", data)
	}
	if !strings.HasSuffix(string(data), "--- session archived at /new ---\n") {
		t.Fatalf("marker missing: %q", data)
	}
}

func TestSaveUsesPrivateModeAndNoFixedTemp(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "s.json")
	if err := (&Session{Persona: "p", Model: "m"}).Save(path); err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Errorf("session mode = %o, want 0600", fi.Mode().Perm())
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Errorf("fixed temp file left behind")
	}
}

func TestSessionLockExclusive(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "s.json")
	a, err := lockSession(path)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Unlock()
	if _, err := lockSession(path); err == nil {
		t.Fatal("second lock on the same session must fail")
	} else if !strings.Contains(err.Error(), "locked") {
		t.Errorf("lock error = %v, want a clear locked message", err)
	}
}

func TestNewSessionPathAvoidsCollision(t *testing.T) {
	dir := t.TempDir()
	a := newSessionPath(dir)
	if err := os.WriteFile(a, []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	b := newSessionPath(dir)
	if a == b {
		t.Fatalf("new session path reused %s", a)
	}
	if _, err := os.Stat(b); !os.IsNotExist(err) {
		t.Fatalf("second path already exists: %s", b)
	}
}

func TestTrimKeepsLatestExchange(t *testing.T) {
	s := &Session{
		System: "sys",
		Messages: []Message{
			{Role: "user", Content: strings.Repeat("a", 400)},
			{Role: "assistant", Content: strings.Repeat("b", 400)},
			{Role: "user", Content: strings.Repeat("c", 4000)},
			{Role: "assistant", Content: strings.Repeat("d", 4000)},
		},
	}
	s.trim(50)
	if len(s.Messages) != 2 || !strings.HasPrefix(s.Messages[0].Content, "c") {
		t.Fatalf("latest exchange was evicted: %d messages left", len(s.Messages))
	}
}

func TestTrimKeepsPendingUserMessage(t *testing.T) {
	s := &Session{
		System: "sys",
		Messages: []Message{
			{Role: "user", Content: strings.Repeat("a", 400)},
			{Role: "assistant", Content: strings.Repeat("b", 400)},
			{Role: "user", Content: strings.Repeat("c", 4000)},
		},
	}
	s.trim(50)
	if len(s.Messages) != 1 || s.Messages[0].Role != "user" || !strings.HasPrefix(s.Messages[0].Content, "c") {
		t.Fatalf("pending user message was evicted: %+v", s.Messages)
	}
}

func TestValidName(t *testing.T) {
	for _, n := range []string{"", ".", "..", "../x", "a/b", `a\\b`, "x/../../outside"} {
		if err := validName(n); err == nil {
			t.Errorf("validName(%q) accepted", n)
		}
	}
	for _, n := range []string{"marcus", "notes", "a.b"} {
		if err := validName(n); err != nil {
			t.Errorf("validName(%q) = %v", n, err)
		}
	}
}

func TestFrontMatterStrictness(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	p, err := loadPersona(write("bom.md", "\ufeff---\nname: bom\nmodel: m\n---\nsys"))
	if err != nil || p.Name != "bom" || p.System != "sys" {
		t.Errorf("BOM persona: %+v %v", p, err)
	}
	if _, err := loadPersona(write("nan.md", "---\nmodel: m\ntemperature: NaN\n---\nsys")); err == nil {
		t.Error("NaN temperature accepted")
	}
	if _, err := loadPersona(write("inf.md", "---\nmodel: m\ntemperature: Inf\n---\nsys")); err == nil {
		t.Error("Inf temperature accepted")
	}
	if _, err := loadPersona(write("trav.md", "---\nname: ../../outside\nmodel: m\n---\nsys")); err == nil {
		t.Error("traversal front-matter name accepted")
	}
	// A line that merely starts with --- is not the closing delimiter.
	p, err = loadPersona(write("dash.md", "---\nmodel: m\n---not-a-close\n---\nsys"))
	if err != nil {
		t.Fatalf("exact closing delimiter rejected: %v", err)
	}
	if p.System != "sys" {
		t.Errorf("system = %q, want sys (---not-a-close must not close front matter)", p.System)
	}
}

func TestPersonaFileFallsBackToTxt(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "ada.txt"), []byte("---\nmodel: m\n---\nsys"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := filepath.Base(personaFile(dir, "ada")); got != "ada.txt" {
		t.Errorf("personaFile = %s, want ada.txt", got)
	}
}

func TestArchiveIDDedupNonAdjacent(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	lines := []string{
		`{"id":"m:0","time":"t1","role":"user","content":"A"}`,
		`{"id":"m:1","time":"t1","role":"assistant","content":"B"}`,
		`{"id":"m:2","time":"t2","role":"user","content":"C"}`,
		`{"id":"m:0","time":"t3","role":"user","content":"A"}`,
		`{"id":"m:1","time":"t3","role":"assistant","content":"B"}`,
	}
	if err := os.WriteFile(path, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got := readArchiveLines(path)
	if len(got) != 3 {
		t.Fatalf("dedup got %d lines, want 3: %+v", len(got), got)
	}
}

func TestLegacyIdenticalLinesKeptByReader(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.jsonl")
	line := `{"time":"t","role":"user","content":"same"}` + "\n"
	if err := os.WriteFile(path, []byte(line+line), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := readArchiveLines(path); len(got) != 2 {
		t.Fatalf("legacy identical lines collapsed by reader: %d", len(got))
	}
}

func TestSaveCopyKeepsArchiveStem(t *testing.T) {
	sess := &Session{Archive: "2026-01-02-150405"}
	path := "/data/marcus/sessions/2026-01-03-000000-000000001-notes.json"
	got := archivePathForSession(sess, path)
	want := "/data/marcus/archive/2026-01-02-150405.jsonl"
	if got != want {
		t.Errorf("archive path = %s, want %s", got, want)
	}
}

func TestCompleteRejectsEmptyAndUndone(t *testing.T) {
	for _, body := range []map[string]any{
		{"message": map[string]any{"content": ""}, "done": true},
		{"message": map[string]any{"content": "partial"}, "done": false},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			json.NewEncoder(w).Encode(body)
		}))
		_, err := complete(newTestAPI(srv), "m", nil)
		srv.Close()
		if err == nil {
			t.Errorf("complete accepted %v", body)
		}
	}
}

func TestStreamRejectsBadStatusAndMalformedLine(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nope", http.StatusNotFound)
	}))
	_, err := streamChat(context.Background(), newTestAPI(srv), "m", nil)
	srv.Close()
	if err == nil || !strings.Contains(err.Error(), "404") {
		t.Errorf("bad status: %v", err)
	}

	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("not-json\n"))
		json.NewEncoder(w).Encode(map[string]any{"message": map[string]any{"content": "x"}, "done": true})
	}))
	_, err = streamChat(context.Background(), newTestAPI(srv), "m", nil)
	srv.Close()
	if err == nil || !strings.Contains(err.Error(), "malformed") {
		t.Errorf("malformed line: %v", err)
	}
}

func TestSummarizeMessagesChunks(t *testing.T) {
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		json.NewEncoder(w).Encode(map[string]any{
			"message": map[string]any{"content": "SUM"},
			"done":    true,
		})
	}))
	defer srv.Close()
	var msgs []Message
	for i := 0; i < 6; i++ {
		msgs = append(msgs, Message{Role: "user", Content: strings.Repeat("turn detail ", 240)})
	}
	got, err := summarizeMessages(newTestAPI(srv), "m", msgs, "")
	if err != nil || got != "SUM" {
		t.Fatalf("summarizeMessages = %q, %v", got, err)
	}
	if calls < 2 {
		t.Errorf("expected chunked calls, got %d", calls)
	}
}
