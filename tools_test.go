package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func newTestExecutor(t *testing.T, root string, tools []string, stdinLines ...string) (*ToolExecutor, *bytes.Buffer) {
	t.Helper()
	var out bytes.Buffer
	var in *bufio.Scanner
	if len(stdinLines) > 0 {
		in = bufio.NewScanner(strings.NewReader(strings.Join(stdinLines, "\n") + "\n"))
	} else {
		in = bufio.NewScanner(strings.NewReader(""))
	}
	return &ToolExecutor{
		RootDir:      root,
		AllowedTools: allowedToolSet(tools),
		In:           in,
		Out:          &out,
	}, &out
}

// ---------------------------------------------------------------------------
// Path sandboxing (os.Root): .., absolute paths, symlink escapes
// ---------------------------------------------------------------------------

func TestSandboxRejectsTraversalAbsoluteAndSymlink(t *testing.T) {
	parent := t.TempDir()
	root := filepath.Join(parent, "ws")
	outside := filepath.Join(parent, "secret.txt")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(outside, []byte("top-secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "ok.txt"), []byte("hello\nworld\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Symlink inside root pointing outside root.
	if err := os.Symlink(outside, filepath.Join(root, "escape.txt")); err != nil {
		t.Fatal(err)
	}
	// Symlink directory inside root pointing outside root.
	if err := os.Symlink(parent, filepath.Join(root, "escape_dir")); err != nil {
		t.Fatal(err)
	}

	exec, _ := newTestExecutor(t, root, []string{"read", "write"}, "y", "y", "y", "y")

	// 1. Read escapes must all fail.
	for _, bad := range []string{"../secret.txt", "sub/../../secret.txt", outside, "/etc/passwd", "escape.txt", "escape_dir/secret.txt"} {
		if _, _, err := exec.ReadFile(bad, 0, 0); err == nil {
			t.Errorf("ReadFile(%q) succeeded, want sandbox error", bad)
		}
	}

	// 2. Write escapes must all fail and never touch outside.
	for _, bad := range []string{"../pwn.txt", outside, "escape.txt", "escape_dir/pwn.txt"} {
		if _, err := exec.WriteFile(bad, "pwned", false); err == nil {
			t.Errorf("WriteFile(%q) succeeded, want sandbox error", bad)
		}
	}
	got, _ := os.ReadFile(outside)
	if string(got) != "top-secret" {
		t.Fatalf("outside file was modified: %q", string(got))
	}

	// 3. ListDir escapes must fail.
	for _, bad := range []string{"..", "../", parent, "escape_dir"} {
		if _, err := exec.ListDir(bad); err == nil {
			t.Errorf("ListDir(%q) succeeded, want sandbox error", bad)
		}
	}

	// 4. Search must not follow symlink outside root or accept ".." / abs path.
	for _, bad := range []string{"..", parent} {
		if _, err := exec.Search("secret", bad); err == nil {
			t.Errorf("Search(_, %q) succeeded, want sandbox error", bad)
		}
	}
	res, err := exec.Search("top-secret", ".")
	if err != nil {
		t.Fatalf("Search in root failed: %v", err)
	}
	if strings.Contains(res, "top-secret") {
		t.Errorf("Search leaked outside symlink content: %q", res)
	}

	// 5. Legitimate read inside root works.
	text, _, err := exec.ReadFile("ok.txt", 0, 0)
	if err != nil || !strings.Contains(text, "hello") {
		t.Fatalf("ReadFile(ok.txt) = %q, %v", text, err)
	}
}

// ---------------------------------------------------------------------------
// Size caps and pagination
// ---------------------------------------------------------------------------

func TestToolsSizeCapsAndOffsetLimit(t *testing.T) {
	root := t.TempDir()
	// Oversized read (> 256 KiB).
	big := strings.Repeat("a", maxReadBytes+1024)
	if err := os.WriteFile(filepath.Join(root, "big.txt"), []byte(big), 0o644); err != nil {
		t.Fatal(err)
	}
	// Multi-line file for offset/limit.
	if err := os.WriteFile(filepath.Join(root, "lines.txt"), []byte("L1\nL2\nL3\nL4\nL5"), 0o644); err != nil {
		t.Fatal(err)
	}

	exec, _ := newTestExecutor(t, root, []string{"read", "write"}, "y")

	text, n, err := exec.ReadFile("big.txt", 0, 0)
	if err != nil {
		t.Fatalf("ReadFile big.txt: %v", err)
	}
	if n != maxReadBytes {
		t.Errorf("read bytes = %d, want %d", n, maxReadBytes)
	}
	if !strings.Contains(text, "[truncated:") {
		t.Errorf("expected truncation notice, got tail: %q", text[len(text)-80:])
	}

	sliced, _, err := exec.ReadFile("lines.txt", 2, 2)
	if err != nil {
		t.Fatalf("ReadFile lines.txt: %v", err)
	}
	if !strings.HasPrefix(sliced, "L2\nL3") || !strings.Contains(sliced, "showing lines 2-3 of 5") {
		t.Errorf("unexpected slice: %q", sliced)
	}

	// Oversized write (> 1 MiB) rejected before prompting.
	tooBig := strings.Repeat("b", maxWriteBytes+1)
	if _, err := exec.WriteFile("huge.txt", tooBig, true); err == nil {
		t.Error("expected error for oversized write")
	}
}

// ---------------------------------------------------------------------------
// Write confirmation (injected stdin)
// ---------------------------------------------------------------------------

func TestWriteConfirmationDeclineAndAccept(t *testing.T) {
	root := t.TempDir()

	// Decline new file write.
	execDecline, outDecline := newTestExecutor(t, root, []string{"write"}, "n")
	res, err := execDecline.WriteFile("notes/idea.md", "hello world\n", true)
	if err != nil {
		t.Fatalf("WriteFile decline error: %v", err)
	}
	if !strings.Contains(res, "declined") {
		t.Errorf("result = %q, want declined", res)
	}
	if _, err := os.Stat(filepath.Join(root, "notes/idea.md")); !os.IsNotExist(err) {
		t.Error("file should not exist after decline")
	}
	if !strings.Contains(outDecline.String(), "CREATE notes/idea.md") {
		t.Errorf("prompt missing CREATE header: %q", outDecline.String())
	}

	// Accept new file write.
	execAccept, _ := newTestExecutor(t, root, []string{"write"}, "y")
	res, err = execAccept.WriteFile("notes/idea.md", "line1\nline2\n", true)
	if err != nil {
		t.Fatalf("WriteFile accept error: %v", err)
	}
	if !strings.Contains(res, "created notes/idea.md") {
		t.Errorf("result = %q, want created", res)
	}
	data, err := os.ReadFile(filepath.Join(root, "notes/idea.md"))
	if err != nil || string(data) != "line1\nline2\n" {
		t.Fatalf("written file mismatch: %q, %v", string(data), err)
	}

	// Overwrite: decline first, then accept.
	execOverNo, outOverNo := newTestExecutor(t, root, []string{"write"}, "")
	res, err = execOverNo.WriteFile("notes/idea.md", "line1\nchanged\n", true)
	if err != nil || !strings.Contains(res, "declined") {
		t.Fatalf("default empty answer must decline overwrite: %q, %v", res, err)
	}
	if !strings.Contains(outOverNo.String(), "OVERWRITE notes/idea.md") || !strings.Contains(outOverNo.String(), "first change at line 2") {
		t.Errorf("overwrite prompt missing summary: %q", outOverNo.String())
	}
	data, _ = os.ReadFile(filepath.Join(root, "notes/idea.md"))
	if string(data) != "line1\nline2\n" {
		t.Error("declined overwrite modified file")
	}

	execOverYes, _ := newTestExecutor(t, root, []string{"write"}, "yes")
	res, err = execOverYes.WriteFile("notes/idea.md", "line1\nchanged\n", true)
	if err != nil || !strings.Contains(res, "overwrote notes/idea.md") {
		t.Fatalf("accepted overwrite failed: %q, %v", res, err)
	}
	data, _ = os.ReadFile(filepath.Join(root, "notes/idea.md"))
	if string(data) != "line1\nchanged\n" {
		t.Fatalf("overwritten content = %q", string(data))
	}
}

// ---------------------------------------------------------------------------
// Layer 1 slash commands: /read, /write, /ls
// ---------------------------------------------------------------------------

func TestSlashReadWriteLsCommands(t *testing.T) {
	ws := t.TempDir()
	dataDir := filepath.Join(t.TempDir(), "sessions")
	sessPath := filepath.Join(dataDir, "2026-12-28-120000.json")
	if err := os.WriteFile(filepath.Join(ws, "hello.txt"), []byte("greeting from file"), 0o644); err != nil {
		t.Fatal(err)
	}

	sess := &Session{
		Persona: "tester",
		Model:   "qwen3:8b",
		System:  "sys",
		Messages: []Message{
			{Role: "user", Content: "draft something"},
			{Role: "assistant", Content: "final draft text"},
		},
	}
	model := "qwen3:8b"
	budget := 16000
	in := bufio.NewScanner(strings.NewReader("n\ny\n"))
	exec := &ToolExecutor{RootDir: ws, In: in, Out: &bytes.Buffer{}}

	// /read loads file into sess.Messages with filename label.
	beforeTokens := promptEstimate(sess.buildPrompt())
	handleCommand("/read hello.txt", &sess, &sessPath, &model, &budget, dataDir, api{}, in, exec)
	last := sess.Messages[len(sess.Messages)-1]
	if last.Role != "user" || !strings.Contains(last.Content, "[file: hello.txt]") || !strings.Contains(last.Content, "greeting from file") {
		t.Fatalf("/read message = %+v", last)
	}
	if promptEstimate(sess.buildPrompt()) <= beforeTokens {
		t.Error("/read content must count toward token budget")
	}

	// /write creates new file without confirmation.
	handleCommand("/write out.md", &sess, &sessPath, &model, &budget, dataDir, api{}, in, exec)
	got, err := os.ReadFile(filepath.Join(ws, "out.md"))
	if err != nil || string(got) != "final draft text" {
		t.Fatalf("/write created file = %q, %v", string(got), err)
	}

	// /write overwrite asks confirmation: first "n" keeps old, second "y" overwrites.
	sess.Messages = append(sess.Messages, Message{Role: "assistant", Content: "updated draft"})
	handleCommand("/write out.md", &sess, &sessPath, &model, &budget, dataDir, api{}, in, exec)
	got, _ = os.ReadFile(filepath.Join(ws, "out.md"))
	if string(got) != "final draft text" {
		t.Fatalf("/write declined overwrite changed file to %q", string(got))
	}
	handleCommand("/write out.md", &sess, &sessPath, &model, &budget, dataDir, api{}, in, exec)
	got, _ = os.ReadFile(filepath.Join(ws, "out.md"))
	if string(got) != "updated draft" {
		t.Fatalf("/write accepted overwrite = %q", string(got))
	}

	// /ls works without error.
	listing, err := exec.ListDir("")
	if err != nil || !strings.Contains(listing, "hello.txt") || !strings.Contains(listing, "out.md") {
		t.Fatalf("ListDir = %q, %v", listing, err)
	}
}

// ---------------------------------------------------------------------------
// Front-matter tools & root parsing + default workspace root
// ---------------------------------------------------------------------------

func TestFrontMatterToolsAndRoot(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "coder.md")
	content := "---\nname: coder\nmodel: qwen3:8b\ntools: read, write, bogus, READ\nroot: ~/myrepo\n---\nYou review code.\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := loadPersona(path)
	if err != nil {
		t.Fatalf("loadPersona: %v", err)
	}
	if len(p.Tools) != 2 || p.Tools[0] != "read" || p.Tools[1] != "write" {
		t.Errorf("p.Tools = %v, want [read write]", p.Tools)
	}
	if p.Root != "~/myrepo" {
		t.Errorf("p.Root = %q, want ~/myrepo", p.Root)
	}

	// Default root when root: omitted creates 0700 workspace dir under dataRoot.
	dataRoot := t.TempDir()
	wsDir, isDef, err := resolveWorkspaceRoot("", dataRoot, "coder")
	if err != nil || !isDef {
		t.Fatalf("resolveWorkspaceRoot default = %q, %v, %v", wsDir, isDef, err)
	}
	r, err := openSandboxRoot(wsDir, isDef)
	if err != nil {
		t.Fatalf("openSandboxRoot default: %v", err)
	}
	r.Close()
	fi, err := os.Stat(wsDir)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o700 {
		t.Errorf("default workspace perm = %o, want 0700", fi.Mode().Perm())
	}

	// No tools key -> toolDefsForGroups returns nil -> "tools" omitted from request JSON.
	if defs := toolDefsForGroups(nil); defs != nil {
		t.Errorf("expected nil tool defs, got %v", defs)
	}
	rd, err := buildRequestWithTools("m", []Message{{Role: "user", Content: "hi"}}, true, api{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.NewDecoder(rd).Decode(&raw); err != nil {
		t.Fatal(err)
	}
	if _, present := raw["tools"]; present {
		t.Error("tools field should be omitted when no tools enabled")
	}
}

// ---------------------------------------------------------------------------
// Tool loop with httptest fake Ollama server (streamed NDJSON)
// ---------------------------------------------------------------------------

func TestToolLoopStreamedNDJSON(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "note.txt"), []byte("the secret number is 42"), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls int32
	var sawToolResult bool
	var sawToolsSchema bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		if len(req.Tools) > 0 {
			sawToolsSchema = true
		}
		n := atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "application/x-ndjson")
		if n == 1 {
			// Stream a tool_call chunk followed by done:true, matching real Ollama NDJSON.
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"index":0,"name":"read_file","arguments":{"path":"note.txt"}}}]},"done":false}`)
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":""},"done":true}`)
			return
		}
		// Second request must carry the role:"tool" message with tool_name and file contents.
		for _, m := range req.Messages {
			if m.Role == "tool" && m.ToolName == "read_file" && strings.Contains(m.Content, "42") {
				sawToolResult = true
			}
		}
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"The number "},"done":false}`)
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"is 42."},"done":true}`)
	}))
	defer srv.Close()

	sessPath := filepath.Join(t.TempDir(), "sessions", "2026-12-28-120000.json")
	sess := &Session{Persona: "reader", Model: "qwen3:8b", System: "sys"}
	exec, _ := newTestExecutor(t, ws, []string{"read"})
	var out bytes.Buffer

	err := runTurn(context.Background(), sess, sessPath, "qwen3:8b", 16000, false,
		newTestAPI(srv), toolDefsForGroups([]string{"read"}), exec, "reader", "what is in note.txt?", &out)
	if err != nil {
		t.Fatalf("runTurn: %v", err)
	}
	if !sawToolsSchema {
		t.Error("server did not receive tools schema")
	}
	if !sawToolResult {
		t.Error("server did not receive role:tool result with tool_name=read_file")
	}
	if !strings.Contains(out.String(), "[tool] reading note.txt") {
		t.Errorf("missing tool status line in output: %q", out.String())
	}
	if !strings.Contains(out.String(), "The number is 42.") {
		t.Errorf("missing final reply in output: %q", out.String())
	}
	// Persistence round trip: reload session and verify tool_calls + tool message preserved.
	reloaded, err := LoadSession(sessPath)
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	if len(reloaded.Messages) != 4 {
		t.Fatalf("reloaded messages len = %d, want 4: %+v", len(reloaded.Messages), reloaded.Messages)
	}
	if len(reloaded.Messages[1].ToolCalls) != 1 || reloaded.Messages[1].ToolCalls[0].Function.Name != "read_file" {
		t.Errorf("reloaded tool_calls lost: %+v", reloaded.Messages[1])
	}
	if reloaded.Messages[2].Role != "tool" || reloaded.Messages[2].ToolName != "read_file" {
		t.Errorf("reloaded tool result lost: %+v", reloaded.Messages[2])
	}
	if reloaded.Messages[3].Content != "The number is 42." {
		t.Errorf("reloaded final assistant message = %q", reloaded.Messages[3].Content)
	}
}

func TestToolLoopRoundCap(t *testing.T) {
	ws := t.TempDir()
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"list_dir","arguments":{}}}]},"done":true}`)
	}))
	defer srv.Close()

	sessPath := filepath.Join(t.TempDir(), "sessions", "cap.json")
	sess := &Session{Persona: "looper", Model: "qwen3:8b", System: "sys"}
	exec, _ := newTestExecutor(t, ws, []string{"read"})
	var out bytes.Buffer

	err := runTurn(context.Background(), sess, sessPath, "qwen3:8b", 16000, false,
		newTestAPI(srv), toolDefsForGroups([]string{"read"}), exec, "looper", "loop forever", &out)
	if err != nil {
		t.Fatalf("runTurn round cap should finish cleanly, got err: %v", err)
	}
	if int(calls) != maxToolRounds+1 {
		t.Errorf("server calls = %d, want %d (maxToolRounds+1)", calls, maxToolRounds+1)
	}
	if !strings.Contains(out.String(), "tool call limit") {
		t.Errorf("expected tool limit warning in output: %q", out.String())
	}
	last := sess.Messages[len(sess.Messages)-1]
	if last.Role != "assistant" || !strings.Contains(last.Content, "maximum") {
		t.Errorf("expected final assistant stop note, got %+v", last)
	}
}

func TestToolLoopMalformedAndUnauthorizedCalls(t *testing.T) {
	ws := t.TempDir()
	exec, _ := newTestExecutor(t, ws, []string{"read"}) // write NOT enabled

	// 1. Unknown tool.
	res := exec.Execute(ToolCall{Function: ToolCallFunction{Name: "delete_everything", Arguments: json.RawMessage("{}")}})
	if !strings.HasPrefix(res, "error:") {
		t.Errorf("unknown tool = %q, want error:", res)
	}

	// 2. Disabled tool (write_file with only read enabled).
	res = exec.Execute(ToolCall{Function: ToolCallFunction{Name: "write_file", Arguments: json.RawMessage(`{"path":"a.txt","content":"x"}`)}})
	if !strings.Contains(res, "not enabled") {
		t.Errorf("disabled tool = %q, want not enabled", res)
	}

	// 3. Malformed JSON arguments (wrong type for path).
	res = exec.Execute(ToolCall{Function: ToolCallFunction{Name: "read_file", Arguments: json.RawMessage(`{"path":123}`)}})
	if !strings.Contains(res, "invalid arguments") {
		t.Errorf("bad args = %q, want invalid arguments", res)
	}

	// 4. String-encoded JSON arguments (some models double-encode) still work.
	if err := os.WriteFile(filepath.Join(ws, "a.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	res = exec.Execute(ToolCall{Function: ToolCallFunction{Name: "read_file", Arguments: json.RawMessage(`"{\"path\":\"a.txt\"}"`)}})
	if res != "ok" {
		t.Errorf("string-encoded args = %q, want ok", res)
	}
}

func TestToolLoopCancelRollsBackTurn(t *testing.T) {
	ws := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())

	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&calls, 1)
		if n == 1 {
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"list_dir","arguments":{}}}]},"done":true}`)
			// Cancel context before round 2 starts.
			cancel()
			return
		}
		fmt.Fprintln(w, `{"message":{"role":"assistant","content":"should not arrive"},"done":true}`)
	}))
	defer srv.Close()

	sessPath := filepath.Join(t.TempDir(), "sessions", "cancel.json")
	sess := &Session{
		Persona: "p", Model: "m", System: "sys",
		Messages: []Message{
			{Role: "user", Content: "earlier"},
			{Role: "assistant", Content: "earlier reply"},
		},
	}
	exec, _ := newTestExecutor(t, ws, []string{"read"})
	var out bytes.Buffer

	err := runTurn(ctx, sess, sessPath, "m", 16000, false,
		newTestAPI(srv), toolDefsForGroups([]string{"read"}), exec, "p", "do work", &out)
	if err == nil {
		t.Fatal("expected cancellation error")
	}
	if len(sess.Messages) != 2 {
		t.Fatalf("incomplete tool turn was not rolled back: %+v", sess.Messages)
	}
}

// ---------------------------------------------------------------------------
// Trimming, archiving, summaries, and backward compatibility
// ---------------------------------------------------------------------------

func TestTrimNeverOrphansToolResultsOrEvictsLatestToolExchange(t *testing.T) {
	tc := []ToolCall{{Type: "function", Function: ToolCallFunction{Name: "read_file", Arguments: json.RawMessage(`{"path":"a.go"}`)}}}
	s := &Session{
		System: "sys",
		Messages: []Message{
			// Exchange 1 (with tool call + tool result)
			{Role: "user", Content: strings.Repeat("u1 ", 80)},
			{Role: "assistant", Content: "", ToolCalls: tc},
			{Role: "tool", ToolName: "read_file", Content: strings.Repeat("filedata ", 80)},
			{Role: "assistant", Content: strings.Repeat("a1 ", 80)},
			// Exchange 2 (latest, also with tool call + tool result)
			{Role: "user", Content: strings.Repeat("u2 ", 80)},
			{Role: "assistant", Content: "", ToolCalls: tc},
			{Role: "tool", ToolName: "read_file", Content: strings.Repeat("moredata ", 80)},
			{Role: "assistant", Content: strings.Repeat("a2 ", 80)},
		},
	}

	// Tiny budget forces eviction of Exchange 1, but must keep all 4 messages of Exchange 2 intact.
	evicted := s.trim(50)
	if len(evicted) != 4 {
		t.Fatalf("evicted len = %d, want 4 (entire exchange 1)", len(evicted))
	}
	if len(s.Messages) != 4 {
		t.Fatalf("remaining len = %d, want 4 (entire exchange 2)", len(s.Messages))
	}
	if s.Messages[0].Role != "user" {
		t.Errorf("remaining starts with role %q, want user (orphaned tool result!)", s.Messages[0].Role)
	}
	// Archiving the evicted exchange preserves tool_calls and tool_name.
	archPath := filepath.Join(t.TempDir(), "arch.jsonl")
	if err := appendArchive(archPath, evicted, 0); err != nil {
		t.Fatalf("appendArchive: %v", err)
	}
	lines := readArchiveLines(archPath)
	if len(lines) != 4 {
		t.Fatalf("readArchiveLines = %d, want 4", len(lines))
	}
	if len(lines[1].ToolCalls) != 1 || lines[2].ToolName != "read_file" {
		t.Errorf("archive lost tool metadata: %+v", lines)
	}
	// Summary formatting condenses large tool results to compact one-liners.
	formatted := formatMessageForSummary(lines[2].toMessage())
	if strings.Contains(formatted, "\n") || len(formatted) > 220 {
		t.Errorf("formatMessageForSummary not compact: %q", formatted)
	}
}

func TestOldSessionFilesStillLoad(t *testing.T) {
	// v1.1/v1.2 session JSON without tool_calls or tool_name.
	raw := `{
  "persona": "marcus",
  "model": "qwen3:8b",
  "system": "Be stoic.",
  "messages": [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"}
  ]
}`
	p := filepath.Join(t.TempDir(), "legacy.json")
	if err := os.WriteFile(p, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	s, err := LoadSession(p)
	if err != nil {
		t.Fatalf("LoadSession legacy: %v", err)
	}
	if s.Persona != "marcus" || len(s.Messages) != 2 || s.turnCount() != 1 {
		t.Fatalf("unexpected legacy session: %+v", s)
	}
}
