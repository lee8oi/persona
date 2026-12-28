package main

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------------------
// ollama.go: HTTP behaviors, pinned against httptest.Server fakes
// ---------------------------------------------------------------------------

func newTestAPI(srv *httptest.Server) api {
	return api{
		Endpoint:   srv.URL,
		NumCtx:     4096,
		HTTPClient: newHTTPClient(),
	}
}

// ndjsonHandler serves streaming replies: tokens in sequence, then done.
func ndjsonHandler(tokens []string, hang bool, done bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if hang {
			// Wedged server: hold the connection open without writing
			// headers. Bounded sleep just past the client's test
			// deadline (300ms) so the wedge simulates without slowing
			// the suite or blocking server shutdown.
			time.Sleep(600 * time.Millisecond)
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for _, tok := range tokens {
			json.NewEncoder(w).Encode(map[string]any{
				"message": map[string]any{"role": "assistant", "content": tok},
				"done":    false,
			})
			if flusher != nil {
				flusher.Flush()
			}
		}
		if done {
			json.NewEncoder(w).Encode(map[string]any{
				"message": map[string]any{"role": "assistant", "content": ""},
				"done":    true,
			})
			if flusher != nil {
				flusher.Flush()
			}
		}
	}
}

func TestStreamChatHappyPath(t *testing.T) {
	srv := httptest.NewServer(ndjsonHandler([]string{"hello", " world"}, false, true))
	defer srv.Close()
	got, err := streamChat(context.Background(), newTestAPI(srv), "qwen3:8b", []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatalf("streamChat: %v", err)
	}
	if got != "hello world" {
		t.Errorf("streamChat = %q, want %q", got, "hello world")
	}
}

func TestStreamChatCutWithoutDoneFails(t *testing.T) {
	// Regression guard for 224c5b4: clean EOF without a done chunk must
	// return an error, not the partial text as success.
	srv := httptest.NewServer(ndjsonHandler([]string{"partial"}, false, false))
	defer srv.Close()
	got, err := streamChat(context.Background(), newTestAPI(srv), "qwen3:8b", []Message{{Role: "user", Content: "hi"}})
	if err == nil {
		t.Fatalf("cut stream returned success with %q", got)
	}
	if got != "partial" {
		t.Errorf("partial text should accompany the error, got %q", got)
	}
}

func TestStreamChatServerErrorChunk(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"error": "model not found"})
	}))
	defer srv.Close()
	_, err := streamChat(context.Background(), newTestAPI(srv), "qwen3:8b", nil)
	if err == nil || !strings.Contains(err.Error(), "model not found") {
		t.Errorf("error chunk must propagate, got %v", err)
	}
}

func TestStreamChatHungHeadersTimesOut(t *testing.T) {
	// Wedged server: connection accepted, headers never arrive. The
	// ResponseHeaderTimeout tier must bound this (30s in production).
	srv := httptest.NewServer(ndjsonHandler(nil, true, false))
	defer srv.Close()
	a := newTestAPI(srv)
	// Tighten the deadline for the test run only: a custom transport with
	// a short header timeout on a private client.
	shortClient := &http.Client{
		Transport: &http.Transport{
			DialContext:           (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
			ResponseHeaderTimeout: 300 * time.Millisecond,
		},
	}
	a.HTTPClient = shortClient
	start := time.Now()
	_, err := streamChat(context.Background(), a, "qwen3:8b", nil)
	if err == nil {
		t.Fatal("hung server must produce an error")
	}
	if time.Since(start) > 5*time.Second {
		t.Errorf("hung headers took %v, want a bounded abort", time.Since(start))
	}
}

func TestCompleteDeadline(t *testing.T) {
	// complete() carries a 10-minute production deadline; a wedged server
	// must still fail via the transport's header timeout in reasonable time.
	srv := httptest.NewServer(ndjsonHandler(nil, true, false))
	defer srv.Close()
	a := newTestAPI(srv)
	a.HTTPClient = &http.Client{
		Transport: &http.Transport{
			DialContext:           (&net.Dialer{Timeout: 5 * time.Second}).DialContext,
			ResponseHeaderTimeout: 300 * time.Millisecond,
		},
	}
	start := time.Now()
	_, err := complete(a, "qwen3:8b", nil)
	if err == nil {
		t.Fatal("wedged complete() must error")
	}
	if time.Since(start) > 5*time.Second {
		t.Errorf("wedged complete() took %v", time.Since(start))
	}
}

func TestCompleteNonStreaming(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify the request shape complete() sends.
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("request decode: %v", err)
		}
		if req.Stream {
			t.Error("complete must send stream:false")
		}
		if len(req.Messages) != 2 || req.Messages[0].Role != "system" {
			t.Errorf("complete request shape wrong: %+v", req.Messages)
		}
		json.NewEncoder(w).Encode(map[string]any{
			"message": map[string]any{"role": "assistant", "content": "SUMMARY"},
			"done":    true,
		})
	}))
	defer srv.Close()
	got, err := complete(newTestAPI(srv), "qwen3:8b", []Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "u"},
	})
	if err != nil || got != "SUMMARY" {
		t.Errorf("complete = %q, %v", got, err)
	}
}

func TestSummarizeFailureKeepsPrev(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()
	got := summarize(newTestAPI(srv), "qwen3:8b", []Message{{Role: "user", Content: "x"}}, "PREVIOUS")
	if got != "PREVIOUS" {
		t.Errorf("summarize failure must keep previous summary, got %q", got)
	}
}

// ---------------------------------------------------------------------------
// session.go: rebuildSummary end-to-end against a scripted fake
// ---------------------------------------------------------------------------

func TestRebuildSummaryRollforward(t *testing.T) {
	var mu sync.Mutex
	nsCalls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req chatRequest
		json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		nsCalls++
		n := nsCalls
		mu.Unlock()
		if req.Stream {
			json.NewEncoder(w).Encode(map[string]any{
				"message": map[string]any{"role": "assistant", "content": "reply"},
				"done":    true,
			})
			return
		}
		// Capture the "Previous summary" state the rebuild feeds forward.
		user := req.Messages[1].Content
		if n == 1 && !strings.HasPrefix(user, "Conversation excerpt:") {
			t.Errorf("first chunk must have no previous summary, got %.40q", user)
		}
		if n > 1 && !strings.Contains(user, "SUMMARY "+string(rune('A'+n-2))) {
			t.Errorf("chunk %d missing rollforward of previous summary", n)
		}
		json.NewEncoder(w).Encode(map[string]any{
			"message": map[string]any{"role": "assistant", "content": "SUMMARY " + string(rune('A'+n-1))},
			"done":    true,
		})
	}))
	defer srv.Close()

	dir := t.TempDir()
	archPath := filepath.Join(dir, "a.jsonl")
	var sb strings.Builder
	for i := 0; i < 6; i++ {
		// ~2900-char messages force multiple chunks under rebuildChunkBudget.
		sb.WriteString(`{"time":"t","role":"user","content":"`)
		sb.WriteString(strings.Repeat("turn detail ", 240))
		sb.WriteString("\"}\n")
	}
	if err := os.WriteFile(archPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	got, err := rebuildSummary(newTestAPI(srv), "qwen3:8b", archPath)
	if err != nil {
		t.Fatalf("rebuildSummary: %v", err)
	}
	if nsCalls < 2 {
		t.Errorf("expected multiple chunks, got %d calls", nsCalls)
	}
	if !strings.Contains(got, "SUMMARY") {
		t.Errorf("final summary wrong: %q", got)
	}
}

func TestRebuildSummaryFailureKeepsOld(t *testing.T) {
	var mu sync.Mutex
	nsCalls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		nsCalls++
		n := nsCalls
		mu.Unlock()
		if n == 2 {
			w.WriteHeader(http.StatusInternalServerError) // fail the second chunk
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"message": map[string]any{"role": "assistant", "content": "PARTIAL"},
			"done":    true,
		})
	}))
	defer srv.Close()

	dir := t.TempDir()
	archPath := filepath.Join(dir, "a.jsonl")
	var sb strings.Builder
	for i := 0; i < 6; i++ {
		sb.WriteString(`{"time":"t","role":"user","content":"`)
		sb.WriteString(strings.Repeat("turn detail ", 240))
		sb.WriteString("\"}\n")
	}
	os.WriteFile(archPath, []byte(sb.String()), 0o644)

	_, err := rebuildSummary(newTestAPI(srv), "qwen3:8b", archPath)
	if err == nil {
		t.Fatal("second-chunk failure must abort the rebuild")
	}
	if !strings.Contains(err.Error(), "chunk 2/") {
		t.Errorf("error must name the failing chunk, got %v", err)
	}
}

func TestRebuildSummaryEmptyArchive(t *testing.T) {
	dir := t.TempDir()
	if _, err := rebuildSummary(api{HTTPClient: newHTTPClient()}, "m", filepath.Join(dir, "none.jsonl")); err == nil {
		t.Fatal("empty archive must error")
	}
}
