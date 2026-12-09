package main

import (
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// prompt.go: token estimation and packing
// ---------------------------------------------------------------------------

func TestEstimateTokens(t *testing.T) {
	// ~4 chars per token, minimum 1
	if got := estimateTokens(""); got != 1 {
		t.Errorf("estimateTokens(\"\") = %d, want 1", got)
	}
	if got := estimateTokens("abcd"); got != 2 {
		t.Errorf("estimateTokens(\"abcd\") = %d, want 2", got)
	}
	if got := estimateTokens(strings.Repeat("a", 400)); got != 101 {
		t.Errorf("estimateTokens(400 chars) = %d, want 101", got)
	}
}

func TestPackChunksRespectsBudget(t *testing.T) {
	// Each message ~250 tokens (1000 chars), budget 2000 -> ~7 msgs/chunk.
	msgs := make([]Message, 0, 20)
	for i := 0; i < 20; i++ {
		msgs = append(msgs, Message{Role: "user", Content: strings.Repeat("w", 1000)})
	}
	chunks := packChunks(msgs)
	if len(chunks) == 0 {
		t.Fatal("packChunks returned no chunks for 20 messages")
	}
	for i, ch := range chunks {
		cost := 0
		for _, m := range ch {
			cost += estimateTokens(m.Content) + 4
		}
		if len(ch) > 1 && cost > rebuildChunkBudget {
			t.Errorf("chunk %d cost %d exceeds budget %d", i, cost, rebuildChunkBudget)
		}
	}
	total := 0
	for _, ch := range chunks {
		total += len(ch)
	}
	if total != 20 {
		t.Errorf("chunked %d messages total, want 20", total)
	}
}

func TestPackChunksPreservesOrder(t *testing.T) {
	msgs := []Message{
		{Role: "user", Content: "1"},
		{Role: "assistant", Content: "2"},
		{Role: "user", Content: strings.Repeat("x", 9000)}, // oversized: own chunk
		{Role: "assistant", Content: "4"},
	}
	chunks := packChunks(msgs)
	flat := make([]string, 0, len(msgs))
	for _, ch := range chunks {
		for _, m := range ch {
			flat = append(flat, m.Content)
		}
	}
	want := []string{"1", "2", strings.Repeat("x", 9000), "4"}
	for i := range want {
		if flat[i] != want[i] {
			t.Errorf("order broken at %d: got %.20q want %.20q", i, flat[i], want[i])
		}
	}
	if len(chunks) < 2 {
		t.Errorf("oversized message should have split chunks, got %d", len(chunks))
	}
}

func TestPackChunksEmpty(t *testing.T) {
	if got := packChunks(nil); len(got) != 0 {
		t.Errorf("packChunks(nil) = %v, want empty", got)
	}
}

// ---------------------------------------------------------------------------
// prompt.go: trim eviction policy
// ---------------------------------------------------------------------------

func TestTrimEvictsOldestPairs(t *testing.T) {
	s := &Session{
		System:   "sys",
		Messages: make([]Message, 0, 8),
	}
	for i := 0; i < 4; i++ {
		s.Messages = append(s.Messages, Message{Role: "user", Content: strings.Repeat("a", 400)})
		s.Messages = append(s.Messages, Message{Role: "assistant", Content: strings.Repeat("b", 400)})
	}
	// Budget forces eviction of the oldest pair(s).
	evicted := s.trim(100)
	if len(s.Messages)%2 != 0 {
		t.Fatalf("trim left unpaired messages: %d", len(s.Messages))
	}
	if len(evicted) == 0 {
		t.Fatal("trim evicted nothing despite tiny budget")
	}
	// Evicted must be a prefix of the ORIGINAL order, oldest first:
	// alternating a/b contents by construction.
	for i, m := range evicted {
		want := "aaaa"
		if i%2 == 1 {
			want = "bbbb"
		}
		if !strings.HasPrefix(m.Content, want[:4]) {
			t.Errorf("evicted order broken at %d: got %.4q", i, m.Content)
		}
	}
	if s.Evicted != len(evicted) {
		t.Errorf("Evicted counter = %d, want %d", s.Evicted, len(evicted))
	}
}

func TestTrimAssistantLeadingEdge(t *testing.T) {
	// A session beginning with an assistant message (hand-edited file) must
	// evict it alone, not create an orphan user turn.
	s := &Session{
		System: "sys",
		Messages: []Message{
			{Role: "assistant", Content: strings.Repeat("x", 2000)},
			{Role: "user", Content: strings.Repeat("y", 2000)},
			{Role: "assistant", Content: strings.Repeat("z", 2000)},
		},
	}
	// Budget fits the final user/assistant pair (~1030 tokens) but not
	// the leading assistant message, so exactly it gets evicted.
	evicted := s.trim(1200)
	if len(evicted) == 0 || evicted[0].Role != "assistant" {
		t.Fatalf("trim should evict the leading assistant message first, got %v", evicted)
	}
	if len(s.Messages) != 2 || s.Messages[0].Role != "user" {
		t.Errorf("trim left malformed history: %v", s.Messages)
	}
}

func TestTrimUnderBudgetNoop(t *testing.T) {
	s := &Session{
		System:   "sys",
		Messages: []Message{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "yo"}},
	}
	evicted := s.trim(16000)
	if len(evicted) != 0 || len(s.Messages) != 2 || s.Evicted != 0 {
		t.Errorf("trim under budget should be a no-op, evicted=%v evictedCount=%d", evicted, s.Evicted)
	}
}

func TestBuildPromptOrder(t *testing.T) {
	s := &Session{
		System:  "sysprompt",
		Summary: "rolled summary",
		Inject:  []Message{{Role: "system", Content: "recalled excerpt"}},
		Messages: []Message{
			{Role: "user", Content: "u1"},
			{Role: "assistant", Content: "a1"},
		},
	}
	p := s.buildPrompt()
	if len(p) != 5 {
		t.Fatalf("buildPrompt produced %d messages, want 5", len(p))
	}
	if p[0].Content != "sysprompt" || p[0].Role != "system" {
		t.Errorf("first message should be the system prompt, got %v", p[0])
	}
	if p[1].Content != "recalled excerpt" {
		t.Errorf("inject should follow system prompt, got %q", p[1].Content)
	}
	if p[2].Content != "Summary of earlier parts of this conversation:\nrolled summary" {
		t.Errorf("summary block malformed: %q", p[2].Content)
	}
	if p[3].Content != "u1" || p[4].Content != "a1" {
		t.Errorf("history tail wrong: %v %v", p[3].Content, p[4].Content)
	}
}
