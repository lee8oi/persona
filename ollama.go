package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"time"
)

// ---------------------------------------------------------------------------
// Ollama API client
// ---------------------------------------------------------------------------

// api carries the per-run connection settings threaded through API calls.
type api struct {
	Endpoint    string
	NumCtx      int
	Temperature float64
	HTTPClient  *http.Client
}

// Timeout budgets. CPU prefill of a long prompt on qwen3:8b can take a few
// minutes, and replies stream for as long as the model keeps generating, so:
//
//   - the dial deadline is short: connection to a healthy local server
//     is near-instant, so a slow dial is a wedge.
//   - the response-header deadline must absorb model load plus FULL CPU
//     prefill: Ollama's streaming responses send headers only when the
//     first token is ready, so the pre-header window includes the whole
//     prefill of the entire assembled prompt. The original 30s assumed
//     "headers arrive near-instantly", which held for test harnesses but
//     not for real resumed sessions (soak incident: two-month session,
//     first send deterministically timed out; retry did too, since trim
//     only bounds the prompt AFTER a successful reply). Aligned with
//     completeCallLimit, the ceiling for the phases that must absorb
//     full prefill.
//   - streaming bodies have no overall deadline: a healthy reply may run
//     arbitrarily long; only the pre-connection and prefill phases are
//     bounded.
const (
	dialTimeout         = 10 * time.Second
	responseHeaderLimit = completeCallLimit
	completeCallLimit   = 10 * time.Minute
)

// newHTTPClient builds the shared client with the timeout profile above.
func newHTTPClient() *http.Client {
	return &http.Client{
		Timeout: 0, // no overall cap: streaming replies may run long
		Transport: &http.Transport{
			DialContext:           (&net.Dialer{Timeout: dialTimeout}).DialContext,
			ResponseHeaderTimeout: responseHeaderLimit,
			MaxIdleConns:          2,
			MaxIdleConnsPerHost:   2,
		},
	}
}

// chatRequest mirrors Ollama's /api/chat payload.
type chatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   bool      `json:"stream"`
	Options  reqOpts   `json:"options,omitempty"`
}

// reqOpts carries optional inference overrides; zero values are omitted from
// the payload, deferring to the model's saved defaults.
type reqOpts struct {
	NumCtx      int     `json:"num_ctx,omitempty"`
	Temperature float64 `json:"temperature,omitempty"`
}

// chatChunk is one line of a streamed response, or the whole non-streamed body.
type chatChunk struct {
	Message Message `json:"message"`
	Done    bool    `json:"done"`
	Error   string  `json:"error,omitempty"`
}

// buildRequest marshals the payload shared by streaming and complete calls.
func buildRequest(model string, msgs []Message, stream bool, a api) (io.Reader, error) {
	req := chatRequest{
		Model:    model,
		Messages: msgs,
		Stream:   stream,
		Options:  reqOpts{NumCtx: a.NumCtx, Temperature: a.Temperature},
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	return bytes.NewReader(data), nil
}

// streamChat POSTs with Stream:true and prints tokens as they arrive,
// returning the full accumulated reply for history storage. The server-side
// KV cache prefix is reused between calls while the model stays loaded,
// keeping incremental prefill cheap.
func streamChat(a api, model string, msgs []Message) (string, error) {
	body, err := buildRequest(model, msgs, true, a)
	if err != nil {
		return "", err
	}
	spin := startSpinner("[" + model + "] thinking")
	resp, err := a.HTTPClient.Post(a.Endpoint, "application/json", body)
	if err != nil {
		spin.Stop()
		return "", err
	}
	defer resp.Body.Close()
	defer spin.Stop()

	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var full strings.Builder
	done := false
	for sc.Scan() {
		var c chatChunk
		if json.Unmarshal(sc.Bytes(), &c) != nil {
			continue // tolerate malformed lines rather than die mid-reply
		}
		if c.Error != "" {
			return full.String(), fmt.Errorf("ollama: %s", c.Error)
		}
		if c.Message.Content != "" {
			spin.Stop() // first visible token: clear indicator before printing
		}
		fmt.Print(c.Message.Content)
		full.WriteString(c.Message.Content)
		if c.Done {
			done = true
			break
		}
	}
	if err := sc.Err(); err != nil {
		return full.String(), err
	}
	// Clean EOF without a done chunk means the stream was cut mid-reply —
	// typically the server died. Treat as failure so the caller rolls the
	// user turn back instead of committing a truncated (possibly empty)
	// assistant message to the session.
	if !done {
		return full.String(), fmt.Errorf("ollama: stream ended without completion")
	}
	return full.String(), nil
}

// complete performs a non-streaming call, used for compaction summarization.
// The overall deadline absorbs slow CPU prefill and full-body generation;
// per-call cancellation contexts can tighten it from call sites later.
func complete(a api, model string, msgs []Message) (string, error) {
	body, err := buildRequest(model, msgs, false, a)
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), completeCallLimit)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.Endpoint, body)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	var out chatChunk
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	if out.Error != "" {
		return "", fmt.Errorf("ollama: %s", out.Error)
	}
	return out.Message.Content, nil
}

// summarize merges evicted turns into the existing rolling summary so the
// persona retains early dialogue without paying verbatim-token cost. On
// failure it returns the previous summary unchanged (never data loss).

// archivistSysPrompt is the single shared system prompt for all summary
// generation: incremental compaction (summarize) and /rebuild-summary
// chunk roll-forward (summarizeChunk) must stay in lockstep.
const archivistSysPrompt = "You are a conversation archivist. Merge the conversation excerpt into the previous summary, if any. Preserve personal facts, decisions, names, commitments, and unresolved questions. Write in third person, at most ~400 words. Output only the summary."

func summarize(a api, model string, evicted []Message, prev string) string {
	const sys = archivistSysPrompt

	var b strings.Builder
	if prev != "" {
		b.WriteString("Previous summary:\n")
		b.WriteString(prev)
		b.WriteString("\n\n")
	}
	b.WriteString("Conversation excerpt:\n")
	for _, m := range evicted {
		fmt.Fprintf(&b, "%s: %s\n", m.Role, m.Content)
	}
	b.WriteString("\nUpdated summary:")

	text, err := complete(a, model, []Message{
		{Role: "system", Content: sys},
		{Role: "user", Content: b.String()},
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "\n[warn] compaction failed: %v (keeping previous summary)\n", err)
		return prev
	}
	return text
}
