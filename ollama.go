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
	Tools    []ToolDef `json:"tools,omitempty"`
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
	return buildRequestWithTools(model, msgs, stream, a, nil)
}

// buildRequestWithTools marshals a /api/chat payload with optional tool schemas.
func buildRequestWithTools(model string, msgs []Message, stream bool, a api, tools []ToolDef) (io.Reader, error) {
	req := chatRequest{
		Model:    model,
		Messages: msgs,
		Stream:   stream,
		Options:  reqOpts{NumCtx: a.NumCtx, Temperature: a.Temperature},
		Tools:    tools,
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	return bytes.NewReader(data), nil
}

// streamIdleTimeout bounds silence after streaming has started. A healthy
// reply keeps producing tokens; a stall this long means the server wedged.
const streamIdleTimeout = 3 * time.Minute

// streamChat POSTs with Stream:true and prints tokens as they arrive,
// returning the full accumulated reply for history storage. The server-side
// KV cache prefix is reused between calls while the model stays loaded,
// keeping incremental prefill cheap.
//
// ctx cancels the request (Ctrl-C during generation). A non-200 status or a
// malformed stream line is an error, so a partial reply is not saved as
// complete.
func streamChat(ctx context.Context, a api, model string, msgs []Message) (string, error) {
	msg, err := streamChatWithTools(ctx, a, model, msgs, nil, os.Stdout)
	return msg.Content, err
}

// streamChatWithTools streams a /api/chat response with optional tool schemas,
// writing visible text tokens to out and collecting any tool_calls emitted
// across chunks (both streaming NDJSON and single-chunk responses).
func streamChatWithTools(ctx context.Context, a api, model string, msgs []Message, tools []ToolDef, out io.Writer) (Message, error) {
	if out == nil {
		out = os.Stdout
	}
	body, err := buildRequestWithTools(model, msgs, true, a, tools)
	if err != nil {
		return Message{}, err
	}
	spin := startSpinner("[" + model + "] thinking")
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, a.Endpoint, body)
	if err != nil {
		spin.Stop()
		return Message{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := a.HTTPClient.Do(req)
	if err != nil {
		spin.Stop()
		return Message{}, err
	}
	defer resp.Body.Close()
	defer spin.Stop()

	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return Message{}, fmt.Errorf("ollama: HTTP %s: %s", resp.Status, strings.TrimSpace(string(msg)))
	}

	idle := time.AfterFunc(streamIdleTimeout, func() { resp.Body.Close() })
	defer idle.Stop()

	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)

	var full strings.Builder
	var toolCalls []ToolCall
	done := false
	for sc.Scan() {
		idle.Reset(streamIdleTimeout)
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var c chatChunk
		if err := json.Unmarshal(line, &c); err != nil {
			return Message{Role: "assistant", Content: full.String(), ToolCalls: toolCalls}, fmt.Errorf("ollama: malformed stream line: %w", err)
		}
		if c.Error != "" {
			return Message{Role: "assistant", Content: full.String(), ToolCalls: toolCalls}, fmt.Errorf("ollama: %s", c.Error)
		}
		if c.Message.Content != "" || len(c.Message.ToolCalls) > 0 {
			spin.Stop() // first visible token or tool call: clear indicator
		}
		if c.Message.Content != "" {
			fmt.Fprint(out, c.Message.Content)
			full.WriteString(c.Message.Content)
		}
		if len(c.Message.ToolCalls) > 0 {
			toolCalls = append(toolCalls, c.Message.ToolCalls...)
		}
		if c.Done {
			done = true
			break
		}
	}
	msg := Message{Role: "assistant", Content: full.String(), ToolCalls: toolCalls}
	if err := sc.Err(); err != nil {
		if ctx.Err() != nil {
			return msg, fmt.Errorf("generation cancelled")
		}
		return msg, err
	}
	if ctx.Err() != nil {
		return msg, fmt.Errorf("generation cancelled")
	}
	// Clean EOF without a done chunk means the stream was cut mid-reply —
	// typically the server died. Treat as failure so the caller rolls the
	// user turn back instead of committing a truncated (possibly empty)
	// assistant message to the session.
	if !done {
		return msg, fmt.Errorf("ollama: stream ended without completion")
	}
	return msg, nil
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
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return "", fmt.Errorf("ollama: HTTP %s: %s", resp.Status, strings.TrimSpace(string(msg)))
	}

	var out chatChunk
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	if out.Error != "" {
		return "", fmt.Errorf("ollama: %s", out.Error)
	}
	if !out.Done {
		return "", fmt.Errorf("ollama: response ended without completion")
	}
	if strings.TrimSpace(out.Message.Content) == "" {
		return "", fmt.Errorf("ollama: empty completion")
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

// summarizeMessages merges msgs into prev, chunked with packChunks so a
// large eviction does not become one oversized request. All-or-nothing:
// any chunk failure returns the error and the caller keeps prev.
func summarizeMessages(a api, model string, msgs []Message, prev string) (string, error) {
	summary := prev
	for i, ch := range packChunks(msgs) {
		next, err := summarizeChunk(a, model, ch, summary)
		if err != nil {
			return prev, fmt.Errorf("chunk %d: %w", i+1, err)
		}
		summary = next
	}
	return summary, nil
}

// summarize merges evicted turns into the existing rolling summary. On
// failure it returns the previous summary unchanged (never data loss).
func summarize(a api, model string, evicted []Message, prev string) string {
	next, err := summarizeMessages(a, model, evicted, prev)
	if err != nil {
		fmt.Fprintf(os.Stderr, "\n[warn] compaction failed: %v (keeping previous summary)\n", err)
		return prev
	}
	return next
}
