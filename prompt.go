package main

import "unicode/utf8"

// ---------------------------------------------------------------------------
// Prompt assembly and token budgeting
// ---------------------------------------------------------------------------

// estimateTokens approximates token count at ~4 characters per token.
// Deliberately conservative; tuned for English prose.
func estimateTokens(s string) int {
	return utf8.RuneCountInString(s)/4 + 1
}

// messageTokens estimates the token cost of a single message, including any
// tool calls or tool name metadata.
func messageTokens(m Message) int {
	cost := estimateTokens(m.Content) + 4
	if m.ToolName != "" {
		cost += estimateTokens(m.ToolName) + 2
	}
	for _, tc := range m.ToolCalls {
		cost += estimateTokens(tc.Function.Name) + estimateTokens(string(tc.Function.Arguments)) + 6
	}
	return cost
}

// promptEstimate totals the rough token cost of a message list.
func promptEstimate(msgs []Message) int {
	total := 16 // per-message framing overhead
	for _, m := range msgs {
		total += messageTokens(m)
	}
	return total
}

// buildPrompt assembles what actually gets sent: persona system prompt,
// rolling summary (if any), then live history. The summary is injected at
// request time rather than stored inside Messages, so it never interferes
// with turn-pair trimming.
func (s *Session) buildPrompt() []Message {
	out := make([]Message, 0, len(s.Messages)+len(s.Inject)+2)
	out = append(out, Message{Role: "system", Content: s.System})
	if len(s.Inject) > 0 {
		out = append(out, s.Inject...)
	}
	if s.Summary != "" {
		out = append(out, Message{
			Role:    "system",
			Content: "Summary of earlier parts of this conversation:\n" + s.Summary,
		})
	}
	return append(out, s.Messages...)
}

// nextExchangeLen returns the length of the leading atomic exchange in msgs.
// An exchange starts at a user message and includes all following assistant
// and tool messages up to the next user message, so an assistant tool_call
// is never split from its tool results. A stray leading assistant/tool run
// (e.g. from a hand-edited legacy session) is also kept intact as one unit.
func nextExchangeLen(msgs []Message) int {
	if len(msgs) == 0 {
		return 0
	}
	i := 1
	for i < len(msgs) && msgs[i].Role != "user" {
		i++
	}
	return i
}

// latestExchangeStart returns the index where the latest exchange begins
// (the last user message, or 0 if no user message exists). Everything from
// this index onward — including an active tool-call loop — is never evicted.
func latestExchangeStart(msgs []Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "user" {
			return i
		}
	}
	return 0
}

// trim evicts oldest exchanges until the assembled prompt fits the budget,
// returning the evicted messages for optional compaction. The persona
// system prompt is never evicted because it is rebuilt in buildPrompt;
// only dialogue turns are touched here.
//
// Invariants:
//   - An assistant message with tool_calls is never split from its following
//     tool result messages.
//   - The latest exchange (the trailing user message and all of its
//     assistant/tool messages) is never evicted, even if oversized.
func (s *Session) trim(budget int) []Message {
	var evicted []Message
	for promptEstimate(s.buildPrompt()) > budget {
		keepStart := latestExchangeStart(s.Messages)
		if keepStart <= 0 {
			break
		}
		n := nextExchangeLen(s.Messages)
		if n <= 0 || n > keepStart {
			break
		}
		evicted = append(evicted, s.Messages[:n]...)
		s.Messages = s.Messages[n:]
		s.Evicted += n // all-time eviction count, for /history disclosure
	}
	return evicted
}
