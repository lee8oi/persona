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

// promptEstimate totals the rough token cost of a message list.
func promptEstimate(msgs []Message) int {
	total := 16 // per-message framing overhead
	for _, m := range msgs {
		total += estimateTokens(m.Content) + 4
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

// trim evicts oldest exchanges until the assembled prompt fits the budget,
// returning the evicted messages for optional compaction. The persona
// system prompt is never evicted because it is rebuilt in buildPrompt;
// only dialogue turns are touched here.
func (s *Session) trim(budget int) []Message {
	var evicted []Message
	for promptEstimate(s.buildPrompt()) > budget {
		// Never evict the latest exchange: the trailing user/assistant
		// pair, or the trailing user message when a reply is still
		// pending. An oversized latest exchange stays live even if the
		// prompt then exceeds the budget.
		keep := 2
		if len(s.Messages) > 0 && s.Messages[len(s.Messages)-1].Role == "user" {
			keep = 1
		}
		if len(s.Messages) <= keep {
			break
		}
		n := 2
		if s.Messages[0].Role == "assistant" {
			n = 1
		}
		if len(s.Messages)-n < keep {
			break
		}
		evicted = append(evicted, s.Messages[:n]...)
		s.Messages = s.Messages[n:]
		s.Evicted += n // all-time eviction count, for /history disclosure
	}
	return evicted
}
