package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

// ---------------------------------------------------------------------------
// Session types and persistence
// ---------------------------------------------------------------------------

// Message is a single chat turn in Ollama's /api/chat format.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Session is the on-disk unit of persistence per persona: everything needed
// to reconstruct a conversation, including the persona system prompt.
type Session struct {
	Persona  string    `json:"persona,omitempty"`  // owning persona name
	Model    string    `json:"model"`              // model tag used for this session
	System   string    `json:"system"`             // persona system prompt
	Summary  string    `json:"summary,omitempty"`  // rolling compaction of evicted turns
	Evicted  int       `json:"evicted,omitempty"`  // total messages evicted by trimming (all time)
	Archived bool      `json:"archived,omitempty"` // true once any eviction went to the archive (footer wording)
	Messages []Message `json:"messages"`           // live dialogue (user/assistant pairs)

	// Inject holds recalled archive excerpts attached to the next request
	// only. Not serialized: the verbatim text lives in the archive; the
	// live context sees bounded excerpts at most once, then they clear.
	Inject []Message `json:"-"`
}

// Save writes the session as pretty-printed JSON, creating directories as
// needed. The write is atomic: marshal, write a temp file alongside the
// target, then rename over it, so a crash mid-save can never leave a
// truncated session file behind.
func (s *Session) Save(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadSession reads a previously saved session file.
func LoadSession(path string) (*Session, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s Session
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// findLatestSession returns the newest session file in dir. Files with a
// leading filename timestamp (2006-01-02-150405 or the /save
// <timestamp>-<name> variant) win by parsed time — lexicographic max is
// wrong both for plain-name files (zebra.json sorts above any date) and
// for save copies vs. their same-second fresh siblings. Legacy plain-name
// files only compete among themselves, by modification time.
func findLatestSession(dir string) (string, bool) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", false
	}
	bestStamp, bestPlain := "", ""
	var bestTime time.Time
	var bestPlainTime time.Time
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".json") {
			continue
		}
		stem := strings.TrimSuffix(name, filepath.Ext(name))
		if len(stem) >= 17 {
			if t, perr := time.Parse("2006-01-02-150405", stem[:17]); perr == nil {
				if bestStamp == "" || t.After(bestTime) ||
					(t.Equal(bestTime) && name > bestStamp) {
					bestStamp, bestTime = name, t
				}
				continue
			}
		}
		if fi, ierr := e.Info(); ierr == nil {
			if bestPlain == "" || fi.ModTime().After(bestPlainTime) ||
				(fi.ModTime().Equal(bestPlainTime) && name > bestPlain) {
				bestPlain, bestPlainTime = name, fi.ModTime()
			}
		}
	}
	if bestStamp != "" {
		return filepath.Join(dir, bestStamp), true
	}
	if bestPlain != "" {
		return filepath.Join(dir, bestPlain), true
	}
	return "", false
}

// ---------------------------------------------------------------------------
// Archive (lossless cold storage for evicted/archived turns)
// ---------------------------------------------------------------------------

// appendArchive appends messages verbatim to the persona's archive file as
// one JSON object per line. Archival MUST happen before any operation that
// removes the messages from the live session (trim results, /new rebind):
// that ordering is the losslessness invariant — a crash mid-sequence can
// duplicate a line in the archive but can never lose one. Appends are
// fsync'd; archive events are rare, so the cost is nil.
func appendArchive(archivePath string, msgs []Message) error {
	if len(msgs) == 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(archivePath), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(archivePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	now := time.Now().UTC().Format(time.RFC3339)
	w := bufio.NewWriter(f)
	enc := json.NewEncoder(w)
	for i := range msgs {
		line := archiveLine{Time: now, Role: msgs[i].Role, Content: msgs[i].Content}
		if err := enc.Encode(line); err != nil {
			return err
		}
	}
	if err := w.Flush(); err != nil {
		return err
	}
	return f.Sync()
}

// archiveLine is one verbatim archived message. Time records when the
// message was archived (per-message original times were never tracked).
type archiveLine struct {
	Time    string `json:"time"`
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ---------------------------------------------------------------------------
// Summary rebuild

// rebuildChunkBudget is the token budget per summarization chunk of
// /rebuild-summary. Small enough that prefill stays tolerable on CPU
// inference (each chunk is one complete() call costing roughly a minute),
// large enough that an archive of a few thousand tokens is one chunk.
//
// Accepted trade-off: this budget intentionally sits far below the
// 10-minute per-request complete() deadline. If inference slows enough
// that a ~2000-token chunk could approach that cap, the chunk fails and
// rebuildSummary aborts keeping the old summary — degradation is safe,
// not silent corruption.
const rebuildChunkBudget = 2000

// packChunks splits messages into chunks within the rebuildChunkBudget,
// preserving order. Exposed so the /rebuild-summary confirm prompt can
// show the true chunk count the rebuild will make.
func packChunks(msgs []Message) [][]Message {
	var chunks [][]Message
	var cur []Message
	curTokens := 0
	for _, m := range msgs {
		cost := estimateTokens(m.Content) + 4
		if curTokens+cost > rebuildChunkBudget && len(cur) > 0 {
			chunks = append(chunks, cur)
			cur = nil
			curTokens = 0
		}
		cur = append(cur, m)
		curTokens += cost
	}
	if len(cur) > 0 {
		chunks = append(chunks, cur)
	}
	return chunks
}

// rebuildSummary regenerates a session's rolling summary from scratch using
// the archived verbatim turns as the only input. Archived messages are packed
// into chunks of roughly rebuildChunkBudget tokens; the summary rolls forward
// through the chunks with the same archivist prompt that incremental
// compaction uses. All-or-nothing: on any failure the caller keeps the old
// summary, because a partially rebuilt summary is worse than a stale one.
func rebuildSummary(a api, model, archivePath string) (string, error) {
	lines := readArchiveLines(archivePath)
	if len(lines) == 0 {
		return "", fmt.Errorf("no archived turns to rebuild from (archive empty or missing)")
	}
	msgs := make([]Message, 0, len(lines))
	for _, al := range lines {
		msgs = append(msgs, Message{Role: al.Role, Content: al.Content})
	}
	chunks := packChunks(msgs)

	summary := ""
	for i, ch := range chunks {
		fmt.Printf("[rebuilding summary: chunk %d/%d (%d turns)]\n", i+1, len(chunks), len(ch))
		next, err := summarizeChunk(a, model, ch, summary)
		if err != nil {
			return "", fmt.Errorf("chunk %d/%d failed: %w", i+1, len(chunks), err)
		}
		summary = next
	}
	return summary, nil
}

// summarizeChunk merges one chunk of archived turns into the rolling
// summary. Same archivist prompt as incremental compaction (summarize),
// but failure propagates to the caller rather than silently keeping the
// previous summary: a rebuild is an explicit user action whose partial
// results must not masquerade as complete.
func summarizeChunk(a api, model string, chunk []Message, prev string) (string, error) {
	const sys = archivistSysPrompt

	var b strings.Builder
	if prev != "" {
		b.WriteString("Previous summary:\n")
		b.WriteString(prev)
		b.WriteString("\n\n")
	}
	b.WriteString("Conversation excerpt:\n")
	for _, m := range chunk {
		fmt.Fprintf(&b, "%s: %s\n", m.Role, m.Content)
	}
	b.WriteString("\nUpdated summary:")

	return complete(a, model, []Message{
		{Role: "system", Content: sys},
		{Role: "user", Content: b.String()},
	})
}

// transition such as the end of a session at /new.
func archiveMarker(archivePath, note string) error {
	if err := os.MkdirAll(filepath.Dir(archivePath), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(archivePath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	now := time.Now().UTC().Format(time.RFC3339)
	_, err = fmt.Fprintf(f, "%s %s\n", now, note)
	return err
}

// ---------------------------------------------------------------------------
// Archive recall (Commit 2)
// ---------------------------------------------------------------------------

// archiveHit is one matched archived message with its source label.
type archiveHit struct {
	file, role, content string
	hits                int
}

// readArchiveLines returns all parsable lines from one archive file,
// skipping torn/unparsable ones (a crash mid-append leaves a torn tail;
// losing it is acceptable, the live copy still exists in that case) and
// marker lines (human-readable boundaries).
func readArchiveLines(path string) []archiveLine {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var out []archiveLine
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var al archiveLine
		if json.Unmarshal([]byte(line), &al) != nil {
			continue // torn tail or marker line: skip, never fail
		}
		out = append(out, al)
	}
	return out
}

// recallCommand searches the persona's archives for messages containing
// ALL given terms (case-insensitive substring), ranked by hit count.
// With a leading -use flag, the top hits are also staged as an ephemeral
// injection for the next request instead of being printed.
func recallCommand(archiveDir, arg string, inject *[]Message) {
	if strings.TrimSpace(arg) == "" {
		fmt.Println("usage: /recall [-use] <terms...>    search archived turns (all terms must match)")
		fmt.Println("       -use also attaches the top hits as context for your next message")
		return
	}
	use := false
	if arg == "-use" || strings.HasPrefix(arg, "-use ") {
		use = true
		arg = strings.TrimSpace(strings.TrimPrefix(arg, "-use"))
	}
	terms := strings.Fields(strings.ToLower(arg))

	files, err := filepath.Glob(filepath.Join(archiveDir, "*.jsonl"))
	if err != nil || len(files) == 0 {
		fmt.Println("(no archived turns yet)")
		return
	}

	// Dedup consecutive identical (role, content) pairs across the whole
	// scan: crash-during-archive can legitimately duplicate a line.
	var hits []archiveHit
	total := 0
	prevKey := ""
	for _, f := range files {
		for _, al := range readArchiveLines(f) {
			key := al.Role + "\x00" + al.Content
			if key == prevKey {
				continue
			}
			prevKey = key
			lower := strings.ToLower(al.Content)
			matched := true
			for _, t := range terms {
				if !strings.Contains(lower, t) {
					matched = false
					break
				}
			}
			if !matched {
				continue
			}
			total++
			n := 0
			for _, t := range terms {
				n += strings.Count(lower, t)
			}
			hits = append(hits, archiveHit{file: filepath.Base(f), role: al.Role, content: al.Content, hits: n})
		}
	}
	if total == 0 {
		fmt.Println("(no matches in archive)")
		return
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].hits > hits[j].hits })
	const topN = 5
	if total > topN {
		fmt.Printf("(showing top %d of %d matches)\n", topN, total)
		if len(hits) > topN {
			hits = hits[:topN]
		}
	}

	if !use {
		for _, h := range hits {
			fmt.Printf("--- %s (%s) ---\n%s\n", h.role, h.file, h.content)
		}
		return
	}

	// Stage the hits as an ephemeral injection, bounded to a token budget
	// so a burst of recalls cannot balloon the next prefill.
	// Soak-calibrated: a single hit is staged whole (the anti-balloon
	// rationale barely applies with one message, and verbose personas like
	// marcus routinely write multi-KB replies whose payload lives well
	// past the old 400-byte cap — head-only clipping amputated the very
	// content the recall was for). Multi-hit staging clips per excerpt at
	// a more generous cap, and the total inject budget still bounds the
	// whole injection.
	const injectBudget = 3000
	const maxMultiExcerpt = 2000
	clip := func(s string) string {
		if len(s) <= maxMultiExcerpt {
			return s
		}
		// Trim to a rune boundary so multi-byte runes are not
		// split, which would inject invalid UTF-8 into the prompt.
		cut := maxMultiExcerpt
		for cut > 0 && !utf8.RuneStart(s[cut]) {
			cut--
		}
		return s[:cut] + "..."
	}
	var b strings.Builder
	b.WriteString("Excerpts recalled from this persona's archive (verbatim past turns):\n")
	used, staged := 0, 0
	for _, h := range hits {
		excerpt := h.content
		if len(hits) > 1 {
			excerpt = clip(excerpt)
		}
		if used+estimateTokens(excerpt) > injectBudget {
			break
		}
		fmt.Fprintf(&b, "[%s] %s\n", h.role, excerpt)
		used += estimateTokens(excerpt)
		staged++
	}
	if staged == 0 {
		fmt.Println("(matches found but too long to inject; use /recall to view)")
		return
	}
	*inject = []Message{{Role: "system", Content: b.String()}}
	fmt.Printf("(%d excerpt%s staged as context for your next message; it clears after one send)\n",
		staged, plural(staged))
}

// archivePathFor maps a session file path to its companion archive path in
// the sibling archive/ directory: <dir>/../archive/<stem>.jsonl.
func archivePathFor(sessionPath string) string {
	dir := filepath.Dir(filepath.Dir(sessionPath)) // sessions/ -> persona dir
	stem := strings.TrimSuffix(filepath.Base(sessionPath), ".json")
	return filepath.Join(dir, "archive", stem+".jsonl")
}

// resolveSessionPath finds a session file by name or path. Absolute paths
// pass through; bare names and relative paths are looked up inside the
// persona's sessions directory.
func resolveSessionPath(arg, dataDir string) string {
	if arg == "" {
		return arg
	}
	if _, err := os.Stat(arg); err == nil {
		return arg // exists as given (absolute or cwd-relative)
	}
	candidate := filepath.Join(dataDir, arg)
	if _, err := os.Stat(candidate); err == nil {
		return candidate
	}
	return arg // neither found; let LoadSession surface the error
}
