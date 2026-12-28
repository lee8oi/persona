package main

import (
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
// ToolCalls is populated on assistant messages that invoke tools; ToolName
// is populated on role:"tool" messages carrying tool results. Both use
// omitempty so existing session and archive files remain fully compatible.
type Message struct {
	Role      string     `json:"role"`
	Content   string     `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
	ToolName  string     `json:"tool_name,omitempty"`
}

// turnCount counts user turns in the live session (accurate even when
// exchanges include intermediate tool calls and tool result messages).
func (s *Session) turnCount() int {
	n := 0
	for _, m := range s.Messages {
		if m.Role == "user" {
			n++
		}
	}
	return n
}

// lastAssistantContent returns the content of the most recent assistant
// message with non-empty text (skipping tool-call-only assistant messages).
func (s *Session) lastAssistantContent() (string, bool) {
	for i := len(s.Messages) - 1; i >= 0; i-- {
		if s.Messages[i].Role == "assistant" && strings.TrimSpace(s.Messages[i].Content) != "" {
			return s.Messages[i].Content, true
		}
	}
	return "", false
}

// Session is the on-disk unit of persistence per persona: everything needed
// to reconstruct a conversation, including the persona system prompt.
type Session struct {
	Persona  string `json:"persona,omitempty"`  // owning persona name
	Model    string `json:"model"`              // model tag used for this session
	System   string `json:"system"`             // persona system prompt
	Summary  string `json:"summary,omitempty"`  // rolling compaction of evicted turns
	Evicted  int    `json:"evicted,omitempty"`  // total messages evicted by trimming (all time)
	Archived bool   `json:"archived,omitempty"` // true once any eviction went to the archive (footer wording)
	Archive  string `json:"archive,omitempty"`  // archive stem when this session shares another session's archive (/save copy)

	// SummaryPending counts archived messages not yet folded into Summary
	// by compaction (a failed compaction leaves them pending so the next
	// successful one catches up). Not meaningful without -compact.
	SummaryPending int       `json:"summary_pending,omitempty"`
	Messages       []Message `json:"messages"` // live dialogue (user/assistant pairs)

	// Inject holds recalled archive excerpts attached to the next request
	// only. Not serialized: the verbatim text lives in the archive; the
	// live context sees bounded excerpts at most once, then they clear.
	Inject []Message `json:"-"`
}

// Save writes the session as pretty-printed JSON, creating directories as
// needed. The write is atomic: marshal, write a uniquely named temp file
// alongside the target, fsync it, then rename over the target, so a crash
// mid-save can never leave a truncated session file behind. The directory
// is fsynced after the rename so the new file survives a power loss.
// Files are written 0600 and new directories 0700: sessions are private
// conversations.
func (s *Session) Save(path string) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	ok := false
	defer func() {
		if !ok {
			os.Remove(tmp)
		}
	}()
	if err := f.Chmod(0o600); err != nil {
		f.Close()
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	ok = true
	return syncDir(dir)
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
	bestNano := 0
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
				nano := sessionNano(stem)
				if bestStamp == "" || t.After(bestTime) ||
					(t.Equal(bestTime) && nano > bestNano) ||
					(t.Equal(bestTime) && nano == bestNano && name > bestStamp) {
					bestStamp, bestTime, bestNano = name, t, nano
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

// sessionNano reads the optional nanosecond field that follows the
// 17-character timestamp prefix ("-" plus exactly 9 digits). Older names
// without it sort as nanosecond 0 within their second.
func sessionNano(stem string) int {
	if len(stem) < 27 || stem[17] != '-' {
		return 0
	}
	n := 0
	for i := 18; i < 27; i++ {
		c := stem[i]
		if c < '0' || c > '9' {
			return 0
		}
		n = n*10 + int(c-'0')
	}
	if len(stem) > 27 && stem[27] != '-' {
		return 0
	}
	return n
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
//
// firstOrdinal is the stable ordinal of msgs[0] within the session's
// lifetime (see archive IDs below). Each line records id "m:<ordinal>" so
// a batch re-appended after a crash is recognized as a duplicate even when
// other batches sit between the copies.
func appendArchive(archivePath string, msgs []Message, firstOrdinal int) error {
	if len(msgs) == 0 {
		return nil
	}
	now := time.Now().UTC().Format(time.RFC3339)
	var b strings.Builder
	for i := range msgs {
		line := archiveLine{
			ID:        archiveID(firstOrdinal + i),
			Time:      now,
			Role:      msgs[i].Role,
			Content:   msgs[i].Content,
			ToolCalls: msgs[i].ToolCalls,
			ToolName:  msgs[i].ToolName,
		}
		data, err := json.Marshal(line)
		if err != nil {
			return err
		}
		b.Write(data)
		b.WriteByte('\n')
	}
	return appendArchiveBytes(archivePath, []byte(b.String()))
}

func archiveID(ordinal int) string {
	return fmt.Sprintf("m:%d", ordinal)
}

// archiveLine is one verbatim archived message. Time records when the
// message was archived (per-message original times were never tracked).
type archiveLine struct {
	ID        string     `json:"id,omitempty"` // stable "m:<ordinal>"; absent in archives written before v1.2.0
	Time      string     `json:"time"`
	Role      string     `json:"role"`
	Content   string     `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
	ToolName  string     `json:"tool_name,omitempty"`
}

func (al archiveLine) toMessage() Message {
	return Message{
		Role:      al.Role,
		Content:   al.Content,
		ToolCalls: al.ToolCalls,
		ToolName:  al.ToolName,
	}
}

// formatMessageForSummary renders a message for the archivist summarizer.
// Tool calls and tool results are condensed into compact one-line notes so
// large file reads do not flood summarization chunks.
func formatMessageForSummary(m Message) string {
	switch m.Role {
	case "tool":
		snippet := strings.Join(strings.Fields(m.Content), " ")
		if len(snippet) > 160 {
			snippet = snippet[:160] + "..."
		}
		name := m.ToolName
		if name == "" {
			name = "tool"
		}
		return fmt.Sprintf("tool (%s): [%d bytes: %s]", name, len(m.Content), snippet)
	case "assistant":
		if len(m.ToolCalls) > 0 {
			parts := make([]string, 0, len(m.ToolCalls))
			for _, tc := range m.ToolCalls {
				args := strings.Join(strings.Fields(string(tc.Function.Arguments)), " ")
				if len(args) > 80 {
					args = args[:80] + "..."
				}
				parts = append(parts, fmt.Sprintf("%s(%s)", tc.Function.Name, args))
			}
			callNote := "[called " + strings.Join(parts, ", ") + "]"
			if strings.TrimSpace(m.Content) == "" {
				return "assistant: " + callNote
			}
			return fmt.Sprintf("assistant: %s %s", m.Content, callNote)
		}
	}
	return fmt.Sprintf("%s: %s", m.Role, m.Content)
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
		cost := estimateTokens(formatMessageForSummary(m)) + 4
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
		msgs = append(msgs, al.toMessage())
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
		fmt.Fprintf(&b, "%s\n", formatMessageForSummary(m))
	}
	b.WriteString("\nUpdated summary:")

	return complete(a, model, []Message{
		{Role: "system", Content: sys},
		{Role: "user", Content: b.String()},
	})
}

// transition such as the end of a session at /new.
func archiveMarker(archivePath, note string) error {
	now := time.Now().UTC().Format(time.RFC3339)
	return appendArchiveBytes(archivePath, []byte(now+" "+note+"\n"))
}

// appendArchiveBytes appends one complete record block to an archive.
// Before writing it repairs a torn tail: if the file does not end in a
// newline, a previous append died mid-line, and appending now would glue
// the new record onto that fragment so both become one unparsable line.
// The fragment is truncated away (it was never a complete record, and the
// live session still holds those messages until the save that follows
// archival). The append is fsynced, and so is the directory when the file
// is newly created.
func appendArchiveBytes(archivePath string, data []byte) error {
	dir := filepath.Dir(archivePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	_, statErr := os.Stat(archivePath)
	created := os.IsNotExist(statErr)
	f, err := os.OpenFile(archivePath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := repairArchiveTail(f); err != nil {
		return err
	}
	if _, err := f.Seek(0, 2); err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if created {
		return syncDir(dir)
	}
	return nil
}

// repairArchiveTail truncates an unterminated final line, if any.
func repairArchiveTail(f *os.File) error {
	st, err := f.Stat()
	if err != nil {
		return err
	}
	size := st.Size()
	if size == 0 {
		return nil
	}
	var last [1]byte
	if _, err := f.ReadAt(last[:], size-1); err != nil {
		return err
	}
	if last[0] == '\n' {
		return nil
	}
	// Scan backwards for the previous newline.
	const chunk = 4096
	pos := size
	buf := make([]byte, chunk)
	for pos > 0 {
		n := int64(chunk)
		if pos < n {
			n = pos
		}
		start := pos - n
		if _, err := f.ReadAt(buf[:n], start); err != nil {
			return err
		}
		for i := int(n) - 1; i >= 0; i-- {
			if buf[i] == '\n' {
				return f.Truncate(start + int64(i) + 1)
			}
		}
		pos = start
	}
	return f.Truncate(0)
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
	return dedupArchive(out)
}

// dedupArchive drops messages that a crash re-appended.
//
// Lines carrying a stable id (written since v1.2.0) are kept only on the
// first occurrence of that id, wherever the repeat sits, so non-adjacent
// duplicate batches (A, B, A, B) collapse too.
//
// Legacy lines without an id keep the previous rule: consecutive identical
// (role, content) lines collapse. Legacy lines carry nothing that tells a
// crash replay apart from a genuinely repeated message, so non-adjacent
// legacy repeats are kept rather than risk dropping real turns.
func dedupArchive(lines []archiveLine) []archiveLine {
	seen := map[string]bool{}
	out := make([]archiveLine, 0, len(lines))
	for _, al := range lines {
		if al.ID != "" {
			if seen[al.ID] {
				continue
			}
			seen[al.ID] = true
			out = append(out, al)
			continue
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
			if al.ID == "" && key == prevKey {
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

// archivePathForSession is archivePathFor, except a session that shares
// another session's archive (a /save copy records that archive's stem)
// resolves to the shared archive, so /rebuild-summary still sees the
// history archived before the copy was made.
func archivePathForSession(sess *Session, sessionPath string) string {
	if sess != nil && sess.Archive != "" && validName(sess.Archive) == nil {
		dir := filepath.Dir(filepath.Dir(sessionPath))
		return filepath.Join(dir, "archive", sess.Archive+".jsonl")
	}
	return archivePathFor(sessionPath)
}

// archiveStem returns the archive stem a session currently writes to.
func archiveStem(sess *Session, sessionPath string) string {
	if sess != nil && sess.Archive != "" && validName(sess.Archive) == nil {
		return sess.Archive
	}
	return strings.TrimSuffix(filepath.Base(sessionPath), ".json")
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
