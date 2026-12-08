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

// findLatestSession returns the newest session file in dir, assuming the
// timestamp-based filenames (2006-01-02-150405.json) used by this program,
// which sort lexicographically in chronological order. Saved copies
// (/save) also carry a timestamp prefix, preserving the ordering.
func findLatestSession(dir string) (string, bool) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", false
	}
	latest := ""
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".json") {
			continue
		}
		if name > latest {
			latest = name
		}
	}
	if latest == "" {
		return "", false
	}
	return filepath.Join(dir, latest), true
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

// archiveMarker writes a human-readable session-boundary line marking a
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
func recallCommand(archiveDir, arg string) {
	if strings.TrimSpace(arg) == "" {
		fmt.Println("usage: /recall <terms...>        search archived turns (all terms must match)")
		return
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
	for _, h := range hits {
		fmt.Printf("--- %s (%s) ---\n%s\n", h.role, h.file, h.content)
	}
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
