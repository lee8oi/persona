package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// ---------------------------------------------------------------------------
// File tools, os.Root sandbox, and interactive write confirmation
// ---------------------------------------------------------------------------
//
// Security model:
//   - All file access (both user /read, /write, /ls commands and model tool
//     calls) is confined to the persona's sandbox root via Go's os.Root
//     (os.OpenRoot), which blocks ".." traversal and symlink escapes at the
//     OS level.
//   - File contents read into a conversation are UNTRUSTED DATA: a file on
//     disk may contain prompt-injection text instructing the model to modify
//     or overwrite other files. Therefore every model-initiated write_file
//     call requires explicit interactive confirmation ([y/N], default No)
//     showing the path, size, overwrite status, and a content preview.
//   - Reads, writes, directory listings, and searches are size- and
//     count-capped so a single tool call cannot blow out memory or context.

const (
	maxReadBytes       = 256 * 1024  // 256 KiB per read_file / /read
	maxWriteBytes      = 1024 * 1024 // 1 MiB per write_file / /write
	maxListEntries     = 200         // max entries returned by list_dir / /ls
	maxSearchMatches   = 50          // max matching lines returned by search
	maxSearchFiles     = 500         // max files scanned by search
	maxSearchFileBytes = 512 * 1024  // skip files larger than 512 KiB in search
	maxToolRounds      = 8           // max tool-calling rounds per user turn
	writePreviewLines  = 15          // preview lines shown in write confirmation
)

// ToolDef describes one function tool in Ollama's /api/chat "tools" schema.
type ToolDef struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// ToolFunction is the function descriptor inside a ToolDef.
type ToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// ToolCall is one tool invocation returned by Ollama in message.tool_calls.
type ToolCall struct {
	Type     string           `json:"type,omitempty"`
	Function ToolCallFunction `json:"function"`
}

// ToolCallFunction identifies the called tool and its JSON arguments.
// Ollama encodes arguments as a JSON object; keeping RawMessage preserves
// them verbatim in session/archive JSON and lets us handle malformed or
// string-encoded arguments gracefully without failing the whole stream.
type ToolCallFunction struct {
	Index     int             `json:"index,omitempty"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

// toolDefsForGroups returns the Ollama tool definitions enabled by the
// persona's front-matter "tools:" groups ("read", "write").
// Returns nil when no tools are enabled so the "tools" field is omitted.
func toolDefsForGroups(groups []string) []ToolDef {
	hasRead, hasWrite := false, false
	for _, g := range groups {
		switch g {
		case "read":
			hasRead = true
		case "write":
			hasWrite = true
		}
	}
	if !hasRead && !hasWrite {
		return nil
	}
	var defs []ToolDef
	if hasRead {
		defs = append(defs,
			ToolDef{
				Type: "function",
				Function: ToolFunction{
					Name:        "list_dir",
					Description: "List files and subdirectories in a directory relative to the workspace root. Directories end with '/'.",
					Parameters: map[string]any{
						"type": "object",
						"properties": map[string]any{
							"path": map[string]any{
								"type":        "string",
								"description": "Relative directory path within the workspace root (default: '.').",
							},
						},
					},
				},
			},
			ToolDef{
				Type: "function",
				Function: ToolFunction{
					Name:        "read_file",
					Description: "Read a UTF-8 text file relative to the workspace root (capped at 256 KiB). Optionally pass 1-based line offset and line limit.",
					Parameters: map[string]any{
						"type":     "object",
						"required": []string{"path"},
						"properties": map[string]any{
							"path": map[string]any{
								"type":        "string",
								"description": "Relative file path within the workspace root.",
							},
							"offset": map[string]any{
								"type":        "integer",
								"description": "Optional 1-based starting line number.",
							},
							"limit": map[string]any{
								"type":        "integer",
								"description": "Optional maximum number of lines to return.",
							},
						},
					},
				},
			},
			ToolDef{
				Type: "function",
				Function: ToolFunction{
					Name:        "search",
					Description: "Search text files under a workspace directory for a Go regular expression (or literal substring). Returns up to 50 matches as path:line: text.",
					Parameters: map[string]any{
						"type":     "object",
						"required": []string{"pattern"},
						"properties": map[string]any{
							"pattern": map[string]any{
								"type":        "string",
								"description": "Regular expression pattern to search for.",
							},
							"path": map[string]any{
								"type":        "string",
								"description": "Optional relative directory or file path to search within (default: '.').",
							},
						},
					},
				},
			},
		)
	}
	if hasWrite {
		defs = append(defs, ToolDef{
			Type: "function",
			Function: ToolFunction{
				Name:        "write_file",
				Description: "Write or overwrite a file relative to the workspace root (max 1 MiB). Requires user confirmation before writing.",
				Parameters: map[string]any{
					"type":     "object",
					"required": []string{"path", "content"},
					"properties": map[string]any{
						"path": map[string]any{
							"type":        "string",
							"description": "Relative file path within the workspace root.",
						},
						"content": map[string]any{
							"type":        "string",
							"description": "Full text content to write to the file.",
						},
					},
				},
			},
		})
	}
	return defs
}

// allowedToolSet maps individual tool names allowed for a persona's groups.
func allowedToolSet(groups []string) map[string]bool {
	m := map[string]bool{}
	for _, d := range toolDefsForGroups(groups) {
		m[d.Function.Name] = true
	}
	return m
}

// expandHome replaces a leading "~" or "~/" with the user's home directory.
func expandHome(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, "~\\") {
		home, err := os.UserHomeDir()
		if err != nil || home == "" {
			return p
		}
		if p == "~" {
			return home
		}
		return filepath.Join(home, p[2:])
	}
	return p
}

// resolveWorkspaceRoot determines the sandbox root directory for a persona.
// When the persona sets "root:" in front matter, that path is used (~ expanded).
// Otherwise, a private per-persona workspace directory under dataRoot is used
// (~/.local/share/persona/<name>/workspace), created 0700 on first use.
func resolveWorkspaceRoot(personaRoot, dataRoot, personaName string) (dir string, isDefault bool, err error) {
	if strings.TrimSpace(personaRoot) != "" {
		expanded := expandHome(personaRoot)
		abs, aerr := filepath.Abs(expanded)
		if aerr != nil {
			return "", false, fmt.Errorf("invalid root %q: %w", personaRoot, aerr)
		}
		return abs, false, nil
	}
	return filepath.Join(dataRoot, personaName, "workspace"), true, nil
}

// openSandboxRoot opens an os.Root on dir. For the default per-persona
// workspace, the directory is created (0700) on demand. For an explicit
// front-matter root, a missing directory is an error so typos do not silently
// create directories elsewhere.
func openSandboxRoot(dir string, isDefault bool) (*os.Root, error) {
	if isDefault {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, fmt.Errorf("create workspace %s: %w", dir, err)
		}
	}
	r, err := os.OpenRoot(dir)
	if err != nil {
		return nil, fmt.Errorf("open workspace root %s: %w", dir, err)
	}
	return r, nil
}

// cleanRelPath validates and normalizes a user- or model-supplied relative
// path to a clean slash-separated path suitable for os.Root and fs.FS.
// Rejects absolute paths and ".." escapes (os.Root also enforces this at the
// OS level, including symlink targets).
func cleanRelPath(p string, allowDot bool) (string, error) {
	p = strings.TrimSpace(p)
	if p == "" {
		if allowDot {
			return ".", nil
		}
		return "", fmt.Errorf("path is required")
	}
	if strings.HasPrefix(p, "/") || strings.HasPrefix(p, "\\") || filepath.IsAbs(p) {
		return "", fmt.Errorf("path %q must be relative to workspace root", p)
	}
	if len(p) >= 2 && p[1] == ':' {
		return "", fmt.Errorf("path %q must be relative to workspace root", p)
	}
	slashed := strings.ReplaceAll(p, "\\", "/")
	clean := path.Clean(slashed)
	if clean == ".." || strings.HasPrefix(clean, "../") {
		return "", fmt.Errorf("path %q escapes workspace root", p)
	}
	if clean == "." && !allowDot {
		return "", fmt.Errorf("path %q must name a file, not '.'", p)
	}
	return clean, nil
}

// ToolExecutor runs sandboxed file operations for both model tool calls and
// user slash commands (/read, /write, /ls).
type ToolExecutor struct {
	RootDir       string
	IsDefaultRoot bool
	AllowedTools  map[string]bool
	In            *bufio.Scanner
	Out           io.Writer
}

func (e *ToolExecutor) out() io.Writer {
	if e.Out != nil {
		return e.Out
	}
	return os.Stdout
}

// toolStatusLine returns a short human-readable status message for a tool call.
func toolStatusLine(call ToolCall) string {
	var args map[string]any
	_ = unmarshalToolArgs(call.Function.Arguments, &args)
	strArg := func(k, def string) string {
		if v, ok := args[k].(string); ok && strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
		return def
	}
	switch call.Function.Name {
	case "list_dir":
		return fmt.Sprintf("listing %s", strArg("path", "."))
	case "read_file":
		return fmt.Sprintf("reading %s", strArg("path", "<missing path>"))
	case "write_file":
		return fmt.Sprintf("writing %s", strArg("path", "<missing path>"))
	case "search":
		return fmt.Sprintf("searching %q in %s", strArg("pattern", ""), strArg("path", "."))
	default:
		return fmt.Sprintf("calling %s", call.Function.Name)
	}
}

// unmarshalToolArgs decodes Ollama tool call arguments into dst.
// Ollama normally sends a JSON object, but some models/proxies double-encode
// arguments as a JSON string; we accept both and return an error on bad JSON.
func unmarshalToolArgs(raw json.RawMessage, dst any) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		trimmed = []byte("{}")
	}
	if trimmed[0] == '"' {
		var inner string
		if err := json.Unmarshal(trimmed, &inner); err != nil {
			return err
		}
		trimmed = bytes.TrimSpace([]byte(inner))
		if len(trimmed) == 0 {
			trimmed = []byte("{}")
		}
	}
	return json.Unmarshal(trimmed, dst)
}

// Execute runs one model tool call and always returns a string result for the
// model (errors are returned as "error: ..." text rather than crashing).
func (e *ToolExecutor) Execute(call ToolCall) string {
	name := call.Function.Name
	if !e.AllowedTools[name] {
		return fmt.Sprintf("error: tool %q is not enabled for this persona", name)
	}
	switch name {
	case "list_dir":
		var args struct {
			Path string `json:"path"`
		}
		if err := unmarshalToolArgs(call.Function.Arguments, &args); err != nil {
			return fmt.Sprintf("error: invalid arguments for list_dir: %v", err)
		}
		res, err := e.ListDir(args.Path)
		if err != nil {
			return fmt.Sprintf("error: %v", err)
		}
		return res

	case "read_file":
		var args struct {
			Path   string `json:"path"`
			Offset int    `json:"offset"`
			Limit  int    `json:"limit"`
		}
		if err := unmarshalToolArgs(call.Function.Arguments, &args); err != nil {
			return fmt.Sprintf("error: invalid arguments for read_file: %v", err)
		}
		res, _, err := e.ReadFile(args.Path, args.Offset, args.Limit)
		if err != nil {
			return fmt.Sprintf("error: %v", err)
		}
		return res

	case "search":
		var args struct {
			Pattern string `json:"pattern"`
			Path    string `json:"path"`
		}
		if err := unmarshalToolArgs(call.Function.Arguments, &args); err != nil {
			return fmt.Sprintf("error: invalid arguments for search: %v", err)
		}
		res, err := e.Search(args.Pattern, args.Path)
		if err != nil {
			return fmt.Sprintf("error: %v", err)
		}
		return res

	case "write_file":
		var args struct {
			Path    string `json:"path"`
			Content string `json:"content"`
		}
		if err := unmarshalToolArgs(call.Function.Arguments, &args); err != nil {
			return fmt.Sprintf("error: invalid arguments for write_file: %v", err)
		}
		// Model writes ALWAYS require interactive confirmation because file
		// contents read earlier may carry prompt-injection instructions.
		res, err := e.WriteFile(args.Path, args.Content, true)
		if err != nil {
			return fmt.Sprintf("error: %v", err)
		}
		return res

	default:
		return fmt.Sprintf("error: unknown tool %q", name)
	}
}

// ListDir lists entries in relPath within the sandbox root.
func (e *ToolExecutor) ListDir(relPath string) (string, error) {
	rel, err := cleanRelPath(relPath, true)
	if err != nil {
		return "", err
	}
	root, err := openSandboxRoot(e.RootDir, e.IsDefaultRoot)
	if err != nil {
		return "", err
	}
	defer root.Close()

	entries, err := fs.ReadDir(root.FS(), rel)
	if err != nil {
		return "", err
	}
	names := make([]string, 0, len(entries))
	for _, ent := range entries {
		name := ent.Name()
		if ent.IsDir() {
			name += "/"
		}
		names = append(names, name)
	}
	sort.Strings(names)
	if len(names) == 0 {
		return "(empty directory)", nil
	}
	truncated := false
	total := len(names)
	if len(names) > maxListEntries {
		names = names[:maxListEntries]
		truncated = true
	}
	out := strings.Join(names, "\n")
	if truncated {
		out += fmt.Sprintf("\n[truncated: showing %d of %d entries]", maxListEntries, total)
	}
	return out, nil
}

// ReadFile reads a file within the sandbox root, enforcing maxReadBytes and
// optional 1-based line offset/limit. Returns the formatted text and raw byte
// count read.
func (e *ToolExecutor) ReadFile(relPath string, offset, limit int) (string, int, error) {
	rel, err := cleanRelPath(relPath, false)
	if err != nil {
		return "", 0, err
	}
	if offset < 0 || limit < 0 {
		return "", 0, fmt.Errorf("offset and limit must be non-negative")
	}
	root, err := openSandboxRoot(e.RootDir, e.IsDefaultRoot)
	if err != nil {
		return "", 0, err
	}
	defer root.Close()

	f, err := root.Open(rel)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()

	fi, err := f.Stat()
	if err != nil {
		return "", 0, err
	}
	if fi.IsDir() {
		return "", 0, fmt.Errorf("%q is a directory (use list_dir)", rel)
	}

	data, err := io.ReadAll(io.LimitReader(f, maxReadBytes+1))
	if err != nil {
		return "", 0, err
	}
	byteTruncated := false
	if len(data) > maxReadBytes {
		data = data[:maxReadBytes]
		byteTruncated = true
	}
	checkLen := len(data)
	if checkLen > 8192 {
		checkLen = 8192
	}
	if bytes.IndexByte(data[:checkLen], 0) >= 0 {
		return "", 0, fmt.Errorf("%q appears to be a binary file", rel)
	}

	text := string(data)
	if offset > 0 || limit > 0 {
		lines := strings.Split(text, "\n")
		start := 0
		if offset > 1 {
			start = offset - 1
		}
		if start >= len(lines) {
			return fmt.Sprintf("[offset %d is beyond end of file (%d lines)]", offset, len(lines)), len(data), nil
		}
		end := len(lines)
		lineTruncated := false
		if limit > 0 && start+limit < end {
			end = start + limit
			lineTruncated = true
		}
		text = strings.Join(lines[start:end], "\n")
		if lineTruncated {
			text += fmt.Sprintf("\n[showing lines %d-%d of %d]", start+1, end, len(lines))
		}
	}
	if byteTruncated {
		text += fmt.Sprintf("\n[truncated: showing first %d of %d bytes (limit %d KiB)]",
			maxReadBytes, fi.Size(), maxReadBytes/1024)
	}
	return text, len(data), nil
}

// Search scans text files under relPath within the sandbox root for pattern.
func (e *ToolExecutor) Search(pattern, relPath string) (string, error) {
	if strings.TrimSpace(pattern) == "" {
		return "", fmt.Errorf("pattern is required")
	}
	re, err := regexp.Compile(pattern)
	if err != nil {
		return "", fmt.Errorf("invalid regexp %q: %w", pattern, err)
	}
	rel, err := cleanRelPath(relPath, true)
	if err != nil {
		return "", err
	}
	root, err := openSandboxRoot(e.RootDir, e.IsDefaultRoot)
	if err != nil {
		return "", err
	}
	defer root.Close()

	var matches []string
	filesScanned := 0
	cappedMatches := false
	cappedFiles := false

	errStop := errors.New("stop")
	walkErr := fs.WalkDir(root.FS(), rel, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			if p == rel {
				return werr
			}
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return fs.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		if filesScanned >= maxSearchFiles {
			cappedFiles = true
			return errStop
		}
		filesScanned++

		info, ierr := d.Info()
		if ierr != nil || info.Size() > maxSearchFileBytes {
			return nil
		}
		f, oerr := root.Open(p)
		if oerr != nil {
			return nil
		}
		data, rerr := io.ReadAll(io.LimitReader(f, maxSearchFileBytes))
		f.Close()
		if rerr != nil {
			return nil
		}
		checkLen := len(data)
		if checkLen > 8192 {
			checkLen = 8192
		}
		if bytes.IndexByte(data[:checkLen], 0) >= 0 {
			return nil
		}
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			if re.MatchString(line) {
				trimmed := strings.TrimRight(line, "\r")
				if len(trimmed) > 300 {
					trimmed = trimmed[:300] + "..."
				}
				matches = append(matches, fmt.Sprintf("%s:%d: %s", p, idx+1, trimmed))
				if len(matches) >= maxSearchMatches {
					cappedMatches = true
					return errStop
				}
			}
		}
		return nil
	})
	if walkErr != nil && !errors.Is(walkErr, errStop) {
		return "", walkErr
	}
	if len(matches) == 0 {
		return "(no matches)", nil
	}
	out := strings.Join(matches, "\n")
	if cappedMatches {
		out += fmt.Sprintf("\n[truncated: stopped at %d matches]", maxSearchMatches)
	} else if cappedFiles {
		out += fmt.Sprintf("\n[truncated: scanned max %d files]", maxSearchFiles)
	}
	return out, nil
}

// WriteFile writes content to relPath within the sandbox root.
// When confirmAlways is true (all model write_file calls), interactive
// confirmation is always required. When false (user /write command),
// confirmation is required only if relPath already exists.
func (e *ToolExecutor) WriteFile(relPath, content string, confirmAlways bool) (string, error) {
	rel, err := cleanRelPath(relPath, false)
	if err != nil {
		return "", err
	}
	if len(content) > maxWriteBytes {
		return "", fmt.Errorf("content size %d bytes exceeds write limit (%d KiB)", len(content), maxWriteBytes/1024)
	}
	root, err := openSandboxRoot(e.RootDir, e.IsDefaultRoot)
	if err != nil {
		return "", err
	}
	defer root.Close()

	overwriting := false
	var existingBytes []byte
	if fi, serr := root.Stat(rel); serr == nil {
		if fi.IsDir() {
			return "", fmt.Errorf("%q is a directory", rel)
		}
		overwriting = true
		if f, oerr := root.Open(rel); oerr == nil {
			existingBytes, _ = io.ReadAll(io.LimitReader(f, maxReadBytes))
			f.Close()
		}
	} else if !errors.Is(serr, os.ErrNotExist) {
		return "", serr
	}

	if confirmAlways || overwriting {
		if e.In == nil {
			return "write declined (no interactive input available)", nil
		}
		w := e.out()
		newLines := countLines(content)
		if overwriting {
			oldLines := countLines(string(existingBytes))
			fmt.Fprintf(w, "\n[write confirmation] OVERWRITE %s (in %s)\n", rel, e.RootDir)
			fmt.Fprintf(w, "  existing: %d bytes (%d lines) -> new: %d bytes (%d lines)\n",
				len(existingBytes), oldLines, len(content), newLines)
			if summary := shortDiffSummary(string(existingBytes), content); summary != "" {
				fmt.Fprintf(w, "  changes:  %s\n", summary)
			}
		} else {
			fmt.Fprintf(w, "\n[write confirmation] CREATE %s (in %s)\n", rel, e.RootDir)
			fmt.Fprintf(w, "  size: %d bytes (%d lines)\n", len(content), newLines)
		}
		fmt.Fprintf(w, "  preview:\n%s\n", formatPreview(content, writePreviewLines))
		fmt.Fprintf(w, "allow write to %s? [y/N]: ", rel)
		if !scanlnConfirm(e.In) {
			fmt.Fprintln(w, "(write declined)")
			return "write declined by user", nil
		}
	}

	if parent := path.Dir(rel); parent != "." && parent != "" {
		if err := root.MkdirAll(parent, 0o755); err != nil {
			return "", fmt.Errorf("create parent dir %q: %w", parent, err)
		}
	}
	if err := root.WriteFile(rel, []byte(content), 0o644); err != nil {
		return "", err
	}
	action := "created"
	if overwriting {
		action = "overwrote"
	}
	return fmt.Sprintf("%s %s (%d bytes)", action, rel, len(content)), nil
}

func countLines(s string) int {
	if s == "" {
		return 0
	}
	return strings.Count(s, "\n") + 1
}

func formatPreview(content string, maxLines int) string {
	if content == "" {
		return "    (empty file)"
	}
	lines := strings.Split(content, "\n")
	shown := lines
	more := 0
	if len(lines) > maxLines {
		shown = lines[:maxLines]
		more = len(lines) - maxLines
	}
	var b strings.Builder
	for i, ln := range shown {
		if len(ln) > 120 {
			ln = ln[:120] + "..."
		}
		if i > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "    %s", ln)
	}
	if more > 0 {
		fmt.Fprintf(&b, "\n    ... (%d more line(s))", more)
	}
	return b.String()
}

func shortDiffSummary(oldText, newText string) string {
	if oldText == newText {
		return "content identical"
	}
	oldLines := strings.Split(oldText, "\n")
	newLines := strings.Split(newText, "\n")
	firstDiff := 0
	for firstDiff < len(oldLines) && firstDiff < len(newLines) && oldLines[firstDiff] == newLines[firstDiff] {
		firstDiff++
	}
	delta := len(newLines) - len(oldLines)
	sign := "+"
	if delta < 0 {
		sign = ""
	}
	return fmt.Sprintf("first change at line %d (%s%d lines)", firstDiff+1, sign, delta)
}
