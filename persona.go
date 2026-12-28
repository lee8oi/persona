package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ---------------------------------------------------------------------------
// Persona loading
// ---------------------------------------------------------------------------

// Persona is a named system prompt plus inference defaults, loaded from a
// small file with "key: value" front matter above the system prompt.
type Persona struct {
	Name        string
	Model       string
	System      string
	Temperature float64  // 0 = unset, use server default (limits exact-0 tuning)
	Tools       []string // opted-in tool groups: "read", "write"
	Root        string   // sandbox root directory (~ expanded on resolve)
}

// loadPersona parses a persona file: optional front matter delimited by
// "---" lines, followed by the system prompt as free text.
func loadPersona(path string) (*Persona, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	content := strings.TrimPrefix(string(data), "\ufeff")

	header, system := "", strings.TrimSpace(content)
	if strings.HasPrefix(content, "---\n") || strings.HasPrefix(content, "---\r\n") {
		rest := strings.TrimPrefix(strings.TrimPrefix(content, "---\r\n"), "---\n")
		lines := strings.Split(rest, "\n")
		closeAt := -1
		for i, ln := range lines {
			if strings.TrimSuffix(ln, "\r") == "---" {
				closeAt = i
				break
			}
		}
		if closeAt == -1 {
			return nil, fmt.Errorf("unterminated front matter (missing closing ---)")
		}
		header = strings.Join(lines[:closeAt], "\n")
		system = strings.TrimSpace(strings.Join(lines[closeAt+1:], "\n"))
	}

	p := &Persona{}
	for _, line := range strings.Split(header, "\n") {
		line = strings.TrimSuffix(line, "\r")
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, val, ok := strings.Cut(line, ":")
		if !ok {
			fmt.Fprintf(os.Stderr, "warning: %s: ignoring front-matter line %q\n", path, line)
			continue
		}
		key, val = strings.TrimSpace(key), strings.TrimSpace(val)
		switch key {
		case "name":
			if err := validName(val); err != nil {
				return nil, fmt.Errorf("bad name %q: %w", val, err)
			}
			p.Name = val
		case "model":
			p.Model = val
		case "temperature":
			t, perr := strconv.ParseFloat(val, 64)
			if perr != nil {
				return nil, fmt.Errorf("bad temperature %q: %w", val, perr)
			}
			if math.IsNaN(t) || math.IsInf(t, 0) {
				return nil, fmt.Errorf("bad temperature %q: must be a finite number", val)
			}
			p.Temperature = t
		case "tools":
			seen := map[string]bool{}
			for _, part := range strings.Split(val, ",") {
				t := strings.ToLower(strings.TrimSpace(part))
				if t == "" {
					continue
				}
				if t != "read" && t != "write" {
					fmt.Fprintf(os.Stderr, "warning: %s: unknown tool %q (supported: read, write)\n", path, t)
					continue
				}
				if !seen[t] {
					seen[t] = true
					p.Tools = append(p.Tools, t)
				}
			}
		case "root":
			p.Root = val
		default:
			fmt.Fprintf(os.Stderr, "warning: %s: unknown front-matter key %q\n", path, key)
		}
	}
	if p.Name == "" {
		base := filepath.Base(path)
		p.Name = strings.TrimSuffix(base, filepath.Ext(base))
	}
	if p.Model == "" {
		return nil, fmt.Errorf("persona must set 'model:' in front matter")
	}
	p.System = system
	return p, nil
}

// personaFile returns the persona definition path for name. The .md file
// wins; a .txt file is used when no .md exists, so personas that list
// shows can also be opened.
func personaFile(personasDir, name string) string {
	md := filepath.Join(personasDir, name+".md")
	if _, err := os.Stat(md); err == nil {
		return md
	}
	txt := filepath.Join(personasDir, name+".txt")
	if _, err := os.Stat(txt); err == nil {
		return txt
	}
	return md
}

// ---------------------------------------------------------------------------
// Persona subcommands
// ---------------------------------------------------------------------------

// listCommand prints every persona with its model and session count.
func listCommand(personasDir, dataRoot string) {
	entries, err := os.ReadDir(personasDir)
	if err != nil {
		fmt.Printf("(no personas yet — create one with: persona init <name>)\n")
		return
	}
	for _, e := range entries {
		if e.IsDir() || (!strings.HasSuffix(e.Name(), ".md") && !strings.HasSuffix(e.Name(), ".txt")) {
			continue
		}
		p, perr := loadPersona(filepath.Join(personasDir, e.Name()))
		if perr != nil {
			fmt.Fprintf(os.Stderr, "skipping %s: %v\n", e.Name(), perr)
			continue
		}
		sdir := filepath.Join(dataRoot, p.Name, "sessions")
		n := 0
		latestPath, _ := findLatestSession(sdir)
		latest := ""
		if latestPath != "" {
			latest = filepath.Base(latestPath)
		}
		if ents, serr := os.ReadDir(sdir); serr == nil {
			for _, se := range ents {
				if !se.IsDir() && strings.HasSuffix(se.Name(), ".json") {
					n++
				}
			}
		}
		fmt.Printf("  %-16s model=%-18s sessions=%d", p.Name, p.Model, n)
		if latest != "" {
			fmt.Printf("  latest=%s", latest)
		}
		fmt.Println()
	}
}

// initCommand writes a starter persona file.
func initCommand(name, personasDir string) {
	if err := validName(name); err != nil {
		fmt.Fprintf(os.Stderr, "invalid persona name: %v\n", err)
		os.Exit(1)
	}
	path := filepath.Join(personasDir, name+".md")
	if _, err := os.Stat(path); err == nil {
		fmt.Fprintf(os.Stderr, "already exists: %s\n", path)
		os.Exit(1)
	}
	if err := os.MkdirAll(personasDir, 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	tmpl := "---\nname: " + name + "\nmodel: qwen3:8b\ntemperature: 0.8\n---\n\n" +
		"You are ... Describe this persona's identity, voice, knowledge, and rules here.\n"
	if err := os.WriteFile(path, []byte(tmpl), 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("created: %s\n", path)
	fmt.Printf("next: edit the file (system prompt + front matter), then run 'persona %s'\n", name)
}

// createCommand writes a persona file from a system prompt read from stdin
// (interactive when the terminal is attached; piped otherwise), with
// -model and -temperature overrides and an optional -edit pass through
// $EDITOR. Completes the original spec where init only laid down a
// template.
func createCommand(name, personasDir, modelFlag, tempFlag string, edit bool) {
	if err := validName(name); err != nil {
		fmt.Fprintf(os.Stderr, "invalid persona name: %v\n", err)
		os.Exit(1)
	}
	path := filepath.Join(personasDir, name+".md")
	if _, err := os.Stat(path); err == nil {
		fmt.Fprintf(os.Stderr, "already exists: %s\n", path)
		os.Exit(1)
	}
	if err := os.MkdirAll(personasDir, 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	// Interactive stdin prompt (TTY) or a piped prompt; Ctrl-D ends input.
	stat, _ := os.Stdin.Stat()
	if stat != nil && stat.Mode()&os.ModeCharDevice != 0 {
		fmt.Printf("Enter the system prompt for %q (end with Ctrl-D):\n", name)
	}
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1024*1024), 8*1024*1024)
	var lines []string
	for in.Scan() {
		lines = append(lines, in.Text())
	}
	if err := in.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "error reading stdin: %v\n", err)
		os.Exit(1)
	}
	system := strings.TrimSpace(strings.Join(lines, "\n"))
	if system == "" {
		fmt.Fprintln(os.Stderr, "error: empty system prompt (nothing to create)")
		os.Exit(1)
	}

	var b strings.Builder
	b.WriteString("---\n")
	b.WriteString("name: " + name + "\n")
	b.WriteString("model: " + modelFlag + "\n")
	if tempFlag != "" {
		if _, perr := strconv.ParseFloat(tempFlag, 64); perr != nil {
			fmt.Fprintf(os.Stderr, "error: bad temperature %q: %v\n", tempFlag, perr)
			os.Exit(1)
		}
		b.WriteString("temperature: " + tempFlag + "\n")
	}
	b.WriteString("---\n\n")
	b.WriteString(system)
	b.WriteString("\n")

	if err := os.WriteFile(path, []byte(b.String()), 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("created: %s\n", path)

	if edit {
		editor := os.Getenv("EDITOR")
		if editor == "" {
			editor = "vi"
		}
		cmd := exec.Command(editor, path)
		cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			fmt.Fprintf(os.Stderr, "[warn] editor exited with %v; file kept: %s\n", err, path)
		}
	}
	fmt.Printf("next: run 'persona %s' to start chatting\n", name)
}

// sessionsCommand lists a persona's session files, newest first, with turn
// counts and a one-line preview of each conversation's first user message.
// With no argument, iterates every persona.
func sessionsCommand(personasDir, dataRoot, name string) {
	if name != "" {
		if err := validName(name); err != nil {
			fmt.Fprintf(os.Stderr, "invalid persona name: %v\n", err)
			os.Exit(1)
		}
	}
	if name != "" {
		p, err := loadPersona(personaFile(personasDir, name))
		if err != nil {
			fmt.Fprintf(os.Stderr, "persona %q: %v\n", name, err)
			os.Exit(1)
		}
		sessionsCommandOne(p, dataRoot)
		return
	}

	entries, err := os.ReadDir(personasDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "(no personas yet — create one with: persona init <name>)\n")
		return
	}
	for _, e := range entries {
		if e.IsDir() || (!strings.HasSuffix(e.Name(), ".md") && !strings.HasSuffix(e.Name(), ".txt")) {
			continue
		}
		p, perr := loadPersona(filepath.Join(personasDir, e.Name()))
		if perr != nil {
			fmt.Fprintf(os.Stderr, "skipping %s: %v\n", e.Name(), perr)
			continue
		}
		sessionsCommandOne(p, dataRoot)
	}
}

// sessionsCommandOne prints the session listing for one loaded persona.
func sessionsCommandOne(p *Persona, dataRoot string) {
	sdir := filepath.Join(dataRoot, p.Name, "sessions")
	entries, err := os.ReadDir(sdir)
	if err != nil {
		fmt.Printf("%s — no sessions\n", p.Name)
		return
	}

	// Sort by the leading filename timestamp when present (ISO-style
	// prefixes used by this program and /save copies), falling back to
	// modification time for legacy plain-name files. Plain names have no
	// parseable timestamp, so mtime is the best chronological signal we
	// have; it is only consulted as a tiebreak within that group because
	// timestamped files dominate the sort key.
	var names []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
			names = append(names, e.Name())
		}
	}
	if len(names) == 0 {
		fmt.Printf("%s — no sessions\n", p.Name)
		return
	}

	info := make(map[string]os.FileInfo, len(names))
	for _, e := range entries {
		if fi, err := e.Info(); err == nil {
			info[e.Name()] = fi
		}
	}
	sortKey := func(name string) (time.Time, bool) {
		stem := strings.TrimSuffix(name, filepath.Ext(name))
		// Leading timestamp: both plain (2006-01-02-150405.json) and
		// /save copies (2006-01-02-150405-<name>.json) carry the same
		// 17-byte ISO-style prefix.
		if len(stem) >= 17 {
			if t, err := time.Parse("2006-01-02-150405", stem[:17]); err == nil {
				return t, true
			}
		}
		if fi, ok := info[name]; ok {
			return fi.ModTime(), false
		}
		return time.Time{}, false
	}
	sort.Slice(names, func(i, j int) bool {
		ti, iok := sortKey(names[i])
		tj, jok := sortKey(names[j])
		if iok != jok {
			return iok // parsed-timestamp files sort before mtime-only files
		}
		if !ti.Equal(tj) {
			return ti.After(tj) // descending: newest first
		}
		if iok {
			ni := sessionNano(strings.TrimSuffix(names[i], filepath.Ext(names[i])))
			nj := sessionNano(strings.TrimSuffix(names[j], filepath.Ext(names[j])))
			if ni != nj {
				return ni > nj
			}
		}
		return names[i] > names[j]
	})

	fmt.Printf("%s — %d session%s\n", p.Name, len(names), plural(len(names)))
	for _, name := range names {
		path := filepath.Join(sdir, name)
		s, err := LoadSession(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "  %s: unreadable (%v)\n", name, err)
			continue
		}
		fmt.Printf("  %-32s %3d turns   %s\n", name, len(s.Messages)/2, preview(s))
	}
}

// preview extracts a flattened, truncated first-user-message summary.
func preview(s *Session) string {
	for _, m := range s.Messages {
		if m.Role != "user" {
			continue
		}
		text := strings.Join(strings.Fields(m.Content), " ") // collapse whitespace/newlines
		const width = 50
		if len(text) > width {
			trunc := []rune(text[:width])
			return string(trunc) + "…"
		}
		return "\"" + text + "\""
	}
	return "(no user message)"
}

// plural returns "" or "s" for count.
func plural(n int) string {
	if n == 1 {
		return ""
	}
	return "s"
}
