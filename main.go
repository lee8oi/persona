// Package main implements "persona": a minimal, stdlib-only Ollama chat
// wrapper supporting multiple personas defined as small text files, with
// persistent per-persona sessions, streaming replies, token-budget
// trimming, and optional summarization compaction.
//
// Layout:
//
//	~/.config/persona/personas/*.md              persona definitions
//	~/.local/share/persona/<name>/sessions/*.json per-persona history
//
// Usage:
//
//	persona                          show help and list personas
//	persona list                     list personas with session counts
//
//	persona init <name>              create a starter persona file
//
//	persona create <name>            create a persona from a stdin system prompt
//	                                  flags: -model <tag>, -temperature <t>, -edit
//	persona sessions [<name>]        list sessions for a persona (or all)
//	persona <name>                   resume the latest session
//	persona <name> -new              start a fresh session
//	persona <name> -resume <file>    resume a specific session file
//	persona <name> -model <tag>      override the persona's model
//	persona -version                 print the binary's version
//
// Session files may be resumed by absolute path, cwd-relative path, or bare
// filename (resolved against the persona's sessions directory).
//
// REPL commands: /help /stats /history /recall /summary /rebuild-summary
// /model /save /new /quit
package main

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// version is the persona binary's version. Bump it when completing a
// meaningful unit of work (a shipped feature or fix); it is compiled in
// and shown by 'persona -version'.
const version = "1.0.10"

func main() {
	home, _ := os.UserHomeDir()
	personasDir := filepath.Join(home, ".config", "persona", "personas")
	dataRoot := filepath.Join(home, ".local", "share", "persona")

	args := os.Args[1:]
	if len(args) == 0 {
		printUsage(personasDir, dataRoot)
		return
	}
	switch args[0] {
	case "help", "-h", "--help":
		printUsage(personasDir, dataRoot)
		return
	case "-version", "--version":
		fmt.Println(version)
		return
	case "list":
		listCommand(personasDir, dataRoot)
		return
	case "init":
		if len(args) < 2 {
			fmt.Fprintln(os.Stderr, "usage: persona init <name>")
			os.Exit(1)
		}
		initCommand(args[1], personasDir)
		return
	case "create":
		if len(args) < 2 {
			fmt.Fprintln(os.Stderr, "usage: persona create <name> [-model tag] [-temperature t] [-edit]")
			os.Exit(1)
		}
		cfs := flag.NewFlagSet("persona create", flag.ExitOnError)
		cModel := cfs.String("model", "qwen3:8b", "model tag for the persona")
		cTemp := cfs.String("temperature", "", "sampling temperature (omit for server default)")
		cEdit := cfs.Bool("edit", false, "open $EDITOR on the created file")
		cfs.Parse(args[2:])
		createCommand(args[1], personasDir, *cModel, *cTemp, *cEdit)
		return
	case "sessions":
		if len(args) > 2 {
			fmt.Fprintln(os.Stderr, "usage: persona sessions [<name>]")
			os.Exit(1)
		}
		name := ""
		if len(args) == 2 {
			name = args[1]
		}
		sessionsCommand(personasDir, dataRoot, name)
		return
	}

	personaName := args[0]
	fs := flag.NewFlagSet("persona "+personaName, flag.ExitOnError)
	endpoint := fs.String("endpoint", "http://localhost:11434/api/chat", "Ollama chat endpoint")
	newSess := fs.Bool("new", false, "start a new session instead of resuming the latest")
	resume := fs.String("resume", "", "resume this session file instead of the latest")
	modelFlag := fs.String("model", "", "override the persona's model for this run")
	budget := fs.Int("budget", 16000, "approximate token budget for live history")
	ctxSize := fs.Int("ctx", 0, "override num_ctx (0 = model default)")
	compact := fs.Bool("compact", false, "summarize evicted turns instead of dropping them")
	fs.Parse(args[1:])

	p, err := loadPersona(filepath.Join(personasDir, personaName+".md"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "persona %q: %v\n", personaName, err)
		fmt.Fprintf(os.Stderr, "(create it with: persona init %s)\n", personaName)
		os.Exit(1)
	}

	a := api{Endpoint: *endpoint, NumCtx: *ctxSize, Temperature: p.Temperature, HTTPClient: newHTTPClient()}
	model := p.Model
	if *modelFlag != "" {
		model = *modelFlag
	}

	dataDir := filepath.Join(dataRoot, p.Name, "sessions")

	var sess *Session
	var sessionPath string
	resumed := false

	if *resume != "" {
		sess, err = LoadSession(resolveSessionPath(*resume, dataDir))
		if err != nil {
			fmt.Fprintf(os.Stderr, "failed to load session: %v\n", err)
			os.Exit(1)
		}
		sessionPath = resolveSessionPath(*resume, dataDir)
		resumed = true
	} else if !*newSess {
		if latest, ok := findLatestSession(dataDir); ok {
			sess, err = LoadSession(latest)
			if err != nil {
				fmt.Fprintf(os.Stderr, "failed to load latest session: %v\n", err)
				os.Exit(1)
			}
			sessionPath = latest
			resumed = true
		}
	}
	if sess == nil {
		sess = &Session{Persona: p.Name, Model: model, System: p.System}
		sessionPath = filepath.Join(dataDir, time.Now().Format("2006-01-02-150405")+".json")
	}
	if *modelFlag == "" && sess.Model != "" {
		model = sess.Model // honor the session's recorded model unless overridden
	}

	// Persona files are the source of truth for the system prompt: refresh
	// resumed sessions from the current file so edits to marcus.md (etc.)
	// reach existing sessions instead of freezing the stored copy. A note
	// is printed only when the stored prompt actually differed, so silent
	// agreement costs nothing.
	if resumed {
		if sess.System != p.System {
			fmt.Printf("[note] system prompt refreshed from persona file (stored copy was different)\n")
		}
		sess.System = p.System
		// Backfill the owning persona for legacy session files that
		// predate the persona field (persisted on the next save), so
		// /history renders proper turn headers instead of blanks.
		if sess.Persona == "" {
			sess.Persona = p.Name
		}
	}

	if resumed {
		fmt.Printf("persona %s, resuming %s (%d turns)\n", p.Name, filepath.Base(sessionPath), len(sess.Messages)/2)
	} else {
		fmt.Printf("persona %s, new session\n", p.Name)
	}
	fmt.Printf("model: %s   budget: ~%d tokens   compact: %v   (/help for commands)\n",
		model, *budget, *compact)

	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1024*1024), 8*1024*1024) // allow large pastes

	running := true
	for running {
		fmt.Print("\nyou> ")
		if !in.Scan() {
			break
		}
		line := strings.TrimSpace(in.Text())

		if line == "" {
			continue
		}

		if strings.HasPrefix(line, "/") {
			running = !handleCommand(line, &sess, &sessionPath, &model, budget, dataDir, a, in)
			continue
		}

		sess.Messages = append(sess.Messages, Message{Role: "user", Content: line})

		fmt.Printf("\n%s> ", p.Name)
		reply, err := streamChat(a, model, sess.buildPrompt())
		fmt.Println()
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v (turn discarded, retry)\n", err)
			sess.Messages = sess.Messages[:len(sess.Messages)-1]
			continue // keep staged injection: the retried send should carry it
		}
		sess.Messages = append(sess.Messages, Message{Role: "assistant", Content: reply})
		sess.Inject = nil // ephemeral: archived excerpts ride one request only

		// Trim (and optionally compact) only after a successful reply, so
		// a failed exchange never evicts history or summarizes into a
		// dead server. The outgoing request may exceed budget by one
		// exchange; corrected on the following turn.
		evicted := sess.trim(*budget)
		if len(evicted) > 0 {
			// Losslessness invariant: archive before the messages leave
			// the live session. Archive-first ordering means a crash here
			// can duplicate lines, never lose them.
			archivePath := archivePathFor(sessionPath)
			if err := appendArchive(archivePath, evicted); err != nil {
				fmt.Fprintf(os.Stderr, "[error] archive append failed: %v\n", err)
				os.Exit(1) // refuse to drop unarchived turns
			}
			sess.Archived = true
			if *compact {
				sess.Summary = summarize(a, model, evicted, sess.Summary)
			}
			fmt.Printf("[context trimmed: %d turns evicted and archived]\n", len(evicted))
		}

		if err := sess.Save(sessionPath); err != nil {
			fmt.Fprintf(os.Stderr, "[error] session save failed: %v\n", err)
			fmt.Fprintln(os.Stderr, "refusing to continue without persistence; exiting (session may be missing the last exchange)")
			os.Exit(1)
		}
	}

	if err := sess.Save(sessionPath); err != nil {
		fmt.Fprintf(os.Stderr, "[error] final save failed: %v\n", err)
	}
	fmt.Printf("\nsession saved: %s\n", sessionPath)
}
