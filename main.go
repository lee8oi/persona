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
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
)

// version is the persona binary's version. Bump it when completing a
// meaningful unit of work (a shipped feature or fix); it is compiled in
// and shown by 'persona -version'.
const version = "1.2.0"

// replyCtxReserve is extra num_ctx beyond the prompt budget, left for the
// model's reply so generation does not run into the context limit.
const replyCtxReserve = 2048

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

	if err := validName(personaName); err != nil {
		fmt.Fprintf(os.Stderr, "persona %q: %v\n", personaName, err)
		os.Exit(1)
	}
	p, err := loadPersona(personaFile(personasDir, personaName))
	if err != nil {
		fmt.Fprintf(os.Stderr, "persona %q: %v\n", personaName, err)
		fmt.Fprintf(os.Stderr, "(create it with: persona init %s)\n", personaName)
		os.Exit(1)
	}

	if err := validName(p.Name); err != nil {
		fmt.Fprintf(os.Stderr, "persona %q: front-matter name: %v\n", personaName, err)
		os.Exit(1)
	}

	// num_ctx must cover the prompt budget. Otherwise Ollama silently
	// drops the start of an oversized prompt, system prompt included.
	// When -ctx is unset, ask for the budget plus room for the reply.
	numCtx := *ctxSize
	if numCtx <= 0 {
		numCtx = *budget + replyCtxReserve
	} else if numCtx < *budget {
		fmt.Fprintf(os.Stderr, "[warn] -ctx %d is below -budget %d; raising num_ctx to %d so the prompt is not truncated\n", numCtx, *budget, *budget+replyCtxReserve)
		numCtx = *budget + replyCtxReserve
	}
	a := api{Endpoint: *endpoint, NumCtx: numCtx, Temperature: p.Temperature, HTTPClient: newHTTPClient()}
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
		sessionPath = newSessionPath(dataDir)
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

	if err := adoptSessionLock(sessionPath); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}
	defer func() { heldSession.Unlock() }()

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

		// Enforce the budget before sending, so the outgoing prompt fits
		// and Ollama does not silently drop its start. The pending user
		// message is the latest exchange and is never evicted.
		if err := archiveTrim(sess, sessionPath, *budget, *compact, a, model); err != nil {
			fmt.Fprintf(os.Stderr, "[error] archive append failed: %v\n", err)
			os.Exit(1)
		}

		fmt.Printf("\n%s> ", p.Name)
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		reply, err := streamChat(ctx, a, model, sess.buildPrompt())
		stop()
		fmt.Println()
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v (turn discarded, retry)\n", err)
			sess.Messages = sess.Messages[:len(sess.Messages)-1]
			continue // keep staged injection: the retried send should carry it
		}
		sess.Messages = append(sess.Messages, Message{Role: "assistant", Content: reply})
		sess.Inject = nil // ephemeral: archived excerpts ride one request only

		// Save the completed exchange before compaction, which can take
		// minutes: a Ctrl-C or crash during summarization must not lose it.
		if err := sess.Save(sessionPath); err != nil {
			fmt.Fprintf(os.Stderr, "[error] session save failed: %v\n", err)
			fmt.Fprintln(os.Stderr, "refusing to continue without persistence; exiting (session may be missing the last exchange)")
			os.Exit(1)
		}

		if err := archiveTrim(sess, sessionPath, *budget, *compact, a, model); err != nil {
			fmt.Fprintf(os.Stderr, "[error] archive append failed: %v\n", err)
			os.Exit(1)
		}

		if err := sess.Save(sessionPath); err != nil {
			fmt.Fprintf(os.Stderr, "[error] session save failed: %v\n", err)
			fmt.Fprintln(os.Stderr, "refusing to continue without persistence; exiting (session may be missing the last exchange)")
			os.Exit(1)
		}
	}

	readErr := in.Err()
	if readErr != nil {
		fmt.Fprintf(os.Stderr, "\n[error] input: %v\n", readErr)
	}

	if err := sess.Save(sessionPath); err != nil {
		fmt.Fprintf(os.Stderr, "\n[error] final save failed: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("\nsession saved: %s\n", sessionPath)
	if readErr != nil {
		os.Exit(1)
	}
}

// archiveTrim evicts oldest exchanges until the prompt fits budget, archives
// them, and optionally folds them into the summary. Archive-first: the
// messages are on disk before the trimmed session is saved.
func archiveTrim(sess *Session, sessionPath string, budget int, compact bool, a api, model string) error {
	evicted := sess.trim(budget)
	if len(evicted) == 0 {
		if compact && sess.SummaryPending > 0 {
			catchUpSummary(sess, sessionPath, a, model)
		}
		return nil
	}
	archivePath := archivePathForSession(sess, sessionPath)
	if err := appendArchive(archivePath, evicted, sess.Evicted-len(evicted)); err != nil {
		return err
	}
	sess.Archived = true
	if compact {
		sess.SummaryPending += len(evicted)
		catchUpSummary(sess, sessionPath, a, model)
	}
	fmt.Printf("[context trimmed: %d turns evicted and archived]\n", len(evicted))
	return nil
}

// catchUpSummary summarizes every archived message not yet folded into the
// summary, in chunks, so turns missed by a failed compaction are included
// the next time compaction runs. On failure the previous summary and the
// pending count are kept.
func catchUpSummary(sess *Session, sessionPath string, a api, model string) {
	lines := readArchiveLines(archivePathForSession(sess, sessionPath))
	n := sess.SummaryPending
	if n > len(lines) {
		n = len(lines)
	}
	if n == 0 {
		sess.SummaryPending = 0
		return
	}
	pending := lines[len(lines)-n:]
	msgs := make([]Message, 0, len(pending))
	for _, al := range pending {
		msgs = append(msgs, Message{Role: al.Role, Content: al.Content})
	}
	next, err := summarizeMessages(a, model, msgs, sess.Summary)
	if err != nil {
		fmt.Fprintf(os.Stderr, "\n[warn] compaction failed: %v (keeping previous summary)\n", err)
		return
	}
	sess.Summary = next
	sess.SummaryPending = 0
}
