package main

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ---------------------------------------------------------------------------
// REPL commands and usage
// ---------------------------------------------------------------------------

// handleCommand processes slash commands; returns true when the loop should
// exit. It receives a **Session so that /new can rebind the caller's
// session pointer, and *string for model so that /model can update it.
// The REPL's buffered stdin scanner is passed in so interactive prompts
// (like /rebuild-summary's confirm) consume piped input correctly.
func handleCommand(line string, sessPtr **Session, path *string, model *string, budget *int, dir string, a api, in *bufio.Scanner, exec *ToolExecutor) bool {
	cmd, arg, _ := strings.Cut(strings.TrimPrefix(line, "/"), " ")
	sess := *sessPtr

	switch cmd {

	case "help":
		fmt.Println(`/stats               session statistics
/history [N]         show live messages (last N; default all)
/read <path>        load a workspace file into the conversation
/write <path>       save the last assistant reply to a workspace file
/ls [dir]           list files in the persona's workspace
/recall <terms...>  search archived turns (all terms must match)
/recall -use ...     stage top hits as context for your next message
/summary            show current compaction summary
/rebuild-summary    regenerate the summary from archived turns
/model <name>       switch model mid-conversation
/save <name>        save a session copy and adopt it
/new                clear dialogue, keep persona, fresh session file
/quit               save and exit`)

	case "quit", "exit", "bye":
		return true

	case "stats":
		fmt.Printf("persona: %s   model: %s\nturns: %d   live tokens: ~%d / budget %d\nsummary tokens: ~%d\nfile: %s\n",
			sess.Persona, *model, sess.turnCount(), promptEstimate(sess.buildPrompt()),
			*budget, estimateTokens(sess.Summary), *path)
		if exec != nil {
			fmt.Printf("root: %s\n", exec.RootDir)
		}

	case "ls":
		if exec == nil {
			fmt.Println("(workspace not configured)")
			break
		}
		listing, err := exec.ListDir(strings.TrimSpace(arg))
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			break
		}
		fmt.Println(listing)

	case "read":
		if exec == nil {
			fmt.Println("(workspace not configured)")
			break
		}
		target := strings.TrimSpace(arg)
		if target == "" {
			fmt.Println("usage: /read <path>")
			break
		}
		cleanTarget, cerr := cleanRelPath(target, false)
		if cerr != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", cerr)
			break
		}
		text, nbytes, err := exec.ReadFile(cleanTarget, 0, 0)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			break
		}
		msg := Message{
			Role:    "user",
			Content: fmt.Sprintf("[file: %s]\n%s", cleanTarget, text),
		}
		sess.Messages = append(sess.Messages, msg)
		if err := sess.Save(*path); err != nil {
			fmt.Fprintf(os.Stderr, "[warn] session save failed after /read: %v\n", err)
		}
		fmt.Printf("[loaded %s: %d bytes (~%d tokens) into conversation]\n", cleanTarget, nbytes, messageTokens(msg))

	case "write":
		if exec == nil {
			fmt.Println("(workspace not configured)")
			break
		}
		target := strings.TrimSpace(arg)
		if target == "" {
			fmt.Println("usage: /write <path>")
			break
		}
		reply, ok := sess.lastAssistantContent()
		if !ok {
			fmt.Println("(no assistant reply to write)")
			break
		}
		res, err := exec.WriteFile(target, reply, false)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			break
		}
		fmt.Printf("[%s]\n", res)

	case "recall":
		recallCommand(filepath.Join(filepath.Dir(dir), "archive"), arg, &sess.Inject)

	case "summary":
		if sess.Summary == "" {
			fmt.Println("(no summary yet)")
		} else {
			fmt.Println(sess.Summary)
		}

	case "rebuild-summary":
		// Confirm first: a rebuild is a sequence of LLM calls that can
		// run for minutes on CPU inference and replaces the summary
		// wholesale. Refusal leaves everything untouched. Confirmation
		// must read from the REPL's scanner: the REPL buffers stdin
		// ahead, so fmt.Scanln on os.Stdin races the buffer and misses
		// piped input entirely.
		apath := archivePathForSession(sess, *path)
		lines := readArchiveLines(apath)
		if len(lines) == 0 {
			fmt.Println("(nothing archived for this session; a rebuild needs archived turns)")
			break
		}
		msgs := make([]Message, 0, len(lines))
		for _, al := range lines {
			msgs = append(msgs, al.toMessage())
		}
		nChunks := len(packChunks(msgs))
		fmt.Printf("rebuild summary from %d archived turn(s)? this makes %d model call(s) and may take a while [y/N]: ",
			len(msgs), nChunks)
		if !scanlnConfirm(in) {
			fmt.Println("(rebuild cancelled)")
			break
		}
		newSum, err := rebuildSummary(a, *model, apath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			fmt.Println("(previous summary kept)")
			break
		}
		sess.Summary = newSum
		// Persist at once: a rebuild is minutes of model work, and the
		// final-exit save only runs on a clean quit — a crash or terminal
		// close before the next exchange would otherwise discard it.
		if err := sess.Save(*path); err != nil {
			fmt.Fprintf(os.Stderr, "[error] session save failed after rebuild: %v (summary kept in memory only)\n", err)
			break
		}
		fmt.Println("(summary rebuilt from archive; /summary to view)")

	case "model":
		if arg == "" {
			fmt.Println("usage: /model <name>")
		} else {
			*model = arg
			sess.Model = arg
			// Persist now: otherwise a crash or closed terminal before the
			// next exchange would resume on the previous model.
			if err := sess.Save(*path); err != nil {
				fmt.Fprintf(os.Stderr, "[error] session save failed after /model: %v (switch kept in memory only)\n", err)
			}
			fmt.Printf("switched to %s (history carries over)\n", arg)
		}

	case "save":
		if arg == "" {
			fmt.Println("usage: /save <name>")
		} else if err := validName(arg); err != nil {
			fmt.Fprintf(os.Stderr, "[error] bad save name: %v\n", err)
		} else {
			// Timestamp prefix keeps lexicographic sort chronological:
			// plain <name>.json would sort after all timestamped files
			// and hijack bare "resume latest" forever.
			target := saveCopyPath(dir, arg)
			// The copy keeps the archive it already has, so turns archived
			// before the copy stay visible to /rebuild-summary.
			prevArchive := sess.Archive
			sess.Archive = archiveStem(sess, *path)
			if err := sess.Save(target); err != nil {
				sess.Archive = prevArchive
				fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			} else {
				if err := adoptSessionLock(target); err != nil {
					sess.Archive = prevArchive
					os.Remove(target)
					fmt.Fprintf(os.Stderr, "[error] %v\n", err)
				} else {
					*path = target
					fmt.Printf("saved: %s\n", target)
				}
			}
		}

	case "new":
		// Losslessness invariant: the live dialogue is archived verbatim
		// before the session is discarded. Never rebind with unarchived
		// turns outstanding.
		next := newSessionPath(dir)
		nextLock, err := lockSession(next)
		if err != nil {
			fmt.Fprintf(os.Stderr, "[error] %v\n", err)
			return false
		}
		if len(sess.Messages) > 0 {
			if err := appendArchive(archivePathForSession(sess, *path), sess.Messages, sess.Evicted); err != nil {
				nextLock.Unlock()
				fmt.Fprintf(os.Stderr, "[error] archive append failed: %v\n", err)
				return false // keep the current session; nothing lost
			}
		}
		heldSession.Unlock()
		heldSession = nextLock
		if err := archiveMarker(archivePathForSession(sess, *path), "--- session archived at /new ---"); err != nil {
			fmt.Fprintf(os.Stderr, "[warn] archive marker failed: %v\n", err)
		}
		*sessPtr = &Session{Persona: sess.Persona, Model: *model, System: sess.System}
		*path = next
		fmt.Printf("new session: %s\n", *path)

	case "history":
		limit := len(sess.Messages)
		if n, perr := strconv.Atoi(strings.TrimSpace(arg)); perr == nil && n >= 0 {
			if n < limit {
				limit = n
			}
		} else if arg != "" {
			fmt.Println("usage: /history [N]")
			return false
		}
		start := len(sess.Messages) - limit
		for i := start; i < len(sess.Messages); i++ {
			m := sess.Messages[i]
			switch m.Role {
			case "assistant":
				body := m.Content
				if len(m.ToolCalls) > 0 {
					var calls []string
					for _, tc := range m.ToolCalls {
						calls = append(calls, fmt.Sprintf("%s(%s)", tc.Function.Name, strings.TrimSpace(string(tc.Function.Arguments))))
					}
					note := "[tool_calls: " + strings.Join(calls, ", ") + "]"
					if strings.TrimSpace(body) == "" {
						body = note
					} else {
						body += "\n" + note
					}
				}
				fmt.Printf("--- %s ---\n%s\n", sess.Persona, body)
			case "tool":
				label := "tool"
				if m.ToolName != "" {
					label = "tool: " + m.ToolName
				}
				fmt.Printf("--- %s ---\n%s\n", label, m.Content)
			default:
				fmt.Printf("--- you ---\n%s\n", m.Content)
			}
		}
		if start > 0 {
			fmt.Printf("(%d earlier live turns not shown; use /history <larger-N>)\n", start/2)
		}
		if sess.Evicted > 0 {
			switch {
			case sess.Summary != "":
				fmt.Printf("(%d messages evicted by trimming; see /summary, and archived verbatim for /recall)\n", sess.Evicted)
			case sess.Archived:
				fmt.Printf("(%d messages evicted by trimming; archived verbatim and retrievable via /recall)\n", sess.Evicted)
			default:
				fmt.Printf("(%d messages evicted by trimming before archiving existed; not recoverable)\n", sess.Evicted)
			}
		}

	default:
		fmt.Printf("unknown command: /%s (try /help)\n", cmd)
	}
	return false
}

// scanlnConfirm reads one line from the REPL's scanner and reports whether
// the user answered affirmatively (y/yes, any case). Empty or anything else
// declines.
func scanlnConfirm(in *bufio.Scanner) bool {
	if !in.Scan() {
		return false
	}
	answer := strings.ToLower(strings.TrimSpace(in.Text()))
	return answer == "y" || answer == "yes"
}

// printUsage shows top-level usage and delegates to listCommand.
func printUsage(personasDir, dataRoot string) {
	fmt.Printf(`persona %s - multi-persona Ollama chat wrapper

usage:
  persona                          show this help and list personas
  persona list                     list personas and session counts
  persona init <name>              create a starter persona file
  persona sessions [<name>]        list sessions for a persona (or all)
  persona <name>                   resume the latest session
  persona <name> -new              start a fresh session
  persona <name> -resume <file>    resume a specific session file
                                     (absolute path, cwd-relative path,
                                      or bare filename resolved against
                                      the persona's sessions dir)
  persona <name> -model <tag>      override the persona's model
  persona -version                 print the binary's version

personas:  %s
sessions:  %s

personas:
`, version, personasDir, dataRoot)
	listCommand(personasDir, dataRoot)
}
