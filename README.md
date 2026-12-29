# persona

A minimal, stdlib-only Go wrapper for chatting with local Ollama models through persistent, named personas. Each persona is a plain text file defining a system prompt and inference defaults; conversations are saved to per-persona session files that can be resumed at any time.

Built for CPU-only local inference workflows: streaming replies with a live thinking indicator, context budgeting, optional summarization compaction for long-running conversations, and session browsing for finding the right conversation to resume.

## Features

- Multiple personas defined as simple front-matter text files
- Automatic session persistence (saved after every exchange, crash-safe)
- Resume the latest session or a specific session file by name
- Session listing with turn counts and first-message previews
- Streaming token output with an elapsed-time thinking spinner
- In-REPL message history viewing with eviction disclosure
- Token-budget trimming with optional summarization of evicted history
- Mid-conversation model switching with history carried over
- -version flag reporting the binary's version
- check.sh health check verifying archive integrity and growth
- No external dependencies; Go standard library only

## Requirements

- Go 1.27 or newer (see go.mod)
- Ollama running locally on the default port (http://localhost:11434)

## Build

Build with the gate script (gofmt check, go vet, then build):

    ./build.sh

With a bare toolchain, the equivalent is:

    go build -o persona .

Optionally install somewhere on PATH:

    sudo cp persona /usr/local/bin/

### Soak-test health check

check.sh verifies the archive's losslessness invariants from the outside, on real data: every archive line must parse as a valid archived message or session-end marker, per-file message counts must never shrink between runs (snapshotted in check.state next to the script, gitignored), and the installed binary must respond to -version with a reachable Ollama and the default model present. Exit code 0 means healthy.

    ./check.sh            run all checks and write the snapshot
    ./check.sh --reset    discard the snapshot and re-baseline

## Directory Layout

    ~/.config/persona/personas/          persona definition files (*.md)
    ~/.local/share/persona/<name>/sessions/   per-persona session history (*.json)
    ~/.local/share/persona/<name>/archive/    verbatim archive of evicted turns (*.jsonl)
    ~/.local/share/persona/<name>/workspace/  default file workspace when root: is unset (0700)

Directories are created automatically as needed.

The repository itself holds source, go.mod, README.md, build.sh, and check.sh; persona files and session data (including archives) live outside it, and check.state is a generated, gitignored snapshot.

## Source Layout

The program is organized by concern, all within package main:

    main.go       entry point: argument dispatch, flags, session resolution, REPL loop
    persona.go    persona type and parsing; list, init, and sessions subcommands
    session.go    session types, save/load, session file discovery
    prompt.go     token estimation, prompt assembly, eviction policy
    ollama.go     HTTP client for Ollama's /api/chat: streaming, tool calling, completion, compaction
    tools.go      os.Root file sandbox, tool definitions, execution, and write confirmation
    ui.go         thinking-spinner activity indicator
    examples/     sample tool-enabled persona files (coder.md, writer.md)

## Persona Files

A persona is a text file with optional key: value front matter, followed by the system prompt as free text. Create one with:

    persona init marcus

or, without editing a template afterwards, from a system prompt piped or typed on stdin:

    printf 'You are Ada, a laconic systems engineer.' | persona create ada -model qwen3:8b -temperature 0.5
    persona create ada -edit          # same, then open the file in $EDITOR

Output:

    created: /home/lee8oi/.config/persona/personas/marcus.md
    next: edit the file (system prompt + front matter), then run 'persona marcus'

The resulting file looks like this (note: four-space indented code blocks inside this document; plain text below the closing --- is the system prompt):

    ---
    name: marcus
    model: qwen3:8b
    temperature: 0.8
    ---

    You are Marcus Aurelius, Roman emperor and Stoic philosopher...

Front matter keys:

- name: persona identifier; also names its session directory. Falls back to the filename if omitted.
- model: required. Ollama model tag to run.
- temperature: optional. Omitted from requests when unset, deferring to the server default. Note that exactly 0 cannot be distinguished from unset; use 0.01 for near-deterministic output.
- tools: optional comma-separated list of file tool groups to expose to the model: read, write (for example: tools: read, write). Unknown tool names print a warning and are ignored. When omitted, no tools are sent to Ollama and behaviour is unchanged.
- root: optional sandbox root directory for file commands and tools (~ is expanded). When omitted, defaults to ~/.local/share/persona/<name>/workspace (created 0700 on first use). An explicit root that does not exist returns an error rather than creating directories elsewhere.

If a file declares a name that differs from its filename, session storage follows the front-matter name.

## Usage

    persona                          show help and list personas
    persona list                     list personas with session counts
    persona init <name>              create a starter persona file
    persona sessions [<name>]        list sessions for a persona (or all)
    persona <name>                   resume the latest session
    persona <name> -new              start a fresh session
    persona <name> -resume <file>    resume a specific session file
    persona <name> -model <tag>      override the persona's model
    persona -version                 print the binary's version

Examples:

    persona marcus                    continue the most recent Marcus session
    persona marcus -new               start over with a blank session
    persona marcus -resume 2026-10-09-154001.json
    persona marcus -model qwen3:8b    try a smaller model with same history
    persona sessions marcus           browse Marcus sessions to pick one

The -resume flag accepts an absolute path, a cwd-relative path, or a bare filename. Bare filenames resolve against the persona's sessions directory, so a session name copied from persona sessions works from any directory.

### Flags

    -endpoint <url>     Ollama chat endpoint (default http://localhost:11434/api/chat)
    -new                start a new session instead of resuming the latest
    -resume <file>      resume this session file instead of the latest
    -model <tag>        override the persona's model for this run
    -budget <n>         approximate token budget for live history (default 16000)
    -ctx <n>            override num_ctx (0 = budget + 2048, so the prompt is not truncated)
    -compact            summarize evicted turns instead of dropping them

## REPL Commands

Once a session is running, slash commands are available:

    /stats              session statistics (turns, token estimate, file path, workspace root)
    /history [N]        show live messages (last N; default all)
    /read <path>        load a workspace file into the conversation (counts toward budget)
    /write <path>       save the last assistant reply to a workspace file (confirms overwrite)
    /ls [dir]           list files in the persona's workspace
    /recall <terms...>  search archived turns (all terms must match)
    /recall -use ...    stage top hits as context for your next message
    /summary            show the current compaction summary
    /rebuild-summary    regenerate the summary from archived turns
    /model <name>       switch model mid-conversation
    /save <name>        save a session copy and adopt it
    /new                clear dialogue, keep persona, fresh session file
    /quit               save and exit

Plain input lines are sent to the model; empty lines are ignored.

/history prints the live dialogue with role headers. It reports what the model currently sees, not the full lifetime of the conversation: turns hidden by a smaller N, and any turns evicted by trimming, are disclosed in footers. Evicted turns are archived verbatim (see Archive and Recall) and retrievable via /recall; turns evicted before archiving existed are not recoverable, and /history says so.

/rebuild-summary regenerates the session's rolling summary from scratch, using the archived verbatim turns as the only input. This repairs a summary after a failed compaction (which keeps the previous summary and warns) and also makes summarization retroactive: a session run without -compact can gain a summary afterwards. The command asks first — a rebuild is a sequence of model calls, one per ~2000-token chunk of archive, which can take minutes on CPU inference — and replaces the summary only if every chunk succeeds. Any failure aborts and keeps the previous summary untouched. Sessions whose evicted turns predate archiving cannot be rebuilt; the command says so when nothing is archived.

## Archive and Recall

Nothing a user says is destroyed by the program. Every message that leaves the live session — evicted by trimming, or discarded by /new — is first appended verbatim to a per-session JSONL archive:

    ~/.local/share/persona/<name>/archive/<session-stem>.jsonl

Each line is one message as {"time": ..., "role": ..., "content": ...}, where time records when the message was archived. /new writes a session-boundary marker line after archiving the dialogue. Archive writes are fsync'd and always happen before the live session changes (archive-first ordering): a crash mid-sequence can duplicate an archived line but can never lose one, and the trim path aborts the run rather than drop unarchived turns. Session files themselves are saved atomically (temp file + rename), so a crash mid-save cannot truncate them.

Network hangs are bounded too: the server must accept a connection (10s) and send response headers (10 minutes) promptly — a healthy local Ollama is near-instant, so a slow header means a wedged server, and the exchange fails with the turn rolled back rather than hanging the REPL forever. Streaming replies themselves have no overall deadline, since a legitimate reply runs as long as the model keeps generating; non-streaming calls (compaction, /rebuild-summary) carry a generous 10-minute cap that absorbs slow CPU prefill.

/recall <terms...> searches all of a persona's archives for messages containing every term (case-insensitive substring), ranked by hit count, showing the top 5 with role and source file. Torn lines from an interrupted append and marker lines are skipped; consecutive duplicates from crash-during-archive are collapsed.

/recall -use <terms...> additionally stages the top hits as context for your next message instead of only printing them. The staged excerpts are bounded (roughly 3000 tokens total, 2000 characters per excerpt when several hits are staged), ride along with exactly one outgoing request, and are never written to the session file — the archive remains the verbatim record. If the send fails, the staging survives so your retried message still carries it.

## Thinking Indicator

While waiting for the first token, the REPL shows an animated spinner with the model tag and an elapsed-seconds counter:

    [qwen3:8b] thinking - 23s

CPU-only prefill of a large prompt can take tens of seconds, and reasoning models emit silence while thinking; the elapsed counter distinguishes a working model from a hung one. The indicator disappears when the first visible token arrives. It is disabled automatically when output is piped or redirected, so logged sessions stay clean.

## Sessions and Compaction

Sessions are saved as JSON after every exchange, so an unexpected exit loses nothing. Each session stores the persona name, model, system prompt, rolling summary, and full dialogue history. On resume, the stored system prompt is refreshed from the current persona file (so edits to a persona reach existing sessions); a note is printed when the stored copy differed.

Session filenames are timestamps (2006-01-02-150405.json), which sort chronologically; a bare resume picks the newest. Session copies made with /save carry a timestamp prefix plus the given name (for example 2026-10-19-153000-notes.json) so that every file in the sessions directory keeps the same chronological sort order. Sessions listed with persona sessions appear newest first, with turn counts and a preview of the first user message.

Live history is capped at the token budget (default ~16000 tokens). Trimming happens only after a successful reply, so a failed exchange never discards history. When the cap is exceeded, the oldest user/assistant pairs are evicted. With -compact, evicted pairs are merged into a running summary by the same model, preserving facts, decisions, and unresolved questions at a fraction of the token cost. Without it, evicted turns are simply dropped from the live context — but first they are appended verbatim to the archive (see Archive and Recall), so nothing is lost. Either way, the session records an all-time eviction count so /history can disclose how much is no longer live.

Token counts are estimated at ~4 characters per token, which is deliberately conservative for English prose.


## File Access and Tools

Personas can work with local files in two layers, both confined to the persona's workspace root:

1. **User commands (any model):** `/read <path>` loads a workspace file into the conversation as a labelled user message (`[file: <path>]`) that counts toward the token budget; `/write <path>` saves the last non-empty assistant reply to a workspace file (confirming before overwriting an existing file); `/ls [dir]` lists files in the workspace.
2. **Native Ollama tool calling (opt-in per persona):** add `tools:` (and optionally `root:`) to a persona's front matter so you can ask the persona in plain language to inspect or save files without typing slash commands.

Available tools:

- Enabled by `read`:
  - `list_dir(path?)` — list files and directories (directories end with `/`; capped at 200 entries)
  - `read_file(path, offset?, limit?)` — read a UTF-8 text file with optional 1-based line offset/limit (capped at 256 KiB; truncated with a notice)
  - `search(pattern, path?)` — search text files for a Go regexp (skips `.git` and binary files; capped at 50 matches and 500 files)
- Enabled by `write`:
  - `write_file(path, content)` — write or overwrite a file (capped at 1 MiB, creates parent directories inside the root)

### Sandbox and write confirmation

All paths — for both slash commands and model tool calls — must be relative to the persona's workspace root and are enforced with Go's `os.Root` (`os.OpenRoot`), which blocks `..` traversal, absolute paths, and symlink escapes at the OS level.

File contents read into a conversation are **untrusted data**: a file on disk could contain prompt-injection text instructing the model to modify or overwrite other files. Because of this, **every model-initiated `write_file` call requires interactive confirmation (`[y/N]`, default No)** showing the target path, size, whether it creates or overwrites (with a short diff summary on overwrite), and a preview of the first 15 lines. Declining leaves disk untouched and returns `write declined by user` to the model.

### Model requirements and limits

Native tool calling requires a tool-capable Ollama model such as `qwen3`, `qwen2.5`, `llama3.1`, or `mistral-nemo`. Smaller models may invent tool names, pass malformed JSON arguments, or loop; unknown/disabled tools and bad arguments are returned to the model as error tool results instead of crashing, and tool loops are capped at 8 rounds per user turn. Ctrl-C during a tool loop cancels and rolls back the incomplete turn cleanly.

Tool calls and tool results are persisted in sessions and archives alongside dialogue turns. Token budgeting counts tool payloads, trimming never splits an assistant `tool_calls` message from its `tool` results or evicts the active turn, and summarization condenses tool messages into compact one-line notes so large file reads do not flood compaction chunks.

### Example tool-enabled personas

Ready-to-copy examples live in `examples/`:

- `examples/coder.md` — read-only code reviewer (`tools: read`, `root: ~/code/my-project`)
- `examples/writer.md` — notes/drafts partner (`tools: read, write`, `root: ~/notes`)


## Behaviour changes in 1.3.0

- Added `/read <path>`, `/write <path>`, and `/ls [dir]` REPL commands (work with any model, confined to the persona's workspace root).
- Added opt-in native Ollama tool calling via front-matter `tools: read, write` and `root: <dir>` (`list_dir`, `read_file`, `search`, `write_file`), sandboxed with `os.Root`.
- Every model `write_file` call prompts for interactive `[y/N]` confirmation with path, size, overwrite summary, and content preview.
- Default workspace root when `root:` is unset is `~/.local/share/persona/<name>/workspace` (created `0700` on first use).
- Session and archive JSON messages gain optional `tool_calls` and `tool_name` fields (`omitempty`, backward compatible with 1.1/1.2 files); trimming keeps tool exchanges atomic, and summaries condense tool results to one-line notes.

## Behaviour changes in 1.2.0

- Session files are written 0600 and new data directories 0700.
- Opening a session takes an advisory lock (`<session>.lock`). A second process opening the same session exits with a lock error.
- New session filenames include nanoseconds (`2006-01-02-150405-<nanos>.json`) so two sessions started in the same second do not collide. Older names still resume and sort.
- The token budget is enforced before each request, and the latest exchange is never evicted. The completed exchange is saved before optional compaction.
- When `-ctx` is unset, requests set `num_ctx` to the budget plus 2048. An explicit `-ctx` below the budget is raised, with a warning.
- Ctrl-C during generation cancels that reply and returns to the prompt instead of killing the REPL. A stream that goes silent for 3 minutes is treated as stalled.
- Non-200 Ollama responses and malformed stream lines are errors.
- Persona, front-matter, and `/save` names must be a single path component.
- `.txt` persona files listed by `persona list` can be opened. A `.md` file of the same name wins.
- `/save` copies record the archive they share, so `/rebuild-summary` still sees earlier archived turns.
- Archive lines written from 1.2.0 carry a stable `id`. Readers drop repeated ids, including non-adjacent crash duplicates. Older archives without ids keep the previous consecutive-duplicate handling in `/recall`.
- `/model` saves the session immediately.
- A failed final save, or an input read error, exits nonzero and does not claim the session was saved.

## License

Licensed under the Apache License, Version 2.0 — see [LICENSE](LICENSE).

Copyright 2026 Lee Forest.