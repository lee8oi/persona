package main

import (
	"bufio"
	"strings"
	"testing"
)

// ---------------------------------------------------------------------------
// commands.go: scanlnConfirm — reads from the REPL's buffered scanner
// ---------------------------------------------------------------------------

func scannerFrom(lines ...string) *bufio.Scanner {
	return bufio.NewScanner(strings.NewReader(strings.Join(lines, "\n") + "\n"))
}

func TestScanlnConfirmAccepts(t *testing.T) {
	for _, in := range []string{"y", "Y", "yes", "YES", " yes ", "y "} {
		if !scanlnConfirm(scannerFrom(in)) {
			t.Errorf("scanlnConfirm(%q) = false, want true", in)
		}
	}
}

func TestScanlnConfirmDeclines(t *testing.T) {
	for _, in := range []string{"n", "no", "", " nah", "yeah maybe", "1"} {
		if scanlnConfirm(scannerFrom(in)) {
			t.Errorf("scanlnConfirm(%q) = true, want false", in)
		}
	}
}

func TestScanlnConfirmThroughBufferedScanner(t *testing.T) {
	// The bug class this pins: the REPL buffers stdin ahead, so a confirm
	// prompt MUST consume from the same scanner. Simulate: a scanner that
	// has already buffered a full session's input.
	sc := scannerFrom("/rebuild-summary", "y", "/quit")
	if !sc.Scan() { // REPL consumes the command line
		t.Fatal("scanner empty")
	}
	if !scanlnConfirm(sc) { // confirm consumes "y" from the SAME buffered stream
		t.Error("confirm missed piped y after buffered command input — Scanln race regression")
	}
	sc.Scan() // /quit
	if sc.Text() != "/quit" {
		t.Errorf("scanner desynced: %q", sc.Text())
	}
}

func TestScanlnConfirmEOF(t *testing.T) {
	if scanlnConfirm(bufio.NewScanner(strings.NewReader(""))) {
		t.Error("EOF must decline")
	}
}
