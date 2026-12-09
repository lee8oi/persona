package main

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Regression for audit latent risk #5: listCommand's "latest=" display must
// use findLatestSession semantics, not raw name-lexicographic max. A legacy
// plain-name file ("zebra.json") sorts above any timestamped name but is not
// the latest session — the ef8bf35 bug class, display-only here.

func captureListOutput(t *testing.T, fn func()) string {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	old := os.Stdout
	os.Stdout = w
	defer func() { os.Stdout = old }()
	fn()
	w.Close()
	var buf strings.Builder
	if _, err := io.Copy(&buf, r); err != nil {
		t.Fatal(err)
	}
	return buf.String()
}

func TestListCommandLatestUsesFindLatest(t *testing.T) {
	root := t.TempDir()
	personas := filepath.Join(root, "personas")
	data := filepath.Join(root, "data")
	if err := os.MkdirAll(personas, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(data, "tester", "sessions"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(personas, "tester.md"),
		[]byte("---\nname: tester\nmodel: m\n---\nsys"), 0o644); err != nil {
		t.Fatal(err)
	}
	writeSessionFile(t, filepath.Join(data, "tester", "sessions"), "2026-12-09-120000.json", nil, 0)
	writeSessionFile(t, filepath.Join(data, "tester", "sessions"), "zebra.json", nil, 2*time.Hour)

	out := captureListOutput(t, func() { listCommand(personas, data) })
	if !strings.Contains(out, "latest=2026-12-09-120000.json") {
		t.Errorf("list output %q must show the timestamped latest, not zebra.json", out)
	}
	if strings.Contains(out, "latest=zebra.json") {
		t.Error("name-lexicographic leak: zebra.json shown as latest")
	}
	if !strings.Contains(out, "sessions=2") {
		t.Errorf("list output %q must count 2 sessions", out)
	}
}
