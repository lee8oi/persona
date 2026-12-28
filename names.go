package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// validName checks that name is a single safe path component: non-empty,
// not "." or "..", and containing no path separators. Persona names,
// front-matter names, and /save names all become file or directory names,
// so one validator keeps any of them from escaping the data directory.
func validName(name string) error {
	if name == "" {
		return fmt.Errorf("name is empty")
	}
	if name == "." || name == ".." {
		return fmt.Errorf("invalid name %q", name)
	}
	if strings.ContainsAny(name, "/\\") || strings.ContainsRune(name, 0) {
		return fmt.Errorf("invalid name %q: must be a single path component", name)
	}
	if filepath.Base(name) != name {
		return fmt.Errorf("invalid name %q: must be a single path component", name)
	}
	return nil
}

// newSessionPath picks an unused session filename in dir. The name keeps
// the 17-character timestamp prefix that session discovery parses, and adds
// nanoseconds so two sessions created in the same second do not collide.
// If the candidate already exists, a numeric suffix is tried.
func newSessionPath(dir string) string {
	now := time.Now()
	base := fmt.Sprintf("%s-%09d", now.Format("2006-01-02-150405"), now.Nanosecond())
	for i := 0; i < 10000; i++ {
		name := base + ".json"
		if i > 0 {
			name = fmt.Sprintf("%s-%d.json", base, i+1)
		}
		path := filepath.Join(dir, name)
		if _, err := os.Stat(path); os.IsNotExist(err) {
			return path
		}
	}
	return filepath.Join(dir, base+".json")
}

// saveCopyPath picks an unused /save filename: timestamp, nanoseconds, and
// the user's name, so copies sort with other timestamped sessions.
func saveCopyPath(dir, name string) string {
	now := time.Now()
	base := fmt.Sprintf("%s-%09d-%s", now.Format("2006-01-02-150405"), now.Nanosecond(), name)
	for i := 0; i < 10000; i++ {
		fn := base + ".json"
		if i > 0 {
			fn = fmt.Sprintf("%s-%d.json", base, i+1)
		}
		path := filepath.Join(dir, fn)
		if _, err := os.Stat(path); os.IsNotExist(err) {
			return path
		}
	}
	return filepath.Join(dir, base+".json")
}
