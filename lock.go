package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// errSessionLocked is returned when another persona process already holds
// the session's advisory lock.
var errSessionLocked = errors.New("session is locked by another persona process")

// sessionLock is an advisory exclusive lock on one session file, held for
// as long as this process has that session open. The lock lives in a
// sidecar <session>.lock file so taking it never creates or truncates the
// session itself.
type sessionLock struct {
	f    *os.File
	path string
}

// lockSession takes the lock for the session at sessionPath. It fails with
// errSessionLocked if another process holds it.
func lockSession(sessionPath string) (*sessionLock, error) {
	if err := os.MkdirAll(filepath.Dir(sessionPath), 0o700); err != nil {
		return nil, err
	}
	lp := sessionPath + ".lock"
	f, err := os.OpenFile(lp, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := lockFile(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("%w: %s", errSessionLocked, filepath.Base(sessionPath))
	}
	return &sessionLock{f: f, path: lp}, nil
}

// Unlock releases the lock. Safe on nil.
func (l *sessionLock) Unlock() {
	if l == nil || l.f == nil {
		return
	}
	l.f.Close()
	l.f = nil
}

// heldSession is the lock this process currently holds. The REPL switches
// it when /save or /new moves to a different session file.
var heldSession *sessionLock

// adoptSessionLock locks path and releases the previously held session
// lock. On failure the previous lock stays held.
func adoptSessionLock(path string) error {
	l, err := lockSession(path)
	if err != nil {
		return err
	}
	heldSession.Unlock()
	heldSession = l
	return nil
}
