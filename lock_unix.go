//go:build unix

package main

import (
	"os"
	"syscall"
)

// lockFile takes a non-blocking exclusive advisory lock on f. The lock is
// released when the file is closed or the process exits, so a crash never
// leaves a stale lock behind.
func lockFile(f *os.File) error {
	return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
}
