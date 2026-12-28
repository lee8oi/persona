//go:build !unix

package main

import (
	"errors"
	"os"
)

// lockFile is a no-op on platforms without flock: concurrent opens of one
// session are not detected there. Unique temp files still keep each save
// from corrupting another's.
func lockFile(f *os.File) error {
	_ = errors.New
	return nil
}
