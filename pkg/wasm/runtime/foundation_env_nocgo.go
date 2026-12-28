//go:build !cgo

package runtime

import (
	"context"
	"errors"
	"os"
	"sync/atomic"
	"time"
)

// Without cgo there is no Wasmtime: the foundation cannot run and LoadFoundation refuses
// with this error (there is no other runtime to fall back to).
var errNoCgo = errors.New("this binary was built without cgo: the foundation runs on Wasmtime (CGO_ENABLED=1 and a C toolchain are required)")

var errEnvRetired = errors.New("foundation environment retired")

const (
	envStatusOK        = 0
	envStatusNoAdapter = -2
	envStatusReject    = -10
	envOpLoad          = 1
	envOpUnload        = 2
)

type envRuntime struct{}

func newEnvRuntime([]byte) (*envRuntime, error) { return nil, errNoCgo }
func (*envRuntime) close()                      {}

type envArtifacts struct {
	graph   []byte
	weights *os.File
	wsize   int64
}

type envSpec struct {
	lanes, vocab, maxTokens, maxAdapter int
	memMaxPages                         uint64
	loadTimeout                         time.Duration
}

type envResult struct {
	status int32
	bits   []uint32
	msg    string
	err    error
}

func (r envResult) error(string) error {
	if r.err != nil {
		return r.err
	}
	return errNoCgo
}

type foundationEnv struct{ retired atomic.Bool }

func startFoundationEnv(*envRuntime, envSpec, envArtifacts) (*foundationEnv, string, error) {
	return nil, "", errNoCgo
}
func (*foundationEnv) memoryBytes() uint64 { return 0 }
func (*foundationEnv) close()              {}
func (*foundationEnv) scoreBatch(context.Context, uint32, [][]int64, time.Duration) envResult {
	return envResult{err: errNoCgo}
}
func (*foundationEnv) control(uint32, uint32, []byte, time.Duration) (envResult, int64) {
	return envResult{err: errNoCgo}, 0
}

func wasmImports(b []byte) ([]string, error) { return nil, errNoCgo }

var foundationEngineImports = map[string]bool{}
