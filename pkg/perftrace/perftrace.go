// Package perftrace records per-stage timings of the epoch evaluation pipeline
// as JSON lines, for benchmarks (pkg/scoring's pipeline bench). It is off
// unless Enable is called: every hook is one atomic load and a return, and it
// never changes what the pipeline computes.
package perftrace

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// Event is one timed stage.
type Event struct {
	Intent  string  `json:"intent,omitempty"`
	Stage   string  `json:"stage"`
	Miner   string  `json:"miner,omitempty"`
	StartMs float64 `json:"start_ms"`
	DurMs   float64 `json:"dur_ms"`
	N       int64   `json:"n,omitempty"`
	Note    string  `json:"note,omitempty"`
}

type sinkT struct {
	mu sync.Mutex
	f  *os.File
	w  *bufio.Writer
	t0 time.Time
}

var sink atomic.Pointer[sinkT]

// Enable starts writing events to path (truncated).
func Enable(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	sink.Store(&sinkT{f: f, w: bufio.NewWriterSize(f, 1<<16), t0: time.Now()})
	return nil
}

// Close flushes and stops tracing.
func Close() {
	s := sink.Swap(nil)
	if s == nil {
		return
	}
	s.mu.Lock()
	_ = s.w.Flush()
	_ = s.f.Close()
	s.mu.Unlock()
}

// On reports whether tracing is enabled.
func On() bool { return sink.Load() != nil }

type intentKey struct{}

// WithIntent tags ctx with the intent its work belongs to.
func WithIntent(ctx context.Context, intent string) context.Context {
	if !On() {
		return ctx
	}
	return context.WithValue(ctx, intentKey{}, intent)
}

// IntentOf returns the intent ctx was tagged with.
func IntentOf(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	s, _ := ctx.Value(intentKey{}).(string)
	return s
}

// Span records stage from start to now for ctx's intent.
func Span(ctx context.Context, stage, miner string, start time.Time, n int64) {
	s := sink.Load()
	if s == nil {
		return
	}
	s.emit(Event{Intent: IntentOf(ctx), Stage: stage, Miner: miner, N: n}, start, time.Now())
}

// SpanNote is Span with a free-form note.
func SpanNote(ctx context.Context, stage, miner, note string, start time.Time, n int64) {
	s := sink.Load()
	if s == nil {
		return
	}
	s.emit(Event{Intent: IntentOf(ctx), Stage: stage, Miner: miner, N: n, Note: note}, start, time.Now())
}

// Point records an instantaneous event (dur 0).
func Point(intent, stage, note string, n int64) {
	s := sink.Load()
	if s == nil {
		return
	}
	now := time.Now()
	s.emit(Event{Intent: intent, Stage: stage, N: n, Note: note}, now, now)
}

func (s *sinkT) emit(e Event, start, end time.Time) {
	e.StartMs = float64(start.Sub(s.t0).Microseconds()) / 1000
	e.DurMs = float64(end.Sub(start).Microseconds()) / 1000
	b, _ := json.Marshal(e)
	s.mu.Lock()
	_, _ = s.w.Write(b)
	_ = s.w.WriteByte('\n')
	s.mu.Unlock()
}
