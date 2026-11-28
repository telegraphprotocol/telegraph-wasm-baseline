//go:build cgo

package runtime

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/rs/zerolog/log"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/perftrace"
	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/runtime/internal/wt"
	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/wasmbin"
)

// The shared foundation environment: ONE persistent sandbox per foundation, holding ONE
// resident copy of the frozen weights in ONE shared linear memory. The engine module
// (engines/foundation, ABI 3) loads the graph and weights through bounded host reads, then
// spawns `lanes` scoring threads (wasi-threads: each guest thread is an instance of the same
// module in its own store, importing the same shared memory). All neural computation runs in
// the sandbox; the host only moves bounded requests (adapter handle + token ids) in and f32
// score bits out, and serves the pinned artifacts while the engine loads.
//
// Host imports are default-deny: the tg protocol below, wasi.thread-spawn (bounded) and a
// fixed WASI subset (no files, no network, empty args/environment, fixed clocks, fixed random
// bytes, capped stdio). Cancellation is real: a cancelled or timed-out score sets its lane's
// cancel word, which the engine checks between graph nodes and stops on; an epoch deadline
// (Wasmtime epoch interruption) traps a lane that does not stop, and any trap retires the
// whole environment (a shared sandbox has one failure domain), failing the faulting request
// and re-running the others on a fresh environment.

const (
	envStatusOK         = 0
	envStatusBadRequest = -1
	envStatusNoAdapter  = -2
	envStatusCancelled  = -3
	envStatusEngine     = -4
	envStatusReject     = -10

	envOpLoad   = 1
	envOpUnload = 2
	envOpStop   = 3

	// WASI errno values the fixed host returns.
	wasiOK          = 0
	wasiEBADF       = 8
	wasiEFAULT      = 21
	wasiEINVAL      = 28
	wasiENOSYS      = 52
	wasiENOTCAPABLE = 76

	envMaxRead     = 64 << 20 // one artifact_read
	envMaxMessage  = 4 << 10  // guest error / spec text
	envEpochTick   = 10 * time.Millisecond
	envIdleTicks   = uint64(24 * time.Hour / envEpochTick)
	envStopWait    = 30 * time.Second
	envThreadSlack = 2 // threads beyond the lanes (none expected; bounded)
)

// Test knobs: envCancelInGuest off leaves a cancelled score to the epoch backstop (so the trap
// and rebuild path can be exercised), envBackstopGrace is the grace past 1.5x the deadline.
var (
	envCancelInGuest = true
	envBackstopGrace = 5 * time.Second
)

// errEnvRetired marks a request that did not run to completion because its environment was
// retired by another request's fault (or closed); it is re-run once on a fresh environment.
var errEnvRetired = errors.New("foundation environment retired")

// envArtifacts are the pinned, hash-checked artifacts the engine reads while it loads.
type envArtifacts struct {
	graph   []byte   // the ONNX graph (weights external), already verified
	weights *os.File // the external weights, verified; read with ReadAt
	wsize   int64
}

type envSpec struct {
	lanes, vocab, maxTokens, maxAdapter int
	memMaxPages                         uint64
	loadTimeout                         time.Duration
}

type envJob struct {
	handle  uint32
	ids     []int64
	limit   time.Duration
	done    chan envResult // buffered 1
	started chan struct{}  // closed when a lane takes the job
	lane    atomic.Int32   // lane+1 while running
	cancel  atomic.Bool
}

type envResult struct {
	status int32
	bits   uint32
	msg    string
	err    error // environment-level failure (retired, trap)
}

type envCtl struct {
	op      uint32
	handle  uint32
	payload []byte
	limit   time.Duration
	done    chan envResult
	value   int64
}

type envThread struct {
	id    uintptr
	store *wt.Store
	lane  int // -1 main / not a lane yet
}

type envLane struct {
	cancel   unsafe.Pointer // the lane's cancel word in guest memory
	cur      *envJob
	thread   *envThread
	stackTop int64
	tlsBase  int64
}

// foundationEnv is one live environment.
type foundationEnv struct {
	eng    *wt.Engine
	mod    *wt.Module
	mem    *wt.SharedMemory
	linker *wt.Linker
	mem64  bool
	spec   envSpec
	art    envArtifacts

	jobs chan *envJob
	ctl  chan *envCtl
	stop chan struct{}

	mu       sync.Mutex
	threads  map[uintptr]*envThread
	nextTID  uintptr
	lanes    []*envLane
	curCtl   *envCtl
	loading  atomic.Bool
	retired  atomic.Bool
	retErr   error
	stopOnce sync.Once
	wg       sync.WaitGroup

	ready     chan struct{}
	readyErr  error
	readySpec string

	stderr   *cappedBuffer
	stderrMu sync.Mutex
	random   *fixedRandSource
	randMu   sync.Mutex
}

var envThreadIDs atomic.Uint64

// envRuntime is the compiled engine: one Wasmtime engine (Cranelift, no NaN canonicalization,
// SIMD128 without relaxed SIMD, threads, epoch interruption) and the compiled module, shared
// by every environment the foundation starts.
type envRuntime struct {
	eng            *wt.Engine
	mod            *wt.Module
	memMin, memMax uint64 // the engine's declared shared memory limits (pages)
	mem64          bool
	stop           chan struct{}
}

func newEnvRuntime(wasm []byte) (*envRuntime, error) {
	imps, err := wasmbin.Imports(wasm)
	if err != nil {
		return nil, err
	}
	var memMin, memMax uint64
	var mem64 bool
	for _, im := range imps {
		if im.Module == "env" && im.Name == "memory" {
			if !im.Shared || !im.Limits.HasMax {
				return nil, fmt.Errorf("env.memory must be a shared memory with a maximum")
			}
			memMin, memMax, mem64 = im.Limits.Min, im.Limits.Max, im.Memory64
		}
	}
	if memMax == 0 {
		return nil, fmt.Errorf("the engine imports no env.memory")
	}
	var memReservation uint64
	if mem64 {
		memReservation = memMax * wt.PageSize
		if memReservation < 16<<30 {
			memReservation = 16 << 30
		}
		if memReservation > 64<<30 {
			memReservation = 64 << 30
		}
	}
	eng, err := wt.NewEngine(2<<20, memReservation)
	if err != nil {
		return nil, err
	}
	mod, err := wt.NewModule(eng, wasm)
	if err != nil {
		eng.Close()
		return nil, err
	}
	rt := &envRuntime{eng: eng, mod: mod, memMin: memMin, memMax: memMax, mem64: mem64, stop: make(chan struct{})}
	go rt.ticker()
	return rt, nil
}

// ticker advances the engine epoch every envEpochTick: the backstop deadline of every lane.
func (rt *envRuntime) ticker() {
	t := time.NewTicker(envEpochTick)
	defer t.Stop()
	for {
		select {
		case <-t.C:
			rt.eng.IncrementEpoch()
		case <-rt.stop:
			return
		}
	}
}

func (rt *envRuntime) close() {
	if rt == nil {
		return
	}
	close(rt.stop)
	rt.mod.Close()
	rt.eng.Close()
}

// memoryBytes is the shared linear memory's current size.
func (e *foundationEnv) memoryBytes() uint64 { return e.mem.Size() }

// wasmImports lists a module's imports as "module.name".
func wasmImports(b []byte) ([]string, error) {
	imps, err := wasmbin.Imports(b)
	if err != nil {
		return nil, fmt.Errorf("reading imports: %w", err)
	}
	out := make([]string, 0, len(imps))
	for _, im := range imps {
		out = append(out, im.Module+"."+im.Name)
	}
	return out, nil
}

// startFoundationEnv instantiates the engine, lets it load the foundation and waits until
// every lane is running. It returns the engine's spec JSON.
func startFoundationEnv(rt *envRuntime, spec envSpec, art envArtifacts) (*foundationEnv, string, error) {
	eng, mod := rt.eng, rt.mod
	if spec.memMaxPages > rt.memMax {
		spec.memMaxPages = rt.memMax
	}
	if spec.memMaxPages < rt.memMin {
		return nil, "", fmt.Errorf("wasm/runtime: memory cap %d pages is below the engine's minimum %d", spec.memMaxPages, rt.memMin)
	}
	mem, err := wt.NewSharedMemory(eng, rt.memMin, spec.memMaxPages, rt.mem64)
	if err != nil {
		return nil, "", fmt.Errorf("wasm/runtime: shared memory (max %d pages): %w", spec.memMaxPages, err)
	}
	e := &foundationEnv{eng: eng, mod: mod, mem: mem, mem64: rt.mem64, spec: spec, art: art,
		jobs: make(chan *envJob, 2*spec.lanes), ctl: make(chan *envCtl), stop: make(chan struct{}),
		threads: map[uintptr]*envThread{}, lanes: make([]*envLane, spec.lanes), ready: make(chan struct{}),
		stderr: newCappedBuffer(foundationStdioCap), random: newFixedRandSource()}
	e.loading.Store(true)
	main := e.newThread()
	linker, err := wt.NewLinker(eng, main.store, mem)
	if err != nil {
		e.free()
		return nil, "", fmt.Errorf("wasm/runtime: linker: %w", err)
	}
	e.linker = linker
	if err := e.defineImports(); err != nil {
		e.free()
		return nil, "", fmt.Errorf("wasm/runtime: host imports: %w", err)
	}
	main.store.SetDeadline(ticksFor(spec.loadTimeout))
	if err := main.store.Instantiate(linker, mod); err != nil {
		e.free()
		return nil, "", fmt.Errorf("wasm/runtime: instantiating the foundation engine: %w", err)
	}
	main.store.SetDeadline(ticksFor(spec.loadTimeout))
	e.wg.Add(1)
	go e.runThread(main, func() error {
		err := main.store.Call(fnStart)
		select {
		case <-e.ready:
		default:
			if err == nil {
				err = errors.New("engine returned before it was ready")
			}
			e.readyErr = err
			close(e.ready)
		}
		return err
	})
	select {
	case <-e.ready:
	case <-time.After(spec.loadTimeout + time.Second):
		e.retire(fmt.Errorf("foundation load did not finish within %s", spec.loadTimeout))
	}
	e.loading.Store(false)
	if e.readyErr != nil || e.retired.Load() {
		err := e.readyErr
		if err == nil {
			err = e.retErr
		}
		e.close()
		return nil, "", fmt.Errorf("wasm/runtime: the engine refused the foundation: %w%s", err, e.tail())
	}
	if e.mem64 {
		// Host-driven Memory64 lanes: each lane gets its own Store sharing env.memory,
		// with its __stack_pointer and optional TLS initialized from tg.lane_mem.
		for l := 0; l < spec.lanes; l++ {
			e.mu.Lock()
			ln := e.lanes[l]
			e.mu.Unlock()
			if ln == nil || ln.stackTop == 0 {
				e.close()
				return nil, "", fmt.Errorf("wasm/runtime: lane %d did not report stack/tls via tg.lane_mem", l)
			}
			t := e.newThread()
			if err := t.store.Instantiate(e.linker, e.mod); err != nil {
				e.close()
				return nil, "", fmt.Errorf("wasm/runtime: instantiating lane %d: %w", l, err)
			}
			if err := t.store.SetGlobalI64("__stack_pointer", ln.stackTop); err != nil {
				e.close()
				return nil, "", fmt.Errorf("wasm/runtime: setting lane %d stack pointer: %w", l, err)
			}
			if err := t.store.CallI64("__wasm_init_tls", ln.tlsBase, true); err != nil {
				e.close()
				return nil, "", fmt.Errorf("wasm/runtime: initializing lane %d TLS: %w", l, err)
			}
			t.store.SetDeadline(envIdleTicks)
			laneIdx := int32(l)
			e.wg.Add(1)
			go e.runThread(t, func() error { return t.store.Call("tg_lane", laneIdx) })
		}
	}
	// Every lane must have registered before the first request.
	deadline := time.Now().Add(spec.loadTimeout)
	for {
		e.mu.Lock()
		n := 0
		for _, l := range e.lanes {
			if l != nil && l.cancel != nil {
				n++
			}
		}
		e.mu.Unlock()
		if n == spec.lanes {
			break
		}
		if time.Now().After(deadline) || e.retired.Load() {
			e.close()
			return nil, "", fmt.Errorf("wasm/runtime: %d of %d scoring lanes started%s", n, spec.lanes, e.tail())
		}
		time.Sleep(2 * time.Millisecond)
	}
	return e, e.readySpec, nil
}

func ticksFor(d time.Duration) uint64 {
	t := uint64(d/envEpochTick) + 1
	if t < 2 {
		t = 2
	}
	return t
}

func (e *foundationEnv) newThread() *envThread {
	e.mu.Lock()
	defer e.mu.Unlock()
	id := uintptr(envThreadIDs.Add(1))
	t := &envThread{id: id, lane: -1, store: wt.NewStore(e.eng, id)}
	t.store.SetDeadline(envIdleTicks) // instantiation runs guest code (memory init) under the deadline too
	e.threads[id] = t
	return t
}

func (e *foundationEnv) thread(c *wt.Caller) *envThread {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.threads[c.StoreData()]
}

// runThread runs a guest thread on its own OS thread until it returns. A trap or an exit
// in any guest thread retires the environment.
func (e *foundationEnv) runThread(t *envThread, run func() error) {
	defer e.wg.Done()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	err := run()
	if err == nil {
		if !e.retired.Load() && t.lane >= 0 {
			e.retire(fmt.Errorf("%w: scoring lane %d exited%s", ErrFloatGuest, t.lane, e.tail()))
		}
		return
	}
	var ce *wt.CallError
	culprit := fmt.Errorf("%w: engine thread failed: %v%s", ErrFloatGuest, err, e.tail())
	if errors.As(err, &ce) && ce.TrapCode == wt.TrapInterrupt {
		culprit = fmt.Errorf("%w: %w: the engine did not stop a score past its deadline (epoch interrupt)", ErrFloatGuest, ErrScoreTimeout)
	}
	e.mu.Lock()
	var cur *envJob
	if t.lane >= 0 && t.lane < len(e.lanes) && e.lanes[t.lane] != nil {
		cur = e.lanes[t.lane].cur
		e.lanes[t.lane].cur = nil
	}
	ctl := (*envCtl)(nil)
	if t.lane < 0 {
		ctl, e.curCtl = e.curCtl, nil
	}
	e.mu.Unlock()
	if cur != nil {
		cur.done <- envResult{err: culprit}
	}
	if ctl != nil {
		ctl.done <- envResult{err: culprit}
	}
	e.retire(culprit)
}

// retire marks the environment unusable, stops every lane and fails what is queued. Jobs
// still running are cancelled and report errEnvRetired when they stop.
func (e *foundationEnv) retire(cause error) {
	if !e.retired.CompareAndSwap(false, true) {
		return
	}
	e.mu.Lock()
	e.retErr = cause
	for _, l := range e.lanes {
		if l != nil && l.cancel != nil {
			atomic.StoreInt32((*int32)(l.cancel), 1)
		}
	}
	e.mu.Unlock()
	if !e.loading.Load() && !errors.Is(cause, errEnvRetired) {
		log.Error().Err(cause).Msg("[foundation] environment retired: every lane stops; queued scores re-run once on a fresh environment, the failing one returns its error")
	}
	e.stopOnce.Do(func() { close(e.stop) })
	e.drain()
}

// drain fails every queued job of a retired environment (they re-run on a fresh one).
func (e *foundationEnv) drain() {
	for {
		select {
		case j := <-e.jobs:
			j.done <- envResult{err: errEnvRetired}
		default:
			return
		}
	}
}

// close stops the environment and frees it once every guest thread has returned. A thread
// that does not return within envStopWait is left to the process (logged).
func (e *foundationEnv) close() {
	e.retire(errEnvRetired)
	done := make(chan struct{})
	go func() { e.wg.Wait(); close(done) }()
	select {
	case <-done:
		e.free()
	case <-time.After(envStopWait):
		log.Error().Dur("waited", envStopWait).Msg("[foundation] environment close: engine threads still running; their memory is released when they end")
		go func() { <-done; e.free() }()
	}
}

func (e *foundationEnv) free() {
	e.mu.Lock()
	ts := e.threads
	e.threads = map[uintptr]*envThread{}
	e.mu.Unlock()
	for _, t := range ts {
		t.store.Close()
	}
	e.linker.Close()
	e.mem.Close()
}

func (e *foundationEnv) tail() string {
	e.stderrMu.Lock()
	defer e.stderrMu.Unlock()
	return tail(e.stderr)
}

// guest returns n bytes of guest memory at p, or nil when the range is outside it.
func (e *foundationEnv) guest(p, n int64) []byte {
	if p < 0 || n < 0 || uint64(p)+uint64(n) > e.mem.Size() {
		return nil
	}
	if n == 0 {
		return []byte{}
	}
	return unsafe.Slice((*byte)(unsafe.Add(e.mem.Base(), uintptr(p))), int(n))
}

func (e *foundationEnv) guestString(p, n int64) string {
	if n > envMaxMessage {
		n = envMaxMessage
	}
	if b := e.guest(p, n); b != nil {
		return string(b)
	}
	return ""
}

var errGuestRange = errors.New("guest pointer outside linear memory")

func (e *foundationEnv) defineImports() error {
	I, L := wt.I32, wt.I64
	P := I
	if e.mem64 {
		P = L
	}
	defs := []struct {
		mod, name string
		params    []wt.Kind
		result    wt.Kind
		f         wt.HostFunc
	}{
		{"tg", "config", []wt.Kind{I}, L, e.hConfig},
		{"tg", "artifact_size", []wt.Kind{I}, L, e.hArtifactSize},
		{"tg", "artifact_read", []wt.Kind{I, L, P, I}, I, e.hArtifactRead},
		{"tg", "ready", []wt.Kind{I, P, I}, wt.None, e.hReady},
		{"tg", "lane_mem", []wt.Kind{I, L, L}, wt.None, e.hLaneMem},
		{"tg", "lane_start", []wt.Kind{I, P}, wt.None, e.hLaneStart},
		{"tg", "next_job", []wt.Kind{I, P, I}, I, e.hNextJob},
		{"tg", "job_done", []wt.Kind{I, I, I, P, I}, wt.None, e.hJobDone},
		{"tg", "next_ctl", []wt.Kind{P, I}, I, e.hNextCtl},
		{"tg", "ctl_done", []wt.Kind{I, L, P, I}, wt.None, e.hCtlDone},
		{"wasi", "thread-spawn", []wt.Kind{I}, I, e.hThreadSpawn},
		{WASIModule, "random_get", []wt.Kind{P, P}, I, e.wRandom},
		{WASIModule, "environ_get", []wt.Kind{P, P}, I, wasiZero},
		{WASIModule, "environ_sizes_get", []wt.Kind{P, P}, I, e.wSizesZero},
		{WASIModule, "args_get", []wt.Kind{P, P}, I, wasiZero},
		{WASIModule, "args_sizes_get", []wt.Kind{P, P}, I, e.wSizesZero},
		{WASIModule, "clock_time_get", []wt.Kind{I, L, P}, I, e.wClock},
		{WASIModule, "fd_write", []wt.Kind{I, P, P, P}, I, e.wFdWrite},
		{WASIModule, "fd_close", []wt.Kind{I}, I, wasiErrno(wasiEBADF)},
		{WASIModule, "fd_fdstat_get", []wt.Kind{I, P}, I, wasiErrno(wasiEBADF)},
		{WASIModule, "fd_filestat_get", []wt.Kind{I, P}, I, wasiErrno(wasiEBADF)},
		{WASIModule, "fd_prestat_get", []wt.Kind{I, P}, I, wasiErrno(wasiEBADF)},
		{WASIModule, "fd_prestat_dir_name", []wt.Kind{I, P, P}, I, wasiErrno(wasiEBADF)},
		{WASIModule, "path_open", []wt.Kind{I, I, P, P, I, L, L, I, P}, I, wasiErrno(wasiENOTCAPABLE)},
		{WASIModule, "path_readlink", []wt.Kind{I, P, P, P, P, P}, I, wasiErrno(wasiENOTCAPABLE)},
		{WASIModule, "sched_yield", nil, I, wasiZero},
		{WASIModule, "proc_exit", []wt.Kind{I}, wt.None, func(_ *wt.Caller, a []int64) (int64, error) {
			return 0, fmt.Errorf("engine called proc_exit(%d)", a[0])
		}},
	}
	for _, d := range defs {
		if err := e.linker.Func(d.mod, d.name, d.params, d.result, d.f); err != nil {
			return fmt.Errorf("%s.%s: %w", d.mod, d.name, err)
		}
	}
	return nil
}

// foundationEngineImports is every import the ABI-3 engine may declare (default deny: a
// module importing anything else is refused before it is instantiated).
var foundationEngineImports = map[string]bool{
	"tg.config": true, "tg.artifact_size": true, "tg.artifact_read": true, "tg.ready": true,
	"tg.lane_mem": true, "tg.lane_start": true, "tg.next_job": true, "tg.job_done": true, "tg.next_ctl": true, "tg.ctl_done": true,
	"wasi.thread-spawn": true, "env.memory": true,
	WASIModule + ".random_get": true, WASIModule + ".environ_get": true, WASIModule + ".environ_sizes_get": true,
	WASIModule + ".args_get": true, WASIModule + ".args_sizes_get": true, WASIModule + ".clock_time_get": true,
	WASIModule + ".fd_write": true, WASIModule + ".fd_close": true, WASIModule + ".fd_fdstat_get": true,
	WASIModule + ".fd_filestat_get": true, WASIModule + ".fd_prestat_get": true, WASIModule + ".fd_prestat_dir_name": true,
	WASIModule + ".path_open": true, WASIModule + ".path_readlink": true, WASIModule + ".sched_yield": true,
	WASIModule + ".proc_exit": true,
}

func wasiZero(*wt.Caller, []int64) (int64, error) { return wasiOK, nil }

func wasiErrno(n int64) wt.HostFunc {
	return func(*wt.Caller, []int64) (int64, error) { return n, nil }
}

func (e *foundationEnv) wSizesZero(_ *wt.Caller, a []int64) (int64, error) {
	b1, b2 := e.guest(a[0], 4), e.guest(a[1], 4)
	if b1 == nil || b2 == nil {
		return wasiEFAULT, nil
	}
	binary.LittleEndian.PutUint32(b1, 0)
	binary.LittleEndian.PutUint32(b2, 0)
	return wasiOK, nil
}

func (e *foundationEnv) wRandom(_ *wt.Caller, a []int64) (int64, error) {
	b := e.guest(a[0], a[1])
	if b == nil {
		return wasiEFAULT, nil
	}
	e.randMu.Lock()
	_, _ = e.random.Read(b)
	e.randMu.Unlock()
	return wasiOK, nil
}

func (e *foundationEnv) wClock(_ *wt.Caller, a []int64) (int64, error) {
	b := e.guest(a[2], 8)
	if b == nil {
		return wasiEFAULT, nil
	}
	v := uint64(FloatFixedNanotime)
	if a[0] == 0 { // realtime
		v = uint64(FloatFixedWalltimeSec) * 1e9
	}
	binary.LittleEndian.PutUint64(b, v)
	return wasiOK, nil
}

func (e *foundationEnv) wFdWrite(_ *wt.Caller, a []int64) (int64, error) {
	fd, iovs, n, out := a[0], a[1], a[2], a[3]
	if fd != 1 && fd != 2 {
		return wasiEBADF, nil
	}
	if n < 0 || n > 1024 {
		return wasiEINVAL, nil
	}
	vec := e.guest(iovs, 8*n)
	ob := e.guest(out, 4)
	if vec == nil || ob == nil {
		return wasiEFAULT, nil
	}
	total := 0
	for i := int64(0); i < n; i++ {
		p := int64(binary.LittleEndian.Uint32(vec[8*i:]))
		l := int64(binary.LittleEndian.Uint32(vec[8*i+4:]))
		b := e.guest(p, l)
		if b == nil {
			return wasiEFAULT, nil
		}
		e.stderrMu.Lock()
		_, _ = e.stderr.Write(b)
		e.stderrMu.Unlock()
		total += int(l)
	}
	binary.LittleEndian.PutUint32(ob, uint32(total))
	return wasiOK, nil
}

func (e *foundationEnv) hConfig(_ *wt.Caller, a []int64) (int64, error) {
	switch a[0] {
	case 0:
		return int64(e.spec.lanes), nil
	case 1:
		return int64(e.spec.vocab), nil
	case 2:
		return int64(e.spec.maxTokens), nil
	case 3:
		return int64(e.spec.maxAdapter), nil
	}
	return -1, nil
}

func (e *foundationEnv) hArtifactSize(_ *wt.Caller, a []int64) (int64, error) {
	if !e.loading.Load() {
		return -1, nil // artifacts are served only while the engine loads
	}
	switch a[0] {
	case 0:
		return int64(len(e.art.graph)), nil
	case 1:
		return e.art.wsize, nil
	}
	return -1, nil
}

func (e *foundationEnv) hArtifactRead(_ *wt.Caller, a []int64) (int64, error) {
	id, off, dst, n := a[0], a[1], a[2], a[3]
	if !e.loading.Load() || n < 0 || n > envMaxRead || off < 0 {
		return -1, nil
	}
	b := e.guest(dst, n)
	if b == nil {
		return -1, nil
	}
	switch id {
	case 0:
		if off+n > int64(len(e.art.graph)) {
			return -1, nil
		}
		copy(b, e.art.graph[off:off+n])
	case 1:
		if off+n > e.art.wsize {
			return -1, nil
		}
		if _, err := e.art.weights.ReadAt(b, off); err != nil {
			return -1, nil
		}
	default:
		return -1, nil
	}
	return 0, nil
}

func (e *foundationEnv) hReady(c *wt.Caller, a []int64) (int64, error) {
	msg := e.guestString(a[1], a[2])
	if a[0] != 0 {
		e.readyErr = errors.New(msg)
	} else {
		e.readySpec = msg
	}
	c.SetDeadline(envIdleTicks)
	select {
	case <-e.ready:
		return 0, errors.New("engine reported ready twice")
	default:
		close(e.ready)
	}
	return 0, nil
}

func (e *foundationEnv) hThreadSpawn(_ *wt.Caller, a []int64) (int64, error) {
	e.mu.Lock()
	n := len(e.threads)
	e.mu.Unlock()
	if n >= 1+e.spec.lanes+envThreadSlack || e.retired.Load() {
		return -1, nil
	}
	t := e.newThread()
	if err := t.store.Instantiate(e.linker, e.mod); err != nil {
		log.Error().Err(err).Msg("[foundation] engine thread instantiation failed")
		return -1, nil
	}
	t.store.SetDeadline(envIdleTicks)
	tid := int32(t.id & 0x1fffffff)
	arg := int32(a[0])
	e.wg.Add(1)
	go e.runThread(t, func() error { return t.store.Call("wasi_thread_start", tid, arg) })
	return int64(tid), nil
}

func (e *foundationEnv) hLaneMem(_ *wt.Caller, a []int64) (int64, error) {
	lane, sp, tb := a[0], a[1], a[2]
	if lane < 0 || lane >= int64(e.spec.lanes) || sp <= 0 || sp%16 != 0 {
		return 0, fmt.Errorf("lane_mem(%d, %d, %d) refused", lane, sp, tb)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.lanes[lane] == nil {
		e.lanes[lane] = &envLane{}
	}
	e.lanes[lane].stackTop = sp
	e.lanes[lane].tlsBase = tb
	return 0, nil
}

func (e *foundationEnv) hLaneStart(c *wt.Caller, a []int64) (int64, error) {
	lane, p := a[0], a[1]
	t := e.thread(c)
	if t == nil || lane < 0 || lane >= int64(e.spec.lanes) || p%4 != 0 || e.guest(p, 4) == nil {
		return 0, fmt.Errorf("lane_start(%d, %d) refused", lane, p)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if (e.lanes[lane] != nil && e.lanes[lane].cancel != nil) || t.lane >= 0 {
		return 0, fmt.Errorf("lane %d started twice", lane)
	}
	t.lane = int(lane)
	if e.lanes[lane] == nil {
		e.lanes[lane] = &envLane{}
	}
	e.lanes[lane].cancel = unsafe.Add(e.mem.Base(), uintptr(p))
	e.lanes[lane].thread = t
	return 0, nil
}

func (e *foundationEnv) laneOf(c *wt.Caller, lane int64) (*envLane, error) {
	t := e.thread(c)
	if t == nil || t.lane != int(lane) || lane < 0 || lane >= int64(e.spec.lanes) {
		return nil, fmt.Errorf("lane %d is not this thread's", lane)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.lanes[lane], nil
}

func (e *foundationEnv) hNextJob(c *wt.Caller, a []int64) (int64, error) {
	l, err := e.laneOf(c, a[0])
	if err != nil {
		return 0, err
	}
	for {
		var j *envJob
		select {
		case <-e.stop:
			return 0, nil
		case j = <-e.jobs:
		}
		if j.cancel.Load() {
			j.done <- envResult{status: envStatusCancelled, msg: "cancelled before it ran"}
			continue
		}
		need := int64(8 + 4*len(j.ids))
		if need > a[2] || len(j.ids) > e.spec.maxTokens {
			j.done <- envResult{status: envStatusBadRequest, msg: fmt.Sprintf("%d tokens exceed the lane buffer", len(j.ids))}
			continue
		}
		buf := e.guest(a[1], need)
		if buf == nil {
			return 0, errGuestRange
		}
		binary.LittleEndian.PutUint32(buf[0:], j.handle)
		binary.LittleEndian.PutUint32(buf[4:], uint32(len(j.ids)))
		for i, id := range j.ids {
			binary.LittleEndian.PutUint32(buf[8+4*i:], uint32(id))
		}
		e.mu.Lock()
		atomic.StoreInt32((*int32)(l.cancel), 0)
		l.cur = j
		j.lane.Store(int32(a[0]) + 1)
		close(j.started)
		if e.retired.Load() { // retired between the receive and here
			atomic.StoreInt32((*int32)(l.cancel), 1)
		}
		e.mu.Unlock()
		if j.cancel.Load() {
			atomic.StoreInt32((*int32)(l.cancel), 1)
		}
		// The backstop: a lane that does not stop on its cancel word within the score
		// deadline plus a grace period traps in place.
		c.SetDeadline(ticksFor(j.limit + j.limit/2 + envBackstopGrace))
		return need, nil
	}
}

func (e *foundationEnv) hJobDone(c *wt.Caller, a []int64) (int64, error) {
	l, err := e.laneOf(c, a[0])
	if err != nil {
		return 0, err
	}
	c.SetDeadline(envIdleTicks)
	e.mu.Lock()
	j := l.cur
	l.cur = nil
	e.mu.Unlock()
	if j == nil {
		return 0, nil // a lane-state error before any job (logged by the engine)
	}
	j.lane.Store(0)
	r := envResult{status: int32(a[1]), bits: uint32(a[2]), msg: e.guestString(a[3], a[4])}
	if r.status == envStatusCancelled && e.retired.Load() && !j.cancel.Load() {
		r = envResult{err: errEnvRetired}
	}
	j.done <- r
	return 0, nil
}

func (e *foundationEnv) hNextCtl(c *wt.Caller, a []int64) (int64, error) {
	t := e.thread(c)
	if t == nil || t.lane >= 0 {
		return 0, errors.New("next_ctl from a lane")
	}
	e.mu.Lock()
	cur := e.curCtl
	e.mu.Unlock()
	if cur == nil {
		select {
		case <-e.stop:
			return 0, nil
		case cur = <-e.ctl:
		}
		e.mu.Lock()
		e.curCtl = cur
		e.mu.Unlock()
	}
	need := int64(8 + len(cur.payload))
	if need > a[1] {
		return need, nil // the engine grows its buffer and asks again
	}
	buf := e.guest(a[0], need)
	if buf == nil {
		return 0, errGuestRange
	}
	binary.LittleEndian.PutUint32(buf[0:], cur.op)
	binary.LittleEndian.PutUint32(buf[4:], cur.handle)
	copy(buf[8:], cur.payload)
	c.SetDeadline(ticksFor(cur.limit + 5*time.Second))
	return need, nil
}

func (e *foundationEnv) hCtlDone(c *wt.Caller, a []int64) (int64, error) {
	c.SetDeadline(envIdleTicks)
	e.mu.Lock()
	cur := e.curCtl
	e.curCtl = nil
	e.mu.Unlock()
	if cur == nil {
		return 0, errors.New("ctl_done with no control request")
	}
	cur.value = a[1]
	cur.done <- envResult{status: int32(a[0]), msg: e.guestString(a[2], a[3])}
	return 0, nil
}

// score runs one request: it queues the job (bounded), waits for a lane, and waits for the
// result. The per-score deadline (limit) runs from the moment a lane takes the job, like the
// old pool's timeout ran from instance acquire: waiting for a free lane is bounded by ctx only,
// so a burst of queued answers is not failed for time it spent queued. On ctx ending or the
// deadline the job is cancelled in the guest and score waits until the lane has stopped.
func (e *foundationEnv) score(ctx context.Context, handle uint32, ids []int64, limit time.Duration) envResult {
	j := &envJob{handle: handle, ids: ids, limit: limit, done: make(chan envResult, 1), started: make(chan struct{})}
	tw := time.Now()
	select {
	case e.jobs <- j:
	case <-e.stop:
		return envResult{err: errEnvRetired}
	case <-ctx.Done():
		return envResult{err: ctx.Err()}
	}
	if e.retired.Load() {
		e.drain() // enqueued while the environment was being retired
	}
	var why error
	select {
	case r := <-j.done: // finished, or refused before it ran
		return r
	case <-ctx.Done():
		why = ctx.Err()
	case <-j.started:
		perftrace.Span(ctx, "instance_wait", "", tw, 0)
		timer := time.NewTimer(limit)
		defer timer.Stop()
		select {
		case r := <-j.done:
			return r
		case <-ctx.Done():
			why = ctx.Err()
		case <-timer.C:
			why = fmt.Errorf("%w: %w: score did not finish within %s (%s)", ErrFloatGuest, ErrScoreTimeout, limit, ScoreTimeoutEnv)
		}
	}
	j.cancel.Store(true)
	e.mu.Lock()
	ln := j.lane.Load()
	if ln > 0 && envCancelInGuest {
		atomic.StoreInt32((*int32)(e.lanes[ln-1].cancel), 1)
	}
	e.mu.Unlock()
	if ln == 0 {
		select {
		case <-j.started: // taken and already finished: its result is in done
		default:
			// Not taken: a lane that takes it now sees the cancel and discards it.
			return envResult{err: why}
		}
	}
	// Wait for the guest to actually stop (the cancel word is checked between graph nodes;
	// the epoch backstop traps a lane that does not stop).
	r := <-j.done
	if r.status == envStatusOK && r.err == nil {
		return r // it finished before it saw the cancel: the score is valid
	}
	return envResult{err: why}
}

// control runs one control request on the engine's control thread.
func (e *foundationEnv) control(op, handle uint32, payload []byte, limit time.Duration) (envResult, int64) {
	c := &envCtl{op: op, handle: handle, payload: payload, limit: limit, done: make(chan envResult, 1)}
	select {
	case e.ctl <- c:
	case <-e.stop:
		return envResult{err: errEnvRetired}, 0
	}
	r := <-c.done
	return r, c.value
}

func (r envResult) failed() bool { return r.err != nil || r.status != envStatusOK }

func (r envResult) error(what string) error {
	if r.err != nil {
		return r.err
	}
	switch r.status {
	case envStatusOK:
		return nil
	case envStatusCancelled:
		return fmt.Errorf("wasm/runtime: %s cancelled: %s", what, r.msg)
	default:
		return fmt.Errorf("%w: %s: engine status %d: %s", ErrFloatGuest, what, r.status, strings.TrimSpace(r.msg))
	}
}

func tail(b *cappedBuffer) string {
	s := strings.TrimSpace(b.buf.String())
	if s == "" {
		return ""
	}
	if len(s) > 300 {
		s = "..." + s[len(s)-300:]
	}
	return " (stderr: " + s + ")"
}
