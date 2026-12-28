//go:build cgo

// Package wt is the minimal Go binding of the Wasmtime C API that the shared foundation
// environment needs and wasmtime-go does not expose: a shared linear memory imported by
// several instances (one per guest thread, as wasi-threads does it), host functions that
// see their calling store, and epoch deadlines set from inside a host call.
//
// The static Wasmtime library is the one wasmtime-go ships (linked through its blank
// import, so it is linked once); the C headers under include/ are copied verbatim from
// the same wasmtime-go release (Apache-2.0 WITH LLVM-exception, see include/LICENSE).
package wt

/*
#cgo CFLAGS: -I${SRCDIR}/include
#cgo windows CFLAGS: -DWASM_API_EXTERN= -DWASI_API_EXTERN=
#include "shim.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	_ "github.com/bytecodealliance/wasmtime-go/v51" // links libwasmtime (v51.0.0) exactly once
)

// Version is the Wasmtime release this binding is pinned to (its headers and library).
const Version = "51.0.0"

// PageSize is the wasm32 page size.
const PageSize = 64 << 10

func takeErr(p *C.char) error {
	if p == nil {
		return errors.New("wasmtime: unknown error")
	}
	s := C.GoString(p)
	C.free(unsafe.Pointer(p))
	return errors.New(s)
}

// Engine is a Wasmtime engine with the pinned execution configuration (Cranelift, speed,
// SIMD128 on, relaxed SIMD off, NaN canonicalization off, threads and shared memory on,
// epoch interruption on, no fuel).
type Engine struct{ p *C.wasm_engine_t }

// NewEngine builds the engine. maxWasmStack 0 keeps Wasmtime's default. memReservation 0
// keeps Wasmtime's default; set it for Memory64 so virtual address space is reserved once.
func NewEngine(maxWasmStack int, memReservation uint64) (*Engine, error) {
	var err *C.char
	p := C.tg_engine_new(C.size_t(maxWasmStack), C.uint64_t(memReservation), &err)
	if p == nil {
		return nil, takeErr(err)
	}
	return &Engine{p: p}, nil
}

// IncrementEpoch advances the engine's epoch (every store's deadline is in epochs).
func (e *Engine) IncrementEpoch() { C.wasmtime_engine_increment_epoch(e.p) }

// Close frees the engine (after every store, module and memory made from it).
func (e *Engine) Close() {
	if e != nil && e.p != nil {
		C.wasm_engine_delete(e.p)
		e.p = nil
	}
}

// Module is a compiled module.
type Module struct{ p *C.wasmtime_module_t }

// NewModule validates and compiles wasm.
func NewModule(e *Engine, wasm []byte) (*Module, error) {
	if len(wasm) == 0 {
		return nil, errors.New("wasmtime: empty module")
	}
	var err *C.char
	p := C.tg_module_new(e.p, (*C.uint8_t)(unsafe.Pointer(&wasm[0])), C.size_t(len(wasm)), &err)
	runtime.KeepAlive(wasm)
	if p == nil {
		return nil, takeErr(err)
	}
	return &Module{p: p}, nil
}

// Close frees the module.
func (m *Module) Close() {
	if m != nil && m.p != nil {
		C.wasmtime_module_delete(m.p)
		m.p = nil
	}
}

// SharedMemory is a shared linear memory: one allocation, never moved, read and written by
// every instance that imports it.
type SharedMemory struct{ p *C.wasmtime_sharedmemory_t }

// NewSharedMemory creates a shared memory of minPages, growable to maxPages (the hard cap).
func NewSharedMemory(e *Engine, minPages, maxPages uint64, is64 bool) (*SharedMemory, error) {
	var err *C.char
	p := C.tg_sharedmemory_new(e.p, C.uint64_t(minPages), C.uint64_t(maxPages), C.bool(is64), &err)
	if p == nil {
		return nil, takeErr(err)
	}
	return &SharedMemory{p: p}, nil
}

// Base is the memory's first byte. A shared memory never moves, so it stays valid for the
// memory's life; Size grows.
func (m *SharedMemory) Base() unsafe.Pointer {
	return unsafe.Pointer(C.wasmtime_sharedmemory_data(m.p))
}

// Size is the memory's current byte length.
func (m *SharedMemory) Size() uint64 { return uint64(C.wasmtime_sharedmemory_data_size(m.p)) }

// Close drops the host's reference (instances keep theirs until their stores are freed).
func (m *SharedMemory) Close() {
	if m != nil && m.p != nil {
		C.wasmtime_sharedmemory_delete(m.p)
		m.p = nil
	}
}

// Kind of a host function parameter or result.
type Kind uint8

const (
	None Kind = 0
	I32  Kind = 1
	I64  Kind = 2
)

// HostFunc is a host import. args are the call's arguments (i32 sign-extended); the result
// is truncated to the declared kind. A non-nil error traps the calling instance.
type HostFunc func(c *Caller, args []int64) (int64, error)

var (
	funcsMu sync.RWMutex
	funcs   = map[uintptr]HostFunc{}
	nextID  uintptr
)

// Caller is the instance calling a host function.
type Caller struct{ p *C.wasmtime_caller_t }

// StoreData is the value the calling store was created with.
func (c *Caller) StoreData() uintptr { return uintptr(C.tg_caller_data(c.p)) }

// SetDeadline sets the calling store's epoch deadline, ticks beyond the current epoch.
func (c *Caller) SetDeadline(ticks uint64) { C.tg_caller_set_deadline(c.p, C.uint64_t(ticks)) }

//export tgHostCall
func tgHostCall(id C.uintptr_t, caller *C.wasmtime_caller_t, args *C.int64_t, nargs C.int, result *C.int64_t, msg **C.char) C.int {
	funcsMu.RLock()
	f := funcs[uintptr(id)]
	funcsMu.RUnlock()
	if f == nil {
		*msg = C.CString("unknown host function")
		return 1
	}
	var a []int64
	if nargs > 0 {
		a = unsafe.Slice((*int64)(unsafe.Pointer(args)), int(nargs))
	}
	r, err := f(&Caller{p: caller}, a)
	if err != nil {
		*msg = C.CString(err.Error())
		return 1
	}
	*result = C.int64_t(r)
	return 0
}

// Linker resolves a module's imports: env.memory (the shared memory) and host functions.
type Linker struct {
	p   *C.wasmtime_linker_t
	ids []uintptr
}

// NewLinker makes a linker that provides mem as env.memory. s is any store of the engine.
func NewLinker(e *Engine, s *Store, mem *SharedMemory) (*Linker, error) {
	var err *C.char
	p := C.tg_linker_new(e.p, s.p, mem.p, &err)
	if p == nil {
		return nil, takeErr(err)
	}
	return &Linker{p: p}, nil
}

// Func defines module.name as f with the given signature.
func (l *Linker) Func(module, name string, params []Kind, result Kind, f HostFunc) error {
	funcsMu.Lock()
	nextID++
	id := nextID
	funcs[id] = f
	funcsMu.Unlock()
	l.ids = append(l.ids, id)
	cm, cn := C.CString(module), C.CString(name)
	defer C.free(unsafe.Pointer(cm))
	defer C.free(unsafe.Pointer(cn))
	ps := make([]C.uint8_t, len(params)+1)
	for i, k := range params {
		ps[i] = C.uint8_t(k)
	}
	var err *C.char
	if C.tg_linker_func(l.p, cm, cn, C.uintptr_t(id), C.int(len(params)), &ps[0], C.int(result), &err) != 0 {
		return takeErr(err)
	}
	return nil
}

// Close frees the linker and forgets its host functions.
func (l *Linker) Close() {
	if l == nil || l.p == nil {
		return
	}
	C.wasmtime_linker_delete(l.p)
	l.p = nil
	funcsMu.Lock()
	for _, id := range l.ids {
		delete(funcs, id)
	}
	funcsMu.Unlock()
}

// Store owns instances. Use it from one goroutine at a time (the one that runs it).
type Store struct {
	p    *C.wasmtime_store_t
	inst C.wasmtime_instance_t
}

// NewStore makes a store whose host calls report data as StoreData.
func NewStore(e *Engine, data uintptr) *Store {
	return &Store{p: C.tg_store_new(e.p, C.uintptr_t(data))}
}

// Instantiate instantiates m in s through l (one instance per store).
func (s *Store) Instantiate(l *Linker, m *Module) error {
	var err *C.char
	if C.tg_instantiate(l.p, s.p, m.p, &s.inst, &err) != 0 {
		return takeErr(err)
	}
	return nil
}

// SetDeadline sets the store's epoch deadline, ticks beyond the current epoch.
func (s *Store) SetDeadline(ticks uint64) { C.tg_set_deadline(s.p, C.uint64_t(ticks)) }

// CallError is a failed export call: a trap (TrapCode >= 0), a guest exit (ExitCode >= 0)
// or another error.
type CallError struct {
	Msg      string
	ExitCode int
	TrapCode int
}

func (e *CallError) Error() string {
	switch {
	case e.ExitCode >= 0:
		return fmt.Sprintf("guest exited with code %d", e.ExitCode)
	default:
		return e.Msg
	}
}

// TrapInterrupt is Wasmtime's trap code for an epoch deadline (WASMTIME_TRAP_CODE_INTERRUPT).
const TrapInterrupt = int(C.WASMTIME_TRAP_CODE_INTERRUPT)

// Call calls export name with up to two i32 arguments (no results).
func (s *Store) Call(name string, args ...int32) error {
	if len(args) > 2 {
		return errors.New("wt: at most two arguments")
	}
	var a [2]int32
	copy(a[:], args)
	cn := C.CString(name)
	defer C.free(unsafe.Pointer(cn))
	var err *C.char
	var exit, trap C.int
	if C.tg_call(s.p, &s.inst, cn, C.int(len(args)), C.int32_t(a[0]), C.int32_t(a[1]), &err, &exit, &trap) != 0 {
		ce := &CallError{ExitCode: int(exit), TrapCode: int(trap)}
		ce.Msg = takeErr(err).Error()
		return ce
	}
	return nil
}

// SetGlobalI64 sets a mutable exported i64 global (e.g. __stack_pointer on wasm64).
func (s *Store) SetGlobalI64(name string, val int64) error {
	cn := C.CString(name)
	defer C.free(unsafe.Pointer(cn))
	var err *C.char
	if C.tg_set_global_i64(s.p, &s.inst, cn, C.int64_t(val), &err) != 0 {
		return takeErr(err)
	}
	return nil
}

// CallI64 calls an export taking one i64 argument (no results). If optional is true and the
// export is absent, CallI64 succeeds as a no-op.
func (s *Store) CallI64(name string, arg int64, optional bool) error {
	cn := C.CString(name)
	defer C.free(unsafe.Pointer(cn))
	var err *C.char
	var exit, trap C.int
	opt := C.int(0)
	if optional {
		opt = 1
	}
	if C.tg_call_i64(s.p, &s.inst, cn, C.int64_t(arg), opt, &err, &exit, &trap) != 0 {
		ce := &CallError{ExitCode: int(exit), TrapCode: int(trap)}
		ce.Msg = takeErr(err).Error()
		return ce
	}
	return nil
}

// Close frees the store and its instance.
func (s *Store) Close() {
	if s != nil && s.p != nil {
		C.wasmtime_store_delete(s.p)
		s.p = nil
	}
}
