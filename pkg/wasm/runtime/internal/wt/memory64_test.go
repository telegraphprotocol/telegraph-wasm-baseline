//go:build cgo && (amd64 || arm64)

package wt

import (
	wasmtime "github.com/bytecodealliance/wasmtime-go/v51"
	"testing"
	"unsafe"
)

// Touch one byte above 4 GiB without committing the intervening virtual pages.
func TestMemory64AboveFourGiB(t *testing.T) {
	wasm, err := wasmtime.Wat2Wasm(`(module
 (import "env" "memory" (memory i64 65537 65538 shared))
 (global (export "__stack_pointer") (mut i64) (i64.const 0))
 (func (export "write") (param i64)
   local.get 0 i32.const 42 i32.store8))`)
	if err != nil {
		t.Fatal(err)
	}
	engine, err := NewEngine(0, 8<<30)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	memory, err := NewSharedMemory(engine, 65537, 65538, true)
	if err != nil {
		t.Fatal(err)
	}
	defer memory.Close()
	module, err := NewModule(engine, wasm)
	if err != nil {
		t.Fatal(err)
	}
	defer module.Close()
	store := NewStore(engine, 0)
	defer store.Close()
	linker, err := NewLinker(engine, store, memory)
	if err != nil {
		t.Fatal(err)
	}
	defer linker.Close()
	if err = store.Instantiate(linker, module); err != nil {
		t.Fatal(err)
	}
	store.SetDeadline(1000)
	if err = store.SetGlobalI64("__stack_pointer", 1<<32+32); err != nil {
		t.Fatal(err)
	}
	if err = store.CallI64("write", 1<<32+16, false); err != nil {
		t.Fatal(err)
	}
	if memory.Size() <= 1<<32 || *(*byte)(unsafe.Add(memory.Base(), uintptr(1<<32+16))) != 42 {
		t.Fatal("Memory64 address was truncated")
	}
}
