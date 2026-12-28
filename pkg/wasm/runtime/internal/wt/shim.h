// Minimal C glue over the Wasmtime C API for the shared foundation environment.
#ifndef TG_WT_SHIM_H
#define TG_WT_SHIM_H
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <wasmtime.h>

wasm_engine_t *tg_engine_new(size_t max_wasm_stack, uint64_t mem_reservation, char **err);
wasmtime_module_t *tg_module_new(wasm_engine_t *e, const uint8_t *b, size_t n, char **err);
wasmtime_sharedmemory_t *tg_sharedmemory_new(wasm_engine_t *e, uint64_t min_pages, uint64_t max_pages, bool is_64, char **err);
// tg_linker_new defines env.memory (the shared memory) and every host import of the
// module (each as the Go dispatcher with env = id << 2 | result kind).
wasmtime_linker_t *tg_linker_new(wasm_engine_t *e, wasmtime_store_t *s, wasmtime_sharedmemory_t *m, char **err);
int tg_linker_func(wasmtime_linker_t *l, const char *mod, const char *name, uintptr_t id, int nparams,
                   const uint8_t *params, int result, char **err);
wasmtime_store_t *tg_store_new(wasm_engine_t *e, uintptr_t data);
// tg_instantiate instantiates m in s; *inst receives the instance.
int tg_instantiate(wasmtime_linker_t *l, wasmtime_store_t *s, wasmtime_module_t *m, wasmtime_instance_t *inst, char **err);
// tg_call calls export name with up to two i32 args; returns 0, or 1 with *err set (a
// trap or an error, with exit status in *exit when the guest exited).
int tg_call(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int nargs, int32_t a0, int32_t a1,
            char **err, int *exit_code, int *trap_code);
int tg_set_global_i64(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int64_t val, char **err);
int tg_call_i64(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int64_t a0, int optional,
                char **err, int *exit_code, int *trap_code);
void tg_set_deadline(wasmtime_store_t *s, uint64_t ticks);
void tg_caller_set_deadline(wasmtime_caller_t *c, uint64_t ticks);
uintptr_t tg_caller_data(wasmtime_caller_t *c);
#endif
