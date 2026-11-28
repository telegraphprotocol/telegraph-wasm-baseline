#include "shim.h"
#include <string.h>
#include "_cgo_export.h"

static char *dup_name(const wasm_name_t *n) {
  char *s = malloc(n->size + 1);
  if (!s) return NULL;
  memcpy(s, n->data, n->size);
  s[n->size] = 0;
  return s;
}

static char *err_str(wasmtime_error_t *e) {
  wasm_name_t m;
  wasmtime_error_message(e, &m);
  char *s = dup_name(&m);
  wasm_byte_vec_delete(&m);
  wasmtime_error_delete(e);
  return s;
}

static char *trap_str(wasm_trap_t *t, int *code) {
  wasm_message_t m;
  wasm_trap_message(t, &m);
  char *s = dup_name(&m);
  wasm_byte_vec_delete(&m);
  wasmtime_trap_code_t c;
  if (code) *code = wasmtime_trap_code(t, &c) ? (int)c : -1;
  wasm_trap_delete(t);
  return s;
}

wasm_engine_t *tg_engine_new(size_t max_wasm_stack, uint64_t mem_reservation, char **err) {
  wasm_config_t *c = wasm_config_new();
  // The pinned numerical / execution configuration of every score (see foundation_env.go).
  wasmtime_config_strategy_set(c, WASMTIME_STRATEGY_CRANELIFT);
  wasmtime_config_cranelift_opt_level_set(c, WASMTIME_OPT_LEVEL_SPEED);
  // NaN canonicalization OFF (Wasmtime's default). On, Cranelift adds a compare+select after
  // every float op, which nearly halves SIMD matmul throughput (MiniCheck @128 tokens: 7.9 s ->
  // 4.3 s, same bits). It only changes NaN payload bits; the engine refuses any non-finite
  // score and nothing in the graph turns a NaN back into a finite value by its payload, so every
  // accepted score is unchanged (golden-bit tests and the real-model lenbench agree).
  wasmtime_config_cranelift_nan_canonicalization_set(c, false);
  wasmtime_config_wasm_simd_set(c, true);
  wasmtime_config_wasm_relaxed_simd_set(c, false);
  wasmtime_config_wasm_threads_set(c, true);
  wasmtime_config_shared_memory_set(c, true);
  wasmtime_config_wasm_memory64_set(c, true);
  if (mem_reservation > 0) wasmtime_config_memory_reservation_set(c, mem_reservation);
  wasmtime_config_epoch_interruption_set(c, true);
  wasmtime_config_consume_fuel_set(c, false);
  wasmtime_config_parallel_compilation_set(c, true);
  wasmtime_config_debug_info_set(c, false);
  if (max_wasm_stack) wasmtime_config_max_wasm_stack_set(c, max_wasm_stack);
  wasm_engine_t *e = wasm_engine_new_with_config(c);
  if (!e && err) *err = strdup("wasm_engine_new_with_config failed");
  return e;
}

wasmtime_module_t *tg_module_new(wasm_engine_t *e, const uint8_t *b, size_t n, char **err) {
  wasmtime_module_t *m = NULL;
  wasmtime_error_t *x = wasmtime_module_new(e, b, n, &m);
  if (x) { *err = err_str(x); return NULL; }
  return m;
}

wasmtime_sharedmemory_t *tg_sharedmemory_new(wasm_engine_t *e, uint64_t min_pages, uint64_t max_pages, bool is_64, char **err) {
  wasm_memorytype_t *ty = NULL;
  wasmtime_error_t *x = wasmtime_memorytype_new(min_pages, true, max_pages, is_64, true, 16, &ty);
  if (x) { *err = err_str(x); return NULL; }
  wasmtime_sharedmemory_t *m = NULL;
  x = wasmtime_sharedmemory_new(e, ty, &m);
  wasm_memorytype_delete(ty);
  if (x) { *err = err_str(x); return NULL; }
  return m;
}

static wasm_trap_t *tg_dispatch(void *env, wasmtime_caller_t *caller, const wasmtime_val_t *args, size_t nargs,
                                wasmtime_val_t *results, size_t nresults) {
  int64_t a[12];
  size_t i;
  if (nargs > 12) return wasmtime_trap_new("too many host call arguments", 28);
  for (i = 0; i < nargs; i++) a[i] = args[i].kind == WASMTIME_I64 ? args[i].of.i64 : (int64_t)args[i].of.i32;
  int64_t r = 0;
  char *msg = NULL;
  uintptr_t id = (uintptr_t)env;
  int st = tgHostCall(id >> 2, caller, a, (int)nargs, &r, &msg);
  if (st != 0) {
    wasm_trap_t *t = msg ? wasmtime_trap_new(msg, strlen(msg)) : wasmtime_trap_new("host call failed", 16);
    free(msg);
    return t;
  }
  int kind = (int)(id & 3);
  if (nresults >= 1) {
    if (kind == 2) { results[0].kind = WASMTIME_I64; results[0].of.i64 = r; }
    else { results[0].kind = WASMTIME_I32; results[0].of.i32 = (int32_t)r; }
  }
  return NULL;
}

int tg_linker_func(wasmtime_linker_t *l, const char *mod, const char *name, uintptr_t id, int nparams,
                   const uint8_t *params, int result, char **err) {
  wasm_valtype_vec_t ps, rs;
  wasm_valtype_t *p[12];
  int i;
  if (nparams > 12) { *err = strdup("too many params"); return 1; }
  for (i = 0; i < nparams; i++) p[i] = wasm_valtype_new(params[i] == 2 ? WASM_I64 : WASM_I32);
  wasm_valtype_vec_new(&ps, (size_t)nparams, p);
  if (result) {
    wasm_valtype_t *r = wasm_valtype_new(result == 2 ? WASM_I64 : WASM_I32);
    wasm_valtype_vec_new(&rs, 1, &r);
  } else {
    wasm_valtype_vec_new_empty(&rs);
  }
  wasm_functype_t *ty = wasm_functype_new(&ps, &rs);
  wasmtime_error_t *x = wasmtime_linker_define_func(l, mod, strlen(mod), name, strlen(name), ty, tg_dispatch,
                                                    (void *)((id << 2) | (uintptr_t)result), NULL);
  wasm_functype_delete(ty);
  if (x) { *err = err_str(x); return 1; }
  return 0;
}

wasmtime_linker_t *tg_linker_new(wasm_engine_t *e, wasmtime_store_t *s, wasmtime_sharedmemory_t *m, char **err) {
  wasmtime_linker_t *l = wasmtime_linker_new(e);
  wasmtime_extern_t item;
  item.kind = WASMTIME_EXTERN_SHAREDMEMORY;
  item.of.sharedmemory = m;
  wasmtime_error_t *x = wasmtime_linker_define(l, wasmtime_store_context(s), "env", 3, "memory", 6, &item);
  if (x) { *err = err_str(x); wasmtime_linker_delete(l); return NULL; }
  return l;
}

wasmtime_store_t *tg_store_new(wasm_engine_t *e, uintptr_t data) {
  return wasmtime_store_new(e, (void *)data, NULL);
}

int tg_instantiate(wasmtime_linker_t *l, wasmtime_store_t *s, wasmtime_module_t *m, wasmtime_instance_t *inst, char **err) {
  wasm_trap_t *t = NULL;
  wasmtime_error_t *x = wasmtime_linker_instantiate(l, wasmtime_store_context(s), m, inst, &t);
  if (x) { *err = err_str(x); return 1; }
  if (t) { *err = trap_str(t, NULL); return 1; }
  return 0;
}

int tg_call(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int nargs, int32_t a0, int32_t a1,
            char **err, int *exit_code, int *trap_code) {
  wasmtime_context_t *ctx = wasmtime_store_context(s);
  wasmtime_extern_t f;
  *exit_code = -1;
  *trap_code = -1;
  if (!wasmtime_instance_export_get(ctx, inst, name, strlen(name), &f) || f.kind != WASMTIME_EXTERN_FUNC) {
    *err = strdup("missing export");
    return 1;
  }
  wasmtime_val_t args[2];
  args[0].kind = WASMTIME_I32; args[0].of.i32 = a0;
  args[1].kind = WASMTIME_I32; args[1].of.i32 = a1;
  wasm_trap_t *t = NULL;
  wasmtime_error_t *x = wasmtime_func_call(ctx, &f.of.func, args, (size_t)nargs, NULL, 0, &t);
  if (x) {
    int st;
    if (wasmtime_error_exit_status(x, &st)) *exit_code = st;
    *err = err_str(x);
    return 1;
  }
  if (t) { *err = trap_str(t, trap_code); return 1; }
  return 0;
}

int tg_set_global_i64(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int64_t val, char **err) {
  wasmtime_context_t *ctx = wasmtime_store_context(s);
  wasmtime_extern_t ex;
  if (!wasmtime_instance_export_get(ctx, inst, name, strlen(name), &ex) || ex.kind != WASMTIME_EXTERN_GLOBAL) {
    *err = strdup("missing global export");
    return 1;
  }
  wasmtime_val_t v;
  v.kind = WASMTIME_I64;
  v.of.i64 = val;
  wasmtime_error_t *x = wasmtime_global_set(ctx, &ex.of.global, &v);
  if (x) { *err = err_str(x); return 1; }
  return 0;
}

int tg_call_i64(wasmtime_store_t *s, wasmtime_instance_t *inst, const char *name, int64_t a0, int optional,
                char **err, int *exit_code, int *trap_code) {
  wasmtime_context_t *ctx = wasmtime_store_context(s);
  wasmtime_extern_t f;
  *exit_code = -1;
  *trap_code = -1;
  if (!wasmtime_instance_export_get(ctx, inst, name, strlen(name), &f) || f.kind != WASMTIME_EXTERN_FUNC) {
    if (optional) return 0;
    *err = strdup("missing export");
    return 1;
  }
  wasmtime_val_t arg;
  arg.kind = WASMTIME_I64;
  arg.of.i64 = a0;
  wasm_trap_t *t = NULL;
  wasmtime_error_t *x = wasmtime_func_call(ctx, &f.of.func, &arg, 1, NULL, 0, &t);
  if (x) {
    int st;
    if (wasmtime_error_exit_status(x, &st)) *exit_code = st;
    *err = err_str(x);
    return 1;
  }
  if (t) { *err = trap_str(t, trap_code); return 1; }
  return 0;
}

void tg_set_deadline(wasmtime_store_t *s, uint64_t ticks) {
  wasmtime_context_set_epoch_deadline(wasmtime_store_context(s), ticks);
}

void tg_caller_set_deadline(wasmtime_caller_t *c, uint64_t ticks) {
  wasmtime_context_set_epoch_deadline(wasmtime_caller_context(c), ticks);
}

uintptr_t tg_caller_data(wasmtime_caller_t *c) {
  return (uintptr_t)wasmtime_context_get_data(wasmtime_caller_context(c));
}
