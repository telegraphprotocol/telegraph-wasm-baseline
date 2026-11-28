package runtime

import (
	"strings"
	"testing"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/wasmbin"
)

// wasmExporting builds a minimal VALID module exporting one no-op function per
// name — enough to drive the export-section discriminator without a real build.
func wasmExporting(names ...string) []byte {
	b := append([]byte{}, wasmbin.Magic...)
	b = wasmbin.AppendSection(b, wasmbin.SecType, []byte{1, 0x60, 0, 0})
	fn := wasmbin.AppendU32(nil, uint32(len(names)))
	for range names {
		fn = append(fn, 0)
	}
	b = wasmbin.AppendSection(b, wasmbin.SecFunction, fn)
	ex := wasmbin.AppendU32(nil, uint32(len(names)))
	for i, n := range names {
		ex = wasmbin.AppendU32(ex, uint32(len(n)))
		ex = append(ex, n...)
		ex = append(ex, wasmbin.ExportFunc)
		ex = wasmbin.AppendU32(ex, uint32(i))
	}
	b = wasmbin.AppendSection(b, wasmbin.SecExport, ex)
	code := wasmbin.AppendU32(nil, uint32(len(names)))
	for range names {
		code = append(code, 2, 0, 0x0b)
	}
	return wasmbin.AppendSection(b, wasmbin.SecCode, code)
}

// Kind detection is the single branch point the promote path pivots on: a
// float adapter takes the float path, a Q32.32 artifact is retired, and
// everything else (comparator modules, retired MiniLM modules, garbage) is
// routed by intent class.
func TestArtifactKindOf(t *testing.T) {
	sharedInterp := wasmExporting("imwq_alloc", "imwq_free", "imwq_score", "imwq_debug_counts",
		"imwq_score_hybrid", "imw_score_deterministic", "imw_alloc", "imw_free")
	widePkg := wasmExporting("imwq_alloc", "imwq_free", "imwq_score", "imwq_debug_counts", "imwq_embedded", "imwq_embed_desc_addr")
	for _, tc := range []struct {
		name    string
		in      []byte
		want    ArtifactKind
		q32Exps bool
	}{
		{"imwq magic is retired", []byte("IMWQ\x00\x01\x02\x03"), KindRetiredQ32, true},
		{"exactly the magic is retired", []byte("IMWQ"), KindRetiredQ32, true},
		{"a wide package is retired", widePkg, KindRetiredQ32, true},
		{"a WASI command is a float adapter", wasmExporting("_start"), KindFloatModel, false},
		{"_start plus imwq_* is retired, not float", wasmExporting("_start", "imwq_score"), KindRetiredQ32, true},
		{"the shared interpreter is a comparator, not a retired adapter", sharedInterp, KindOther, true},
		{"a comparator module is other", wasmExporting("imw_score_deterministic", "imw_alloc", "imw_free"), KindOther, false},
		{"a MiniLM module is other", wasmExporting("rank_answer", "alloc", "dealloc"), KindOther, false},
		{"a reactor is other", wasmExporting("_initialize", "tg_score"), KindOther, false},
		{"empty is other", nil, KindOther, false},
		{"garbage is other", []byte("not a module"), KindOther, false},
		{"lowercase is not the magic", []byte("imwq...."), KindOther, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ArtifactKindOf(tc.in); got != tc.want {
				t.Fatalf("ArtifactKindOf = %s, want %s", got, tc.want)
			}
			if got := HasQ32Exports(tc.in); got != tc.q32Exps {
				t.Fatalf("HasQ32Exports = %v, want %v", got, tc.q32Exps)
			}
		})
	}
	if KindFloatModel.String() != "float-model" || KindRetiredQ32.String() != "retired-q32" || KindOther.String() != "other" {
		t.Fatal("kind names changed")
	}
}

// moduleImporting builds a WASI command importing the given (module, name,
// kind) entries; function imports have type () -> ().
func moduleImporting(imports ...wasmbin.Import) []byte {
	b := append([]byte{}, wasmbin.Magic...)
	b = wasmbin.AppendSection(b, wasmbin.SecType, []byte{1, 0x60, 0, 0})
	imp := wasmbin.AppendU32(nil, uint32(len(imports)))
	nFuncImports := 0
	for _, im := range imports {
		imp = wasmbin.AppendU32(imp, uint32(len(im.Module)))
		imp = append(imp, im.Module...)
		imp = wasmbin.AppendU32(imp, uint32(len(im.Name)))
		imp = append(imp, im.Name...)
		imp = append(imp, im.Kind)
		switch im.Kind {
		case wasmbin.ImportFunc:
			imp = append(imp, 0)
			nFuncImports++
		case wasmbin.ImportMemory:
			imp = append(imp, 0x00, 1)
		case wasmbin.ImportTable:
			imp = append(imp, 0x70, 0x00, 0)
		case wasmbin.ImportGlobal:
			imp = append(imp, 0x7f, 0x00)
		}
	}
	b = wasmbin.AppendSection(b, wasmbin.SecImport, imp)
	b = wasmbin.AppendSection(b, wasmbin.SecFunction, []byte{1, 0})
	b = wasmbin.AppendSection(b, wasmbin.SecMemory, wasmbin.EncodeMemory(wasmbin.Limits{Min: 1}))
	ex := wasmbin.AppendU32(nil, 2)
	ex = wasmbin.AppendU32(ex, 6)
	ex = append(ex, "_start"...)
	ex = append(ex, wasmbin.ExportFunc)
	ex = wasmbin.AppendU32(ex, uint32(nFuncImports))
	ex = wasmbin.AppendU32(ex, 6)
	ex = append(ex, "memory"...)
	ex = append(ex, wasmbin.ExportMemory, 0)
	b = wasmbin.AppendSection(b, wasmbin.SecExport, ex)
	return wasmbin.AppendSection(b, wasmbin.SecCode, []byte{1, 2, 0, 0x0b})
}

func wasi(name string) wasmbin.Import {
	return wasmbin.Import{Module: WASIModule, Name: name, Kind: wasmbin.ImportFunc}
}

// The import allow-list the engine must satisfy: the WASI functions a real
// module needs pass; sockets, writes, other modules and non-function imports
// are refused, naming the import.
func TestCheckModuleImports(t *testing.T) {
	real := []wasmbin.Import{}
	for _, n := range []string{"args_sizes_get", "args_get", "random_get", "environ_get", "environ_sizes_get", "clock_time_get",
		"fd_close", "fd_fdstat_get", "fd_filestat_get", "fd_prestat_get", "fd_prestat_dir_name", "fd_read", "fd_write", "path_open", "proc_exit"} {
		real = append(real, wasi(n))
	}
	info, err := checkModuleImports(moduleImporting(real...))
	if err != nil || len(info.Imports) != len(real) || info.MinMemoryPages != 1 {
		t.Fatalf("the allowed imports: %+v %v", info, err)
	}
	for _, tc := range []struct {
		name string
		imp  wasmbin.Import
		want string
	}{
		{"socket", wasi("sock_accept"), "sock_accept"},
		{"socket send", wasi("sock_send"), "sock_send"},
		{"unlink", wasi("path_unlink_file"), "path_unlink_file"},
		{"raise", wasi("proc_raise"), "proc_raise"},
		{"other module", wasmbin.Import{Module: "env", Name: "fetch", Kind: wasmbin.ImportFunc}, "env.fetch"},
		{"memory import", wasmbin.Import{Module: WASIModule, Name: "memory", Kind: wasmbin.ImportMemory}, "memory import"},
		{"table import", wasmbin.Import{Module: WASIModule, Name: "t", Kind: wasmbin.ImportTable}, "table import"},
		{"global import", wasmbin.Import{Module: WASIModule, Name: "g", Kind: wasmbin.ImportGlobal}, "global import"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := checkModuleImports(moduleImporting(wasi("fd_write"), tc.imp))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want an error naming %q", err, tc.want)
			}
		})
	}
	// The engine (ABI 3) is a threads command sharing one imported memory: a module
	// without the shared memory import or the thread entry point is refused.
	if err := CheckFoundationEngine(wasmExporting("_initialize", "telegraph_abi")); err == nil {
		t.Fatal("an ABI-2 reactor accepted as the engine")
	}
	if len(AllowedWASIImports()) == 0 {
		t.Fatal("empty allow-list")
	}
}

// A module whose imports would be refused never reaches the engine host, and
// a legacy full-model float adapter is refused by name before anything loads.
func TestLegacyFullModelIsRefused(t *testing.T) {
	b := withMeta(moduleImporting(wasi("fd_write"), wasi("sock_recv")), floatMeta(ClassJudgment))
	if err := CheckFoundationEngine(b); err == nil || !strings.Contains(err.Error(), "sock_recv") {
		t.Fatalf("got %v", err)
	}
	legacy := withMeta(moduleImporting(wasi("fd_write")), floatMeta(ClassJudgment))
	if ArtifactKindOf(legacy) != KindFloatModel {
		t.Fatalf("kind %s", ArtifactKindOf(legacy))
	}
	if _, err := NewModelRuntime(t.Context(), legacy, ""); err == nil || !strings.Contains(err.Error(), LegacyFullModelReason) {
		t.Fatalf("legacy adapter: %v", err)
	}
	if err := floatMeta(ClassJudgment).Check(""); err == nil || !strings.Contains(err.Error(), "legacy_full_model") {
		t.Fatalf("onnx_f32 section: %v", err)
	}
}

// floatMeta is a LEGACY full-model section (runtime onnx_f32): only used to
// prove it is refused by name.
func floatMeta(class string) AdapterMeta {
	return AdapterMeta{ABIVersion: AdapterABIVersion, Class: class, Runtime: AdapterRuntimeONNXF32, Tool: "test"}
}

// withMeta appends the telegraph.adapter custom section to a module.
func withMeta(b []byte, m AdapterMeta) []byte {
	return wasmbin.AppendCustomSection(append([]byte{}, b...), AdapterMetaSection, m.Encode())
}

func TestIsComparatorModule(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   []byte
		want bool
	}{
		{"comparator exports", wasmExporting("imw_score_deterministic", "imw_alloc", "imw_free"), true},
		{"shared interpreter build", wasmExporting("imwq_score", "imw_score_deterministic"), true},
		{"rank_answer module", wasmExporting("rank_answer", "alloc", "dealloc"), false},
		{"empty module", []byte{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00}, false},
		{"garbage", []byte("not wasm"), false},
	} {
		if got := IsComparatorModule(tc.in); got != tc.want {
			t.Errorf("%s: IsComparatorModule = %v, want %v", tc.name, got, tc.want)
		}
	}
}
