package wasmbin

import (
	"bytes"
	"testing"
)

// moduleExporting builds a minimal VALID module exporting one no-op function per name.
func moduleExporting(names ...string) []byte {
	b := append([]byte{}, Magic...)
	b = AppendSection(b, SecType, []byte{1, 0x60, 0, 0})
	fn := AppendU32(nil, uint32(len(names)))
	for range names {
		fn = append(fn, 0)
	}
	b = AppendSection(b, SecFunction, fn)
	ex := AppendU32(nil, uint32(len(names)))
	for i, n := range names {
		ex = AppendU32(ex, uint32(len(n)))
		ex = append(ex, n...)
		ex = append(ex, ExportFunc)
		ex = AppendU32(ex, uint32(i))
	}
	b = AppendSection(b, SecExport, ex)
	code := AppendU32(nil, uint32(len(names)))
	for range names {
		code = append(code, 2, 0, 0x0b)
	}
	return AppendSection(b, SecCode, code)
}

func TestLEB128RoundTrip(t *testing.T) {
	for _, v := range []uint32{0, 1, 127, 128, 16383, 16384, 1 << 31, 0xffffffff} {
		enc := AppendU32(nil, v)
		got, n, err := ReadU32(enc, 0)
		if err != nil || got != v || n != len(enc) {
			t.Fatalf("u32 %d: got %d n=%d err=%v (enc % x)", v, got, n, err, enc)
		}
	}
	for _, v := range []int32{0, 1, -1, 63, 64, -64, -65, 1 << 30, -(1 << 31), 1<<31 - 1} {
		enc := AppendI32(nil, v)
		got, n, err := ReadI32(enc, 0)
		if err != nil || got != v || n != len(enc) {
			t.Fatalf("i32 %d: got %d n=%d err=%v (enc % x)", v, got, n, err, enc)
		}
	}
	// minimal: 127 is one byte, 128 two
	if len(AppendU32(nil, 127)) != 1 || len(AppendU32(nil, 128)) != 2 {
		t.Fatal("AppendU32 is not minimal")
	}
}

func TestExportNames(t *testing.T) {
	m := moduleExporting("imwq_embedded", "imwq_score")
	names, err := ExportNames(m)
	if err != nil {
		t.Fatal(err)
	}
	if names["imwq_embedded"] != ExportFunc || len(names) != 2 {
		t.Fatalf("exports = %v", names)
	}
	if _, err := Sections(m); err != nil {
		t.Fatalf("Sections on a valid module: %v", err)
	}
}

// A file truncated AFTER its export section still classifies (the export section is all the
// probe reads), but Sections — the full walk — reports the truncation.
func TestTruncatedAfterExports(t *testing.T) {
	m := moduleExporting("imwq_embedded")
	cut := m[:len(m)-1]
	if names, err := ExportNames(cut); err != nil || names["imwq_embedded"] != ExportFunc {
		t.Fatalf("ExportNames on a file cut after exports: %v %v", names, err)
	}
	if _, err := Sections(cut); err == nil {
		t.Fatal("Sections accepted a truncated module")
	}
}

func TestNotWasm(t *testing.T) {
	for _, b := range [][]byte{nil, []byte("IMWQ...."), []byte("\x00asm\x02\x00\x00\x00")} {
		if _, err := ExportNames(b); err == nil {
			t.Fatalf("ExportNames(%q) accepted non-wasm", b)
		}
	}
}

func TestMemoryAndDataSegments(t *testing.T) {
	for _, l := range []Limits{{Min: 17}, {Min: 18409, Max: 65536, HasMax: true}} {
		got, err := ParseMemory(EncodeMemory(l))
		if err != nil || got != l {
			t.Fatalf("memory %v: got %v err %v", l, got, err)
		}
	}
	data := AppendU32(nil, 2)
	data = append(data, ActiveDataSegment(1048576, []byte("abc"))...)
	data = append(data, ActiveDataSegment(0x9000_0000, []byte("IMWQxyz"))...) // > 2^31: negative i32
	segs, err := ParseDataSegments(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 2 || segs[0].Offset != 1048576 || segs[1].Offset != 0x9000_0000 {
		t.Fatalf("segments = %+v", segs)
	}
	if !bytes.Equal(data[segs[1].DataStart:segs[1].DataEnd], []byte("IMWQxyz")) {
		t.Fatal("segment bytes mislocated")
	}
}

// A crafted export or data section declaring 0xFFFFFFFF entries must fail with
// an error, not try to preallocate gigabytes and take the node down.
func TestHugeDeclaredCountsDoNotPreallocate(t *testing.T) {
	huge := AppendU32(nil, 0xFFFFFFFF)
	if _, err := parseExports(huge); err == nil {
		t.Fatal("parseExports: want an error for a count with no entries behind it")
	}
	if _, err := ParseDataSegments(huge); err == nil {
		t.Fatal("ParseDataSegments: want an error for a count with no entries behind it")
	}
	if got := capHint(0xFFFFFFFF, 30, 3); got != 10 {
		t.Fatalf("capHint = %d, want 10", got)
	}
	if got := capHint(2, 30, 3); got != 2 {
		t.Fatalf("capHint = %d, want 2", got)
	}
}

func TestImports(t *testing.T) {
	b := append([]byte{}, Magic...)
	b = AppendSection(b, SecType, []byte{1, 0x60, 0, 0})
	imp := AppendU32(nil, 3)
	for _, e := range []struct {
		mod, name string
		kind      byte
		rest      []byte
	}{
		{"wasi_snapshot_preview1", "fd_write", ImportFunc, []byte{0}},
		{"env", "memory", ImportMemory, []byte{0x01, 1, 2}},
		{"env", "g", ImportGlobal, []byte{0x7f, 0x01}},
	} {
		imp = AppendU32(imp, uint32(len(e.mod)))
		imp = append(imp, e.mod...)
		imp = AppendU32(imp, uint32(len(e.name)))
		imp = append(imp, e.name...)
		imp = append(imp, e.kind)
		imp = append(imp, e.rest...)
	}
	b = AppendSection(b, SecImport, imp)
	got, err := Imports(b)
	if err != nil || len(got) != 3 || got[0] != (Import{Module: "wasi_snapshot_preview1", Name: "fd_write", Kind: ImportFunc}) ||
		got[1].Kind != ImportMemory || got[2].Name != "g" {
		t.Fatalf("Imports = %+v, %v", got, err)
	}
	// No import section: empty, not an error.
	if got, err := Imports(append([]byte{}, Magic...)); err != nil || len(got) != 0 {
		t.Fatalf("no imports: %v %v", got, err)
	}
	// Truncated inside the section: an error.
	if _, err := Imports(b[:len(b)-2]); err == nil {
		t.Fatal("truncated import section accepted")
	}
}

func TestMemory64ImportLimits(t *testing.T) {
	// 2^32 pages needs a u64 LEB; wasm32 must continue rejecting it.
	limit := []byte{0x80, 0x80, 0x80, 0x80, 0x10}
	for _, flag := range []byte{0x03, 0x07} {
		imp := []byte{1, 3, 'e', 'n', 'v', 6, 'm', 'e', 'm', 'o', 'r', 'y', ImportMemory, flag}
		imp = append(imp, limit...)
		imp = append(imp, limit...)
		got, err := Imports(AppendSection(append([]byte{}, Magic...), SecImport, imp))
		if flag == 0x03 {
			if err == nil {
				t.Fatal("wasm32 accepted u64 limits")
			}
			continue
		}
		if err != nil || len(got) != 1 || !got[0].Memory64 || !got[0].Shared || got[0].Limits.Min != 1<<32 {
			t.Fatalf("memory64: %+v %v", got, err)
		}
	}
	if _, err := ParseMemory(append([]byte{1, 0}, limit...)); err == nil {
		t.Fatal("defined wasm32 memory accepted u64 limits")
	}
	for _, b := range [][]byte{{0x80}, {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 2}} {
		if _, _, err := ReadU64(b, 0); err == nil {
			t.Fatal("invalid u64 LEB accepted")
		}
	}
}
