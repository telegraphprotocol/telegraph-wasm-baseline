//go:build cgo

package runtime

import (
	"testing"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/runtime/internal/wt"
)

// A wasm32 pointer above 2 GiB reaches the host sign-extended (an i32 widened
// to int64). guest() must read it as the unsigned address it is. Bug seen on
// beta3 (registrations 292, 306, 307, 312): once the engine heap grew past
// 2 GiB, a load buffer landed at 2236008784, arrived as -2058958512 and was
// refused as "guest pointer outside linear memory".
func TestGuest_PointerAbove2GiB(t *testing.T) {
	eng, err := wt.NewEngine(0, 0)
	if err != nil {
		t.Skipf("no engine: %v", err)
	}
	const pages = 40000 // 2.44 GiB
	mem, err := wt.NewSharedMemory(eng, pages, pages, false)
	if err != nil {
		t.Skipf("cannot map %d pages: %v", pages, err)
	}
	defer mem.Close()
	e := &foundationEnv{mem: mem}

	i32 := func(u uint32) int64 { return int64(int32(u)) } // what the host receives

	const n = 3162944 // the size of a lora package plus its 8 byte header
	for _, tc := range []struct {
		name string
		p    int64
		n    int64
		ok   bool
	}{
		{"low address", 4096, n, true},
		{"just under 2 GiB", i32(1<<31 - n), n, true},
		{"the address from beta3", i32(2236008784), n, true},
		{"last bytes of memory", i32(uint32(pages*65536 - n)), n, true},
		{"one byte past the end", i32(uint32(pages*65536 - n + 1)), n, false},
		{"far past the end", i32(0xFFFFFFF0), 100, false},
	} {
		b := e.guest(tc.p, tc.n)
		if (b != nil) != tc.ok {
			t.Errorf("%s: guest(%d, %d) usable=%v, want %v", tc.name, tc.p, tc.n, b != nil, tc.ok)
			continue
		}
		if tc.ok && int64(len(b)) != tc.n {
			t.Errorf("%s: got %d bytes, want %d", tc.name, len(b), tc.n)
		}
	}
}
