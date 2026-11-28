package runtime

import (
	"reflect"
	"runtime"
	"testing"
)

func TestParseCPUList(t *testing.T) {
	for _, c := range []struct {
		in   string
		want []int
	}{
		{"0-3", []int{0, 1, 2, 3}},
		{"4-7,12-15", []int{4, 5, 6, 7, 12, 13, 14, 15}},
		{"0,2, 5", []int{0, 2, 5}},
		{"", nil},
		{"3-1", nil},
		{"x", nil},
	} {
		if got := parseCPUList(c.in); !reflect.DeepEqual(got, c.want) {
			t.Fatalf("parseCPUList(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

func TestPoolCPUs(t *testing.T) {
	n := poolCPUs()
	if n < 1 {
		t.Fatalf("poolCPUs() = %d", n)
	}
	if c := physicalCores(); c > 0 {
		if n != 2*c {
			t.Fatalf("poolCPUs() = %d with %d physical cores", n, c)
		}
	} else if n != runtime.NumCPU() {
		t.Fatalf("poolCPUs() = %d, NumCPU %d", n, runtime.NumCPU())
	}
}
