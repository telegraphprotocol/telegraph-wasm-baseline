package runtime

import "testing"

// InputRoot is order-independent, empty for no inputs, and changes with any
// input hash.
func TestInputRoot(t *testing.T) {
	a, b := "x:"+InputHash([]int64{1, 2}), "y:"+InputHash([]int64{3})
	if InputRoot(nil) != "" {
		t.Fatal("no leaves must give an empty root")
	}
	r := InputRoot([]string{a, b})
	if len(r) != 64 || r != InputRoot([]string{b, a}) {
		t.Fatalf("root %q must be a sha256, independent of order", r)
	}
	if r == InputRoot([]string{a, "y:" + InputHash([]int64{4})}) {
		t.Fatal("a different input must change the root")
	}
}
