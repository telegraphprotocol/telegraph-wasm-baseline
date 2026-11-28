package runtime

import (
	"strings"
	"testing"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/wasm/wasmbin"
)

// minimal valid module: preamble only.
func emptyModule() []byte { return append([]byte(nil), wasmbin.Magic...) }

func TestReadAdapterMeta_AbsentIsNil(t *testing.T) {
	m, err := ReadAdapterMeta(emptyModule())
	if err != nil || m != nil {
		t.Fatalf("ReadAdapterMeta(no section) = %v, %v; want nil, nil", m, err)
	}
}

func TestReadAdapterMeta_RoundTrip(t *testing.T) {
	want := AdapterMeta{ABIVersion: AdapterABIVersion, Class: "hybrid", Tool: "adapterbuild", Runtime: LoRAABI, MaxTokens: 256}
	b := wasmbin.AppendCustomSection(emptyModule(), "other", []byte("ignored"))
	b = wasmbin.AppendCustomSection(b, AdapterMetaSection, want.Encode())
	got, err := ReadAdapterMeta(b)
	if err != nil || got == nil || *got != want {
		t.Fatalf("ReadAdapterMeta = %+v, %v; want %+v", got, err, want)
	}
	if err := got.Check("hybrid"); err != nil {
		t.Fatalf("Check(hybrid) = %v; want nil", err)
	}
}

func TestAdapterMeta_CheckRejects(t *testing.T) {
	ok := AdapterMeta{ABIVersion: AdapterABIVersion, Class: ClassJudgment, Runtime: LoRAABI}
	if err := ok.Check(""); err != nil {
		t.Fatalf("a valid v2 section: %v", err)
	}
	if err := (AdapterMeta{ABIVersion: AdapterABIVersion, Class: ClassJudgment, Runtime: AdapterRuntimeONNXF32}).Check(""); err == nil || !strings.Contains(err.Error(), "legacy_full_model") {
		t.Fatalf("the legacy onnx_f32 runtime must be refused by name: %v", err)
	}
	mut := func(f func(*AdapterMeta)) AdapterMeta { m := ok; f(&m); return m }
	for _, tc := range []struct {
		name      string
		m         AdapterMeta
		wantClass string
		want      string
	}{
		{"future ABI", mut(func(m *AdapterMeta) { m.ABIVersion = AdapterABIVersion + 1 }), "", "ABI version"},
		{"abi 1 is the retired Q32.32 format", mut(func(m *AdapterMeta) { m.ABIVersion = 1 }), "", RetiredQ32Reason},
		{"wrong runtime", mut(func(m *AdapterMeta) { m.Runtime = "q32" }), "", "runtime"},
		{"no runtime", mut(func(m *AdapterMeta) { m.Runtime = "" }), "", "runtime"},
		{"no class", mut(func(m *AdapterMeta) { m.Class = "" }), "", "no class"},
		{"comparator class on an adapter", mut(func(m *AdapterMeta) { m.Class = ClassComparator }), "", "class"},
		{"class mismatch", ok, ClassHybrid, "class"},
		{"max_tokens too big", mut(func(m *AdapterMeta) { m.MaxTokens = MaxFloatMaxTokens + 1 }), "", "max_tokens"},
		{"max_tokens negative", mut(func(m *AdapterMeta) { m.MaxTokens = -1 }), "", "max_tokens"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.m.Check(tc.wantClass); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want an error mentioning %q", err, tc.want)
			}
		})
	}
	// Comparator modules keep ABI 1 and an optional section.
	if err := (AdapterMeta{ABIVersion: ComparatorABIVersion, Class: ClassComparator}).Check(ClassComparator); err != nil {
		t.Fatalf("comparator v1: %v", err)
	}
	if err := (AdapterMeta{ABIVersion: ComparatorABIVersion}).Check(ClassComparator); err != nil {
		t.Fatalf("comparator v1 without class: %v", err)
	}
	if err := (AdapterMeta{ABIVersion: 2, Class: ClassComparator}).Check(ClassComparator); err == nil {
		t.Fatal("comparator ABI 2 accepted")
	}
	if err := (AdapterMeta{ABIVersion: 1, Class: ClassJudgment}).Check(ClassComparator); err == nil {
		t.Fatal("a judgment-class section on a comparator accepted")
	}
}

func TestReadAdapterMeta_GarbageIsError(t *testing.T) {
	b := wasmbin.AppendCustomSection(emptyModule(), AdapterMetaSection, []byte("{not json"))
	if _, err := ReadAdapterMeta(b); err == nil {
		t.Fatal("want an error for an unreadable section")
	}
}

// The optional fields are omitempty: a section without them encodes exactly
// the required keys, and a section written by the kit reads back as written.
func TestAdapterMeta_EncodeIsStable(t *testing.T) {
	got := string(AdapterMeta{ABIVersion: 2, Class: "judgment", Tool: "adapterbuild", Runtime: AdapterRuntimeONNXF32}.Encode())
	const want = `{"abi_version":2,"class":"judgment","tool":"adapterbuild","runtime":"onnx_f32"}`
	if got != want {
		t.Fatalf("Encode() = %s, want %s", got, want)
	}
	kit := `{"abi_version":2,"runtime":"lora-v2","class":"hybrid","tool":"adapterbuild","max_tokens":512}`
	b := wasmbin.AppendCustomSection(emptyModule(), AdapterMetaSection, []byte(kit))
	m, err := ReadAdapterMeta(b)
	if err != nil || m == nil || m.Training != nil || m.MaxTokens != 512 || m.Check("hybrid") != nil {
		t.Fatalf("kit section: %+v, %v", m, err)
	}
}

func sampleTraining() *TrainingRecord {
	return &TrainingRecord{
		Family: "WEATHER",
		Children: []TrainingChild{
			{Intent: "WEATHER", DatasetVersion: "ds-1", Pairs: 100, Accuracy: 0.7, Spearman: 0.3},
			{Intent: "WEATHER_LAHORE", DatasetVersion: "ds-1", Pairs: 812, Accuracy: 0.81, Spearman: 0.44, HeldOut: true},
		},
		Trainer: "intent_training_experiments@abc123", Backbone: "answerdotai/ModernBERT-base", BackboneVersion: "bb-v2",
	}
}

func TestAdapterMeta_TrainingRoundTrip(t *testing.T) {
	want := AdapterMeta{ABIVersion: AdapterABIVersion, Class: "judgment", Tool: "adapterbuild", Runtime: LoRAABI, Training: sampleTraining()}
	b := wasmbin.AppendCustomSection(emptyModule(), AdapterMetaSection, want.Encode())
	got, err := ReadAdapterMeta(b)
	if err != nil || got == nil || got.Training == nil {
		t.Fatalf("ReadAdapterMeta = %+v, %v", got, err)
	}
	if string(got.Encode()) != string(want.Encode()) {
		t.Fatalf("round trip differs:\n got %s\nwant %s", got.Encode(), want.Encode())
	}
	if err := got.Check("judgment"); err != nil {
		t.Fatalf("Check = %v", err)
	}
	if c := got.Training.ChildIntents(); len(c) != 2 || c[1] != "WEATHER_LAHORE" {
		t.Fatalf("ChildIntents = %v", c)
	}
}

func TestAdapterMeta_MalformedTraining(t *testing.T) {
	mut := func(f func(*TrainingRecord)) *TrainingRecord { r := sampleTraining(); f(r); return r }
	cases := []struct {
		name string
		rec  *TrainingRecord
		want string
	}{
		{"no family", mut(func(r *TrainingRecord) { r.Family = "" }), "family is required"},
		{"no children", mut(func(r *TrainingRecord) { r.Children = nil }), "children is empty"},
		{"empty intent", mut(func(r *TrainingRecord) { r.Children[0].Intent = "" }), "intent is required"},
		{"not under family", mut(func(r *TrainingRecord) { r.Children[1].Intent = "WEATHERX" }), "not WEATHER or a child"},
		{"duplicate", mut(func(r *TrainingRecord) { r.Children[1].Intent = "WEATHER" }), "listed twice"},
		{"negative pairs", mut(func(r *TrainingRecord) { r.Children[0].Pairs = -1 }), "pairs is negative"},
		{"accuracy > 1", mut(func(r *TrainingRecord) { r.Children[0].Accuracy = 1.5 }), "accuracy"},
		{"spearman < -1", mut(func(r *TrainingRecord) { r.Children[0].Spearman = -2 }), "spearman"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := (AdapterMeta{ABIVersion: AdapterABIVersion, Class: ClassJudgment, Runtime: LoRAABI, Training: tc.rec}).Check("")
			if err == nil || !strings.HasPrefix(err.Error(), "training record: ") || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Check = %v, want a training record error mentioning %q", err, tc.want)
			}
		})
	}
	// Wrong JSON types are a training record error too, not a generic one.
	b := wasmbin.AppendCustomSection(emptyModule(), AdapterMetaSection, []byte(`{"abi_version":2,"training":{"family":"W","children":"nope"}}`))
	if _, err := ReadAdapterMeta(b); err == nil || !strings.HasPrefix(err.Error(), "training record: ") {
		t.Fatalf("type error: got %v, want a training record error", err)
	}
	// An explicit null is the same as absent.
	b = wasmbin.AppendCustomSection(emptyModule(), AdapterMetaSection, []byte(`{"abi_version":2,"class":"judgment","runtime":"lora-v2","training":null}`))
	if m, err := ReadAdapterMeta(b); err != nil || m.Training != nil || m.Check("") != nil {
		t.Fatalf("null training: %+v, %v", m, err)
	}
}
