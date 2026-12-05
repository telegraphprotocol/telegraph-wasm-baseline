package catalog

import (
	"fmt"
	"strings"
	"sync/atomic"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/scoring/family"
)

// Where an adapter registers and how it is tested, for authors.
//
// The contract takes an adapter only on a registered prefix (a family), and
// the node tests it by that prefix's class. An intent takes its own kind only
// when the owner set one (setIntentKinds); then a family adapter does not
// serve it. The listener publishes the prefix set (SetPrefixes) at catalog
// sync and after every batch of catalog events.

var prefixes atomic.Pointer[map[string]struct{}]

// SetPrefixes replaces the on-chain prefix set.
func SetPrefixes(names []string) {
	m := make(map[string]struct{}, len(names))
	for _, n := range names {
		m[n] = struct{}{}
	}
	prefixes.Store(&m)
}

// ClearPrefixes forgets the prefix set. For tests.
func ClearPrefixes() { prefixes.Store(nil) }

// FamilyOf is the prefix an adapter for intentID registers on: intentID itself
// when it is a prefix, else its longest registered "_"-prefix (the one its
// kind comes from). False before the prefix set is known, or when none fits.
// GENERIC is never a family (family.Generic): the foundation's own score reaches
// GENERIC_* intents only through the generic fallback (on by default).
func FamilyOf(intentID string) (string, bool) {
	m := prefixes.Load()
	if m == nil || intentID == "" {
		return "", false
	}
	for k := intentID; ; {
		if _, ok := (*m)[k]; ok {
			return k, k == intentID || k != family.Generic
		}
		i := strings.LastIndex(k, "_")
		if i <= 0 {
			return "", false
		}
		k = k[:i]
	}
}

// What an adapter family takes (AdapterTarget.Module).
const (
	ModuleEvaluatorAdapter = "evaluator_adapter" // a LoRA package declaring the family's class
	ModuleNone             = "none"              // deterministic: the node's built-in checker scores it; no new adapter
)

// AdapterTarget says where an adapter for an intent registers and how the
// node tests it.
type AdapterTarget struct {
	// RegisterOn is the family prefix to register on.
	RegisterOn string `json:"register_on"`
	// TestedAs is the family's class: the node tests the adapter as this.
	TestedAs string `json:"tested_as"`
	// Module is what the family takes (ModuleEvaluatorAdapter, ModuleNone).
	Module string `json:"module"`
	// ServesIntent is false when the intent's own class differs from the
	// family's: a family adapter serves only intents of its own class.
	ServesIntent bool `json:"serves_intent"`
	// Hint is FamilyKindHint, set by GET /v1/intents/:id only.
	Hint string `json:"hint,omitempty"`
}

// AdapterTargetFor returns intentID's AdapterTarget; false when intentID, its
// family or the family's class is not known, so a mistyped name gets none.
func AdapterTargetFor(intentID string) (AdapterTarget, bool) {
	own, ok := ClassOf(intentID)
	if !ok {
		return AdapterTarget{}, false
	}
	fam, ok := FamilyOf(intentID)
	if !ok {
		return AdapterTarget{}, false
	}
	fc, ok := ClassOf(fam)
	if !ok {
		return AdapterTarget{}, false
	}
	t := AdapterTarget{RegisterOn: fam, TestedAs: string(fc), Module: ModuleEvaluatorAdapter, ServesIntent: own == fc}
	if fc == ClassDeterministic {
		t.Module = ModuleNone
	}
	return t, true
}

// FamilyKindHint is one sentence naming a family's class and what it takes,
// e.g. `GAS_PRICE is a judgment family: it takes an Evaluator adapter (a LoRA
// package declaring class "judgment")`. "" when the class is not known.
func FamilyKindHint(familyID string) string {
	c, ok := ClassOf(familyID)
	if !ok {
		return ""
	}
	if c == ClassDeterministic {
		return fmt.Sprintf("%s is a deterministic family: the node's built-in checker scores it; it takes no new adapter (comparators already active keep running)", familyID)
	}
	return fmt.Sprintf("%s is a %s family: it takes an Evaluator adapter (a LoRA package declaring class %q)", familyID, c, c)
}

// WithFamilyKindHint appends FamilyKindHint to a rejection reason when the
// family is judgment or hybrid. Used where a registration is refused because
// what was registered is not what the family takes.
func WithFamilyKindHint(familyID, reason string) string {
	if c, ok := ClassOf(familyID); !ok || c == ClassDeterministic || reason == "" {
		return reason
	}
	hint := FamilyKindHint(familyID)
	if strings.Contains(reason, hint) {
		return reason
	}
	return strings.TrimSuffix(strings.TrimSpace(reason), ".") + ". " + hint
}
