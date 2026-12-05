package catalog

import (
	"fmt"
	"sort"
)

// Class inheritance between a family and its children, made explicit.
//
// A child takes its catalog family's kind on chain unless it was given its own
// (setIntentKinds). Everything that inherits across a family (response format,
// input schema, the family adapter) does so only when both have the same
// class, so a child whose own class differs from its family's silently
// inherits nothing. ClassConflicts names every such child from the loaded
// catalog, so the drift is reported instead of discovered by its effects.

// ClassConflict is one catalog child whose class differs from its family's.
type ClassConflict struct {
	Intent      string
	Class       Class
	Family      string
	FamilyClass Class
}

// String says what the conflict blocks and how it is fixed.
func (c ClassConflict) String() string {
	return fmt.Sprintf("%s is classed %s on chain but its catalog family %s is %s: it inherits no format, "+
		"input schema or adapter from the family; the class is corrected by an on-chain kind change (owner transaction)",
		c.Intent, c.Class, c.Family, c.FamilyClass)
}

// ClassConflictOf reports intent's conflict with its catalog family, if any.
// An intent with no catalog family, or whose class or family class is unknown,
// has none.
func ClassConflictOf(intent string) (ClassConflict, bool) {
	cls, ok := ClassOf(intent)
	if !ok {
		return ClassConflict{}, false
	}
	fam := CatalogFamilyOf(intent)
	if fam == "" {
		return ClassConflict{}, false
	}
	fc, ok := ClassOf(fam)
	if !ok || fc == cls {
		return ClassConflict{}, false
	}
	return ClassConflict{Intent: intent, Class: cls, Family: fam, FamilyClass: fc}, true
}

// ClassConflicts lists every classified intent's conflict with its family,
// sorted by intent.
func ClassConflicts() []ClassConflict {
	var out []ClassConflict
	for _, id := range ListIntents() {
		if c, ok := ClassConflictOf(id); ok {
			out = append(out, c)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Intent < out[j].Intent })
	return out
}
