package catalog

import (
	"strings"

	"github.com/telegraphprotocol/telegraph-wasm-baseline/pkg/scoring/family"
)

// The capability match: which catalog intent a declared intent tag (a miner
// endpoint's or param's `intents`, an accepted value's `intents`) serves. One
// rule for every reader: request building, param applicability, a pinned
// endpoint, the dispatch and contract checks, owner intents, unranked
// eligibility and job endpoints.
//
// A tag serves an intent when it is that intent, the wildcard "*", or the
// intent's catalog family: the longest catalog entry (intent_classes, mirrored
// from the on-chain prefix registry) that the intent extends with "_", the
// contract's own kind rule. A relationship the catalog does not declare is not
// a match: WEATHER_FORECAST does not serve WEATHER_FORECAST_VERIFY_GENERAL,
// whose catalog family is WEATHER_FORECAST_VERIFY.

// CatalogFamilyOf is intent's catalog family, "" when the catalog declares
// none. (FamilyOf, adapter_target.go, is the on-chain prefix an adapter
// registers on; it may be the intent itself.)
func CatalogFamilyOf(intent string) string {
	id := strings.ToUpper(strings.TrimSpace(intent))
	if id == "" {
		return ""
	}
	k, ok := family.Resolve(id, func(k string) bool {
		if k == id {
			return false
		}
		_, known := ClassOf(k)
		return known
	})
	if !ok {
		return ""
	}
	return k
}

// TagServes reports whether one declared intent tag serves intent.
func TagServes(tag, intent string) bool {
	tag, intent = strings.TrimSpace(tag), strings.TrimSpace(intent)
	if tag == "" || intent == "" {
		return false
	}
	if tag == "*" || strings.EqualFold(tag, intent) {
		return true
	}
	f := CatalogFamilyOf(intent)
	return f != "" && strings.EqualFold(tag, f)
}

// TagsServe reports whether a declared tag list serves intent. An empty list
// is untagged and serves every intent, as before.
func TagsServe(tags []string, intent string) bool {
	if len(tags) == 0 {
		return true
	}
	for _, t := range tags {
		if TagServes(t, intent) {
			return true
		}
	}
	return false
}

// InFamily reports whether intent is owner or a catalog child of owner (its
// catalog family is owner).
func InFamily(owner, intent string) bool {
	if strings.EqualFold(strings.TrimSpace(owner), strings.TrimSpace(intent)) {
		return owner != ""
	}
	f := CatalogFamilyOf(intent)
	return f != "" && strings.EqualFold(f, strings.TrimSpace(owner))
}
