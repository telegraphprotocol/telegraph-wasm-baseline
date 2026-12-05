// Package redact keeps secrets out of log lines and error text (MN-135).
package redact

import (
	"errors"
	"net/url"
)

// URL renders raw without userinfo, query or fragment: an API key may sit in
// any of them. A string that is not a URL is returned as "(unparseable url)"
// rather than echoed, since it may still hold a key. A secret in the path
// itself (a token in /bot<token>/) cannot be told from the rest of the path and stays.
func URL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return "(unparseable url)"
	}
	u.User, u.RawQuery, u.ForceQuery, u.Fragment, u.RawFragment = nil, "", false, "", ""
	return u.String()
}

// Err returns err with the URL inside any *url.Error (what http.Client.Do
// returns, with the full URL and query) redacted. Other errors pass through.
func Err(err error) error {
	var ue *url.Error
	if err != nil && errors.As(err, &ue) {
		return &url.Error{Op: ue.Op, URL: URL(ue.URL), Err: ue.Err}
	}
	return err
}
