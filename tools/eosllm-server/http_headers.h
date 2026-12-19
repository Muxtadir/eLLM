/*
 * tools/eosllm-server/http_headers.h — HTTP header-name matching.
 *
 * Locating the Content-Length header has to follow RFC 9110 §5.1/§8.6:
 * field names are case-INSENSITIVE, and the name is a token terminated
 * by ':' (optional whitespace is NOT allowed between the name and the
 * colon, but we tolerate it defensively and strip OWS around the value).
 *
 * This was factored out of main.c (#43): the old locator used
 * strstr(req, "Content-Length:"), which is both case-sensitive (so
 * "content-length:" was missed) and unanchored (so "X-Content-Length:"
 * or the literal string inside the body matched). Both are fixed here,
 * and the unit test suite exercises this exact function.
 *
 * Header-only, pure C99, no dependencies — same policy as main.c.
 */
#ifndef EOSLLM_SERVER_HTTP_HEADERS_H
#define EOSLLM_SERVER_HTTP_HEADERS_H

#include <stddef.h>

/* ASCII-only lowercase. HTTP tokens are ASCII, and we must not depend on
 * the C locale (tolower() is locale-sensitive), so fold here. */
static int eos_http_tolower(int c) {
    return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'A' + 32) : c;
}

/* Case-insensitive compare of a NUL-terminated header name against the
 * first strlen(name) bytes of p. Returns 1 when they match. */
static int eos_http_name_eq(const char *p, const char *name) {
    size_t i;
    for (i = 0; name[i] != '\0'; ++i) {
        if (eos_http_tolower((unsigned char)p[i])
            != eos_http_tolower((unsigned char)name[i])) {
            return 0;
        }
    }
    return 1;
}

/*
 * Find the value text of the named header within the header block
 * [req, req + header_len).
 *
 *   - req points at the start of the request (request line first, then
 *     the header lines; header_len is the length of the header block,
 *     typically the index just past the terminating CRLFCRLF).
 *   - The request line (first line) is skipped; only real header lines
 *     are considered.
 *   - The name is matched case-insensitively and anchored: the full
 *     header-name token must be followed (after optional whitespace) by
 *     a ':'. A substring such as "X-Content-Length" does not match
 *     because the character before the matched name is not a line start.
 *   - Leading whitespace after the ':' (OWS) is stripped from the
 *     returned value pointer, per RFC 9110 §5.6.3.
 *   - Returns a pointer to the first value byte of the FIRST matching
 *     header, or NULL when none is present. The returned pointer is
 *     into req; the value runs to the line's CRLF, which the caller's
 *     numeric parser already stops at.
 */
static const char *eos_http_find_header(const char *req, size_t header_len,
                                        const char *name) {
    size_t name_len = 0;
    size_t i = 0;

    while (name[name_len] != '\0') name_len++;

    /* Skip the request line: advance past the first LF. If there is no
     * LF within the header block there are no headers to match. */
    while (i < header_len && req[i] != '\n') i++;
    if (i >= header_len) return NULL;
    i++; /* step past the '\n' onto the first header line */

    while (i < header_len) {
        size_t line_start = i;
        size_t j;

        /* An empty line (CRLF or bare LF) terminates the header block. */
        if (req[i] == '\r' || req[i] == '\n') break;

        /* Does this line start with the name, anchored at line start? */
        if (line_start + name_len <= header_len
            && eos_http_name_eq(req + line_start, name)) {
            j = line_start + name_len;
            /* Optional whitespace, then the required ':'. */
            while (j < header_len && (req[j] == ' ' || req[j] == '\t')) j++;
            if (j < header_len && req[j] == ':') {
                j++; /* past ':' */
                while (j < header_len && (req[j] == ' ' || req[j] == '\t')) j++;
                return req + j;
            }
        }

        /* Not a match: skip to the end of this line (past the next LF). */
        while (i < header_len && req[i] != '\n') i++;
        if (i >= header_len) break;
        i++;
    }
    return NULL;
}

#endif /* EOSLLM_SERVER_HTTP_HEADERS_H */
