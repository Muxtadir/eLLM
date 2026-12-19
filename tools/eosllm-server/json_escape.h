/*
 * tools/eosllm-server/json_escape.h — minimal JSON string escaping and
 * error-event construction for the HTTP/SSE daemon.
 *
 * Header-only, pure C99, zero deps (matches the engine's policy). The
 * functions are `static` so each translation unit that includes this
 * header gets its own copy; it is included both by main.c (the daemon)
 * and by the unit test runner so the exact bytes the server emits are
 * asserted to be valid JSON.
 *
 * Why this exists: handle_generate() previously built the session_open
 * failure "done" event by splicing eos_last_error() into a format
 * string unescaped and then byte-patching the closing brace, which
 * produced invalid JSON (issue #86). All error-event bytes now flow
 * through eos_json_escape() so quotes, backslashes and control bytes
 * are escaped, and eos_json_error_event() assembles a balanced object.
 */
#ifndef EOSLLM_SERVER_JSON_ESCAPE_H
#define EOSLLM_SERVER_JSON_ESCAPE_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* Append the JSON-escaped form of `src` (a NUL-terminated C string) to
 * `out`, writing at most `cap`-1 bytes plus a NUL terminator. Escapes
 * the characters strict JSON requires: '"' and '\' are backslash-
 * escaped; '\b' '\f' '\n' '\r' '\t' use their short escapes; any other
 * control byte (< 0x20) becomes a \u00XX sequence. Bytes >= 0x20 that
 * are not '"' or '\' (including UTF-8 continuation bytes) pass through
 * unchanged. Output is always NUL-terminated and never overruns `cap`;
 * a value that would not fit is truncated on an escape boundary so the
 * result stays valid JSON when wrapped in quotes.
 *
 * Returns the number of bytes written (excluding the NUL terminator). */
static size_t eos_json_escape(char *out, size_t cap, const char *src) {
    static const char hex[] = "0123456789abcdef";
    size_t w = 0;
    const unsigned char *p = (const unsigned char *)src;

    if (cap == 0) return 0;
    if (src == NULL) { out[0] = '\0'; return 0; }

    for (; *p != '\0'; ++p) {
        unsigned char c = *p;
        /* Worst case for one input byte is the 6-byte \u00XX form; keep
         * one byte in reserve for the NUL so we never truncate inside
         * an escape sequence. */
        if (w + 6 >= cap) break;
        switch (c) {
            case '"':  out[w++] = '\\'; out[w++] = '"';  break;
            case '\\': out[w++] = '\\'; out[w++] = '\\'; break;
            case '\b': out[w++] = '\\'; out[w++] = 'b';  break;
            case '\f': out[w++] = '\\'; out[w++] = 'f';  break;
            case '\n': out[w++] = '\\'; out[w++] = 'n';  break;
            case '\r': out[w++] = '\\'; out[w++] = 'r';  break;
            case '\t': out[w++] = '\\'; out[w++] = 't';  break;
            default:
                if (c < 0x20) {
                    out[w++] = '\\'; out[w++] = 'u';
                    out[w++] = '0';  out[w++] = '0';
                    out[w++] = hex[(c >> 4) & 0xF];
                    out[w++] = hex[c & 0xF];
                } else {
                    out[w++] = (char)c;
                }
                break;
        }
    }
    out[w] = '\0';
    return w;
}

/* Build a well-formed JSON error "done" event into `out`:
 *   {"reason":"error","detail":"<prefix><detail>"}
 * where <prefix> is copied verbatim (caller controls it; it must be a
 * JSON-safe literal such as "session_open: ") and <detail> is escaped
 * via eos_json_escape(). `detail` may be NULL, in which case only the
 * prefix is emitted. The object is always balanced and quoted.
 *
 * Returns 0 on success, -1 if `cap` is too small for even the frame. */
static int eos_json_error_event(char *out, size_t cap,
                                const char *prefix, const char *detail) {
    static const char head[] = "{\"reason\":\"error\",\"detail\":\"";
    static const char tail[] = "\"}";
    size_t w = 0;
    size_t hlen = sizeof(head) - 1;
    size_t tlen = sizeof(tail) - 1;
    const char *pp;

    if (out == NULL || cap < hlen + tlen + 1) return -1;

    memcpy(out, head, hlen);
    w = hlen;

    /* prefix: a trusted literal, still bounded so we never overflow. */
    if (prefix != NULL) {
        for (pp = prefix; *pp != '\0' && w + tlen + 1 < cap; ++pp)
            out[w++] = *pp;
    }

    /* detail: escaped user/engine string. Reserve room for the tail. */
    if (detail != NULL && w + tlen + 1 < cap) {
        w += eos_json_escape(out + w, cap - w - tlen, detail);
    }

    memcpy(out + w, tail, tlen);
    w += tlen;
    out[w] = '\0';
    return 0;
}

#endif /* EOSLLM_SERVER_JSON_ESCAPE_H */
