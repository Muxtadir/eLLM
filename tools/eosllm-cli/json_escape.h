/*
 * tools/eosllm-cli/json_escape.h — JSON string escaping for the CLI.
 *
 * The --metadata mode prints a model path and string metadata values
 * (general.name, general.author, ...) inside JSON string literals. Those
 * strings come from the model file, so they can hold a double-quote, a
 * backslash or a control byte — all of which make the raw "%s" output
 * invalid JSON (#87). This header escapes one string per the JSON grammar
 * (RFC 8259): \" \\ \b \f \n \r \t for the short forms, and \u00XX for any
 * other control char (U+0000..U+001F). Bytes >= 0x20 (including UTF-8
 * continuation bytes) pass through unchanged — a GGUF metadata string is
 * already UTF-8, so copying its bytes keeps it valid UTF-8 inside the JSON.
 *
 * Header-only and static so it stays local to the CLI: no shared core file
 * is touched. A GGUF-shared escaper would be a better long-term home, but
 * that lives under files another task owns, so the fix is kept here.
 *
 * Forward slash ('/') is left unescaped: "\/" is permitted by JSON but not
 * required, and llama.cpp / python json both emit a bare '/'.
 */
#ifndef EOSLLM_CLI_JSON_ESCAPE_H
#define EOSLLM_CLI_JSON_ESCAPE_H

#include <stddef.h>

/*
 * Escape `src` into `dst` (a buffer of `dst_sz` bytes) as the inside of a
 * JSON string literal (the surrounding quotes are NOT written). The result
 * is always NUL-terminated when dst_sz > 0. Returns the number of bytes
 * that the full escaped form needs, EXCLUDING the NUL (like snprintf): if
 * the return value is >= dst_sz the output was truncated. `src` must be
 * NUL-terminated; a NULL `src` is treated as the empty string.
 */
static size_t json_escape_into(char *dst, size_t dst_sz, const char *src) {
    static const char hex[] = "0123456789abcdef";
    size_t need = 0;   /* total bytes the escaped form needs, sans NUL */
    size_t w    = 0;   /* bytes written to dst so far, sans NUL        */
    const unsigned char *p;

    /* Append one byte to dst if it fits, always bump `need`. */
#define EOS_JE_PUT(ch)                                  \
    do {                                                \
        if (dst_sz > 0 && w + 1 < dst_sz) dst[w++] = (char)(ch); \
        ++need;                                         \
    } while (0)

    if (src == NULL) src = "";
    for (p = (const unsigned char *)src; *p != '\0'; ++p) {
        unsigned char c = *p;
        switch (c) {
        case '\"': EOS_JE_PUT('\\'); EOS_JE_PUT('\"'); break;
        case '\\': EOS_JE_PUT('\\'); EOS_JE_PUT('\\'); break;
        case '\b': EOS_JE_PUT('\\'); EOS_JE_PUT('b');  break;
        case '\f': EOS_JE_PUT('\\'); EOS_JE_PUT('f');  break;
        case '\n': EOS_JE_PUT('\\'); EOS_JE_PUT('n');  break;
        case '\r': EOS_JE_PUT('\\'); EOS_JE_PUT('r');  break;
        case '\t': EOS_JE_PUT('\\'); EOS_JE_PUT('t');  break;
        default:
            if (c < 0x20) {
                /* Other control char: \u00XX. */
                EOS_JE_PUT('\\');
                EOS_JE_PUT('u');
                EOS_JE_PUT('0');
                EOS_JE_PUT('0');
                EOS_JE_PUT(hex[(c >> 4) & 0xF]);
                EOS_JE_PUT(hex[c & 0xF]);
            } else {
                EOS_JE_PUT(c);
            }
            break;
        }
    }

#undef EOS_JE_PUT
    if (dst_sz > 0) dst[w] = '\0';
    return need;
}

#endif /* EOSLLM_CLI_JSON_ESCAPE_H */
