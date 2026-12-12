/*
 * ystr.c -- 字符串实现（SSO + 堆回退）
 */
#include "ystr.h"
#include "ymem.h"
#include <string.h>

/*
 * 为什么保留 SSO：
 *   ONNX 图里成千上万个节点名，绝大多数是 "Conv_12" 这类短名。
 *   若每个都走 VirtualAlloc，解析期会产生数万次系统调用，明显拖慢加载。
 */
#define YSTR_MIN_HEAP 32

static YStatus ystr_ensure(YStr* s, size_t need)
{
    if (s->heap && s->cap >= need) return YOK;
    if (!s->heap && need <= YSTR_SSO_CAP) return YOK;   /* SSO 够用 */

    size_t newcap = s->cap ? s->cap : YSTR_MIN_HEAP;
    while (newcap < need) {
        size_t n = newcap + (newcap >> 1);   /* 1.5 倍 */
        if (n <= newcap) { newcap = need; break; }   /* 溢出保护 */
        newcap = n;
    }
    if (newcap < need) newcap = need;

    char* p = (char*)yalloc(newcap + 1);
    if (!p) return YERR_OUT_OF_MEMORY;

    if (s->len) {
        const char* old = s->heap ? s->heap : s->sso;
        memcpy(p, old, s->len);
    }
    p[s->len] = '\0';

    if (s->heap) yfree(s->heap, s->cap + 1);
    s->heap = p;
    s->cap  = newcap;
    return YOK;
}

void ystr_init(YStr* s)
{
    if (!s) return;
    s->len   = 0;
    s->cap   = YSTR_SSO_CAP;
    s->heap  = NULL;
    s->sso[0] = '\0';
}

YStatus ystr_assign(YStr* s, const char* src, size_t len)
{
    if (!s || (!src && len)) return YERR_INVALID_ARG;
    if (!src) len = 0;

    YStatus st = ystr_ensure(s, len ? len : 1);
    if (st != YOK) return st;

    char* dst = s->heap ? s->heap : s->sso;
    if (len) memcpy(dst, src, len);
    dst[len] = '\0';
    s->len = len;
    return YOK;
}

YStatus ystr_assign_cstr(YStr* s, const char* src)
{
    if (!src) return ystr_assign(s, NULL, 0);
    return ystr_assign(s, src, strlen(src));
}

YStatus ystr_append(YStr* s, const char* src, size_t len)
{
    if (!s || (!src && len)) return YERR_INVALID_ARG;
    if (len == 0) return YOK;

    YStatus st = ystr_ensure(s, s->len + len);
    if (st != YOK) return st;

    char* dst = s->heap ? s->heap : s->sso;
    memcpy(dst + s->len, src, len);
    s->len += len;
    dst[s->len] = '\0';
    return YOK;
}

void ystr_free(YStr* s)
{
    if (!s) return;
    if (s->heap) {
        yfree(s->heap, s->cap + 1);
        s->heap = NULL;
    }
    s->len    = 0;
    s->cap    = YSTR_SSO_CAP;
    s->sso[0] = '\0';
}

void ystr_clear(YStr* s)
{
    if (!s) return;
    s->len = 0;
    if (s->heap) s->heap[0] = '\0';
    else         s->sso[0]  = '\0';
}

const char* ystr_cstr(const YStr* s)
{
    if (!s) return "";
    return s->heap ? s->heap : s->sso;
}

size_t ystr_len(const YStr* s)
{
    return s ? s->len : 0;
}

int ystr_eq(const YStr* a, const YStr* b)
{
    if (!a || !b) return 0;
    if (a->len != b->len) return 0;
    if (a->len == 0) return 1;
    return memcmp(ystr_cstr(a), ystr_cstr(b), a->len) == 0;
}

int ystr_eq_cstr(const YStr* a, const char* b)
{
    if (!a || !b) return 0;
    size_t bl = strlen(b);
    if (a->len != bl) return 0;
    if (bl == 0) return 1;
    return memcmp(ystr_cstr(a), b, bl) == 0;
}
