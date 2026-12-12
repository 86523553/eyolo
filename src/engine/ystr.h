/*
 * ystr.h -- 字符串（替代 std::string）
 *
 * 用途：ONNX 解析时的节点名、算子名、张量名。
 * 特点：
 *   - 短字符串内联（SSO）：<= 15 字节不分配堆内存，减少 ONNX 解析期的小分配
 *   - 分配走 ymem
 *   - 支持二进制安全的长度记录（ONNX 名字可能含非 ASCII）
 *   - 不做编码转换：ONNX 里的名字是 UTF-8 字节流，原样保存
 */
#ifndef YOLO_YSTR_H
#define YOLO_YSTR_H

#include "ycommon.h"

#define YSTR_SSO_CAP 15   /* 内联容量，不含结尾 0 */

typedef struct YStr {
    size_t len;              /* 字节长度（不含结尾 0） */
    size_t cap;              /* 容量，SSO 时为 YSTR_SSO_CAP */
    char*  heap;             /* 堆缓冲区；SSO 时为 NULL */
    char   sso[YSTR_SSO_CAP + 1];
} YStr;

YAPI void    ystr_init(YStr* s);
YAPI YStatus ystr_assign(YStr* s, const char* src, size_t len);
YAPI YStatus ystr_assign_cstr(YStr* s, const char* src);   /* src 可为 NULL */
YAPI YStatus ystr_append(YStr* s, const char* src, size_t len);
YAPI void    ystr_free(YStr* s);
YAPI void    ystr_clear(YStr* s);

/* 只读访问：始终返回以 0 结尾的指针（SSO 或堆） */
YAPI const char* ystr_cstr(const YStr* s);
YAPI size_t      ystr_len(const YStr* s);

/* 比较（二进制安全）：相等返回 1 */
YAPI int ystr_eq(const YStr* a, const YStr* b);
YAPI int ystr_eq_cstr(const YStr* a, const char* b);

#endif /* YOLO_YSTR_H */
