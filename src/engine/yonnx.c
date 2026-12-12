/*
 * yonnx.c -- 极简 ONNX 解析器实现（纯 C）
 *
 * 与上游 onnx_lite.h 的差异：
 *   1. 用 YPbReader 上下文统一携带 p/end/err，替代 C++ 异常传播
 *   2. 所有 p += len 前校验 len <= 剩余字节（上游多处直接加，畸形模型会越界）
 *   3. dims 过滤策略保持一致（只接受 0 < dim < 100000）
 *   4. raw_data → float_data 的兜底转换保持一致（FLOAT 类型且 float_data 空时）
 *   5. 文件读取用 Win32 API（CreateFile/ReadFile），避免 CRT file I/O
 */
#include "yonnx.h"
#include "ymem.h"

#include <windows.h>
#include <string.h>

/* ================= protobuf 读取上下文 ================= */

typedef struct YPbReader {
    const uint8_t* p;
    const uint8_t* end;
    YStatus        err;
} YPbReader;

static int pb_has(YPbReader* r, size_t n)
{
    return (size_t)(r->end - r->p) >= n;
}

/* 读 varint；超长或越界置错误标志 */
static uint64_t pb_varint(YPbReader* r)
{
    uint64_t result = 0;
    int shift = 0;

    while (r->p < r->end) {
        uint8_t b = *r->p++;
        result |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) return result;
        shift += 7;
        if (shift >= 64) {
            r->err = YERR_PARSE_FAILED;
            yerr_set("ONNX 解析失败：varint 超长（模型文件可能损坏）");
            return 0;
        }
    }
    r->err = YERR_PARSE_FAILED;
    yerr_set("ONNX 解析失败：varint 越界");
    return 0;
}

/* 读 tag，返回字段号，wire_type 出参 */
static uint32_t pb_tag(YPbReader* r, uint32_t* wire_type)
{
    uint64_t tag = pb_varint(r);
    *wire_type = (uint32_t)(tag & 0x07);
    return (uint32_t)(tag >> 3);
}

/* 读 length-delimited 段，返回子区间；失败返回 0 */
static int pb_bytes(YPbReader* r, const uint8_t** out, size_t* out_len)
{
    uint64_t len = pb_varint(r);
    if (r->err) return 0;

    if (len > (uint64_t)(r->end - r->p)) {
        r->err = YERR_PARSE_FAILED;
        yerr_set("ONNX 解析失败：字段长度 %u 超出剩余缓冲 %u 字节",
                 (unsigned)len, (unsigned)(r->end - r->p));
        return 0;
    }
    *out     = r->p;
    *out_len = (size_t)len;
    r->p += len;
    return 1;
}

/* 跳过未知字段 */
static void pb_skip(YPbReader* r, uint32_t wire_type)
{
    switch (wire_type) {
        case 0: pb_varint(r); break;                    /* VARINT */
        case 1:                                          /* FIXED64 */
            if (pb_has(r, 8)) r->p += 8; else r->p = r->end;
            break;
        case 2: {                                        /* LENGTH_DELIMITED */
            const uint8_t* s; size_t n;
            pb_bytes(r, &s, &n);
            break;
        }
        case 5:                                          /* FIXED32 */
            if (pb_has(r, 4)) r->p += 4; else r->p = r->end;
            break;
        default:
            if (r->p < r->end) r->p++;                   /* 未知类型，保守跳 1 字节 */
            break;
    }
}

/* ================= 前向声明 ================= */
static void parse_tensor(YPbReader* r, YOnnxTensor* t);
static void parse_attr(YPbReader* r, YOnnxAttr* a);
static void parse_node(YPbReader* r, YOnnxNode* n);
static void parse_value_info(YPbReader* r, YOnnxValueInfo* v);
static void parse_graph(YPbReader* r, YOnnxModel* m);

/* ================= 子结构初始化/释放 ================= */

static void tensor_init(YOnnxTensor* t)
{
    ystr_init(&t->name);
    yvec_init(&t->dims, sizeof(int64_t), 8);
    yvec_init(&t->float_data, sizeof(float), 0);
    yvec_init(&t->int64_data, sizeof(int64_t), 0);
    yvec_init(&t->raw_data, sizeof(uint8_t), 0);
    t->data_type = YTENSOR_UNDEFINED;
}

static void tensor_free(YOnnxTensor* t)
{
    ystr_free(&t->name);
    yvec_free(&t->dims);
    yvec_free(&t->float_data);
    yvec_free(&t->int64_data);
    yvec_free(&t->raw_data);
}

static void attr_init(YOnnxAttr* a)
{
    ystr_init(&a->name);
    ystr_init(&a->s);
    yvec_init(&a->ints, sizeof(int64_t), 4);
    yvec_init(&a->floats, sizeof(float), 4);
    tensor_init(&a->t);
    a->type  = 0;
    a->has_t = 0;
}

static void attr_free(YOnnxAttr* a)
{
    ystr_free(&a->name);
    ystr_free(&a->s);
    yvec_free(&a->ints);
    yvec_free(&a->floats);
    tensor_free(&a->t);
}

static void node_init(YOnnxNode* n)
{
    ystr_init(&n->op_type);
    ystr_init(&n->name);
    yvec_init(&n->inputs, sizeof(YStr), 4);
    yvec_init(&n->outputs, sizeof(YStr), 4);
    yvec_init(&n->attributes, sizeof(YOnnxAttr), 4);
}

static void node_free(YOnnxNode* n)
{
    ystr_free(&n->op_type);
    ystr_free(&n->name);

    /* inputs/outputs 里每个 YStr 都有自己的堆缓冲 */
    for (size_t i = 0; i < yvec_size(&n->inputs); i++)
        ystr_free((YStr*)yvec_at(&n->inputs, i));
    yvec_free(&n->inputs);

    for (size_t i = 0; i < yvec_size(&n->outputs); i++)
        ystr_free((YStr*)yvec_at(&n->outputs, i));
    yvec_free(&n->outputs);

    for (size_t i = 0; i < yvec_size(&n->attributes); i++)
        attr_free((YOnnxAttr*)yvec_at(&n->attributes, i));
    yvec_free(&n->attributes);
}

static void value_info_init(YOnnxValueInfo* v)
{
    ystr_init(&v->name);
    yvec_init(&v->dims, sizeof(int64_t), 0);
    v->data_type       = YTENSOR_UNDEFINED;
    v->has_dynamic_dim = 0;
}

static void value_info_free(YOnnxValueInfo* v)
{
    ystr_free(&v->name);
    yvec_free(&v->dims);
}

/* ================= TensorProto ================= */

static void parse_tensor(YPbReader* r, YOnnxTensor* t)
{
    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        switch (f) {
            case 1: {   /* dims (repeated int64) */
                if (wt == 0) {
                    int64_t d = (int64_t)pb_varint(r);
                    if (d > 0 && d < 100000) *(int64_t*)yvec_push(&t->dims) = d;
                } else if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YPbReader sub = { s, s + n, YOK };
                    while (sub.p < sub.end && !sub.err) {
                        int64_t d = (int64_t)pb_varint(&sub);
                        if (sub.err) return;
                        if (d > 0 && d < 100000) *(int64_t*)yvec_push(&t->dims) = d;
                    }
                } else pb_skip(r, wt);
                break;
            }
            case 2:     /* data_type (int32) */
                if (wt == 0) t->data_type = (int32_t)pb_varint(r);
                else pb_skip(r, wt);
                break;

            case 4: {   /* float_data (repeated float) */
                if (wt == 2) {          /* packed */
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    size_t count = n / 4;
                    if (count) {
                        float* dst = (float*)yvec_push_n(&t->float_data, count);
                        if (dst) memcpy(dst, s, count * 4);
                    }
                } else if (wt == 5) {   /* 单个 fixed32 */
                    if (!pb_has(r, 4)) { r->p = r->end; return; }
                    float v;
                    memcpy(&v, r->p, 4);
                    r->p += 4;
                    *(float*)yvec_push(&t->float_data) = v;
                } else pb_skip(r, wt);
                break;
            }
            case 7: {   /* int64_data (repeated int64) */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YPbReader sub = { s, s + n, YOK };
                    while (sub.p < sub.end && !sub.err) {
                        int64_t v = (int64_t)pb_varint(&sub);
                        if (sub.err) return;
                        *(int64_t*)yvec_push(&t->int64_data) = v;
                    }
                } else if (wt == 0) {
                    *(int64_t*)yvec_push(&t->int64_data) = (int64_t)pb_varint(r);
                } else pb_skip(r, wt);
                break;
            }
            case 8: {   /* name */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    ystr_assign(&t->name, (const char*)s, n);
                } else pb_skip(r, wt);
                break;
            }
            case 9: {   /* raw_data */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    if (n) {
                        uint8_t* dst = (uint8_t*)yvec_push_n(&t->raw_data, n);
                        if (dst) memcpy(dst, s, n);
                    }
                } else pb_skip(r, wt);
                break;
            }
            default:
                pb_skip(r, wt);
                break;
        }
    }

    /*
     * 兜底：FLOAT 类型且只给了 raw_data 时，转成 float_data。
     * 与上游一致 —— 但上游把 INT64 也按 4 字节读导致过垃圾 shape，
     * 这里只对 FLOAT 做转换，INT64 保持 raw_data 由消费方按 8 字节读。
     */
    /*
     * 这里原本把 raw_data 再整块复制进 float_data：80MB 模型等于多一次 80MB
     * 分配 + 80MB memcpy（实测约 30~40ms，峰值内存翻倍）。
     * build_tensor_from_onnx 的 float 分支本来就支持「float_data 为空时直接读
     * raw_data」（按 4 字节/元素），且零拷贝引用路径也用的是同一个指针，
     * 所以这次复制纯属冗余，已删除。int64/int32 权重仍按 raw_data 读取，不受影响。
     */
}

/* ================= AttributeProto ================= */

static void parse_attr(YPbReader* r, YOnnxAttr* a)
{
    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        switch (f) {
            case 1: {   /* name */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    ystr_assign(&a->name, (const char*)s, n);
                } else pb_skip(r, wt);
                break;
            }
            case 20:    /* type */
                if (wt == 0) a->type = (int32_t)pb_varint(r);
                else pb_skip(r, wt);
                break;

            case 2:     /* f (单个 float) */
                if (wt == 5) {
                    if (!pb_has(r, 4)) { r->p = r->end; return; }
                    float v; memcpy(&v, r->p, 4); r->p += 4;
                    *(float*)yvec_push(&a->floats) = v;
                } else pb_skip(r, wt);
                break;

            case 3:     /* i (单个 int64) */
                if (wt == 0) *(int64_t*)yvec_push(&a->ints) = (int64_t)pb_varint(r);
                else pb_skip(r, wt);
                break;

            case 4: {   /* s (字符串/字节串) */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    ystr_assign(&a->s, (const char*)s, n);
                } else pb_skip(r, wt);
                break;
            }
            case 5: {   /* t (内嵌 TensorProto) */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YPbReader sub = { s, s + n, YOK };
                    parse_tensor(&sub, &a->t);
                    if (sub.err) { r->err = sub.err; return; }
                    a->has_t = 1;
                } else pb_skip(r, wt);
                break;
            }
            case 7: {   /* floats */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    size_t count = n / 4;
                    if (count) {
                        float* dst = (float*)yvec_push_n(&a->floats, count);
                        if (dst) memcpy(dst, s, count * 4);
                    }
                } else if (wt == 5) {
                    if (!pb_has(r, 4)) { r->p = r->end; return; }
                    float v; memcpy(&v, r->p, 4); r->p += 4;
                    *(float*)yvec_push(&a->floats) = v;
                } else pb_skip(r, wt);
                break;
            }
            case 8: {   /* ints */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YPbReader sub = { s, s + n, YOK };
                    while (sub.p < sub.end && !sub.err) {
                        int64_t v = (int64_t)pb_varint(&sub);
                        if (sub.err) return;
                        *(int64_t*)yvec_push(&a->ints) = v;
                    }
                } else if (wt == 0) {
                    *(int64_t*)yvec_push(&a->ints) = (int64_t)pb_varint(r);
                } else pb_skip(r, wt);
                break;
            }
            case 9:     /* strings（用不到，跳过） */
            case 6:     /* g (子图) */
            case 14:    /* tp */
            case 22:    /* sparse_tensor */
                pb_skip(r, wt);
                break;

            default:
                pb_skip(r, wt);
                break;
        }
    }
}

/* ================= NodeProto ================= */

static void parse_node(YPbReader* r, YOnnxNode* n)
{
    node_init(n);

    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        switch (f) {
            case 1: {   /* input (repeated string) */
                if (wt == 2) {
                    const uint8_t* s; size_t len;
                    if (!pb_bytes(r, &s, &len)) return;
                    YStr* e = (YStr*)yvec_push(&n->inputs);
                    if (e) { ystr_init(e); ystr_assign(e, (const char*)s, len); }
                } else pb_skip(r, wt);
                break;
            }
            case 2: {   /* output */
                if (wt == 2) {
                    const uint8_t* s; size_t len;
                    if (!pb_bytes(r, &s, &len)) return;
                    YStr* e = (YStr*)yvec_push(&n->outputs);
                    if (e) { ystr_init(e); ystr_assign(e, (const char*)s, len); }
                } else pb_skip(r, wt);
                break;
            }
            case 3: {   /* name */
                if (wt == 2) {
                    const uint8_t* s; size_t len;
                    if (!pb_bytes(r, &s, &len)) return;
                    ystr_assign(&n->name, (const char*)s, len);
                } else pb_skip(r, wt);
                break;
            }
            case 4: {   /* op_type */
                if (wt == 2) {
                    const uint8_t* s; size_t len;
                    if (!pb_bytes(r, &s, &len)) return;
                    ystr_assign(&n->op_type, (const char*)s, len);
                } else pb_skip(r, wt);
                break;
            }
            case 5: {   /* attribute (repeated AttributeProto) */
                if (wt == 2) {
                    const uint8_t* s; size_t len;
                    if (!pb_bytes(r, &s, &len)) return;
                    YOnnxAttr* a = (YOnnxAttr*)yvec_push(&n->attributes);
                    if (!a) return;
                    attr_init(a);
                    YPbReader sub = { s, s + len, YOK };
                    parse_attr(&sub, a);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            default:
                pb_skip(r, wt);   /* doc_string(6)、domain(7) 等 */
                break;
        }
    }
}

/* ================= ValueInfoProto / TypeProto ================= */

static void parse_type(YPbReader* r, YOnnxValueInfo* v)
{
    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        if (f == 1 && wt == 2) {          /* tensor_type */
            const uint8_t* s; size_t n;
            if (!pb_bytes(r, &s, &n)) return;
            YPbReader sub = { s, s + n, YOK };

            while (sub.p < sub.end && !sub.err) {
                uint32_t swt;
                uint32_t sf = pb_tag(&sub, &swt);
                if (sub.err) { r->err = sub.err; return; }

                if (sf == 1 && swt == 0) {          /* elem_type */
                    v->data_type = (int32_t)pb_varint(&sub);
                } else if (sf == 2 && swt == 2) {   /* shape */
                    const uint8_t* ss; size_t sn;
                    if (!pb_bytes(&sub, &ss, &sn)) break;
                    YPbReader sh = { ss, ss + sn, YOK };

                    while (sh.p < sh.end && !sh.err) {
                        uint32_t hwt;
                        uint32_t hf = pb_tag(&sh, &hwt);
                        if (sh.err) break;
                        if (hf == 1 && hwt == 2) {   /* dim */
                            const uint8_t* ds; size_t dn;
                            if (!pb_bytes(&sh, &ds, &dn)) break;
                            YPbReader dr = { ds, ds + dn, YOK };
                            while (dr.p < dr.end && !dr.err) {
                                uint32_t dwt;
                                uint32_t df = pb_tag(&dr, &dwt);
                                if (dr.err) break;
                                if (df == 1 && dwt == 0) {   /* dim_value */
                                    int64_t d = (int64_t)pb_varint(&dr);
                                    if (d > 0 && d < 100000)
                                        *(int64_t*)yvec_push(&v->dims) = d;
                                } else if (df == 2 && dwt == 2) {  /* dim_param 符号维 */
                                    const uint8_t* ps; size_t pn;
                                    if (pb_bytes(&dr, &ps, &pn))
                                        v->has_dynamic_dim = 1;    /* 记录动态维 */
                                } else pb_skip(&dr, dwt);
                            }
                        } else pb_skip(&sh, hwt);
                    }
                } else pb_skip(&sub, swt);
            }
        } else pb_skip(r, wt);
    }
}

static void parse_value_info(YPbReader* r, YOnnxValueInfo* v)
{
    value_info_init(v);

    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        if (f == 1 && wt == 2) {          /* name */
            const uint8_t* s; size_t n;
            if (!pb_bytes(r, &s, &n)) return;
            ystr_assign(&v->name, (const char*)s, n);
        } else if (f == 2 && wt == 2) {   /* type */
            const uint8_t* s; size_t n;
            if (!pb_bytes(r, &s, &n)) return;
            YPbReader sub = { s, s + n, YOK };
            parse_type(&sub, v);
            if (sub.err) { r->err = sub.err; return; }
        } else pb_skip(r, wt);
    }
}

/* ================= GraphProto ================= */

static void parse_graph(YPbReader* r, YOnnxModel* m)
{
    while (r->p < r->end && !r->err) {
        uint32_t wt;
        uint32_t f = pb_tag(r, &wt);
        if (r->err) return;

        switch (f) {
            case 1: {   /* node */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YOnnxNode* node = (YOnnxNode*)yvec_push(&m->nodes);
                    if (!node) return;
                    YPbReader sub = { s, s + n, YOK };
                    parse_node(&sub, node);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            case 5: {   /* initializer（权重） */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YOnnxTensor* t = (YOnnxTensor*)yvec_push(&m->initializers);
                    if (!t) return;
                    tensor_init(t);
                    YPbReader sub = { s, s + n, YOK };
                    parse_tensor(&sub, t);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            case 11: {  /* input */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YOnnxValueInfo* v = (YOnnxValueInfo*)yvec_push(&m->inputs);
                    if (!v) return;
                    YPbReader sub = { s, s + n, YOK };
                    parse_value_info(&sub, v);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            case 12: {  /* output */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YOnnxValueInfo* v = (YOnnxValueInfo*)yvec_push(&m->outputs);
                    if (!v) return;
                    YPbReader sub = { s, s + n, YOK };
                    parse_value_info(&sub, v);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            case 13: {  /* value_info */
                if (wt == 2) {
                    const uint8_t* s; size_t n;
                    if (!pb_bytes(r, &s, &n)) return;
                    YOnnxValueInfo* v = (YOnnxValueInfo*)yvec_push(&m->value_info);
                    if (!v) return;
                    YPbReader sub = { s, s + n, YOK };
                    parse_value_info(&sub, v);
                    if (sub.err) { r->err = sub.err; return; }
                } else pb_skip(r, wt);
                break;
            }
            default:
                pb_skip(r, wt);   /* name(2)、doc_string(10)、sparse_initializer(15) 等 */
                break;
        }
    }
}

/* ================= 模型生命周期 ================= */

void yonnx_model_init(YOnnxModel* m)
{
    if (!m) return;
    /* 初始容量给 0：惰性分配，空模型不占用任何内存 */
    yvec_init(&m->nodes, sizeof(YOnnxNode), 0);
    yvec_init(&m->initializers, sizeof(YOnnxTensor), 0);
    yvec_init(&m->inputs, sizeof(YOnnxValueInfo), 0);
    yvec_init(&m->outputs, sizeof(YOnnxValueInfo), 0);
    yvec_init(&m->value_info, sizeof(YOnnxValueInfo), 0);
}

void yonnx_model_free(YOnnxModel* m)
{
    if (!m) return;

    for (size_t i = 0; i < yvec_size(&m->nodes); i++)
        node_free((YOnnxNode*)yvec_at(&m->nodes, i));
    yvec_free(&m->nodes);

    for (size_t i = 0; i < yvec_size(&m->initializers); i++)
        tensor_free((YOnnxTensor*)yvec_at(&m->initializers, i));
    yvec_free(&m->initializers);

    for (size_t i = 0; i < yvec_size(&m->inputs); i++)
        value_info_free((YOnnxValueInfo*)yvec_at(&m->inputs, i));
    yvec_free(&m->inputs);

    for (size_t i = 0; i < yvec_size(&m->outputs); i++)
        value_info_free((YOnnxValueInfo*)yvec_at(&m->outputs, i));
    yvec_free(&m->outputs);

    for (size_t i = 0; i < yvec_size(&m->value_info); i++)
        value_info_free((YOnnxValueInfo*)yvec_at(&m->value_info, i));
    yvec_free(&m->value_info);
}

/* ================= 解析入口 ================= */

YStatus yonnx_parse_memory(const void* data, size_t size, YOnnxModel* out)
{
    if (!out) {
        yerr_set("ONNX 解析失败：输出参数为空");
        return YERR_INVALID_ARG;
    }

    /* 先置为空模型，保证调用方任何时候 free 都安全 */
    yonnx_model_init(out);

    if (!data || size == 0) {
        yerr_set("ONNX 解析失败：数据为空");
        return YERR_INVALID_ARG;
    }

    YPbReader r = { (const uint8_t*)data, (const uint8_t*)data + size, YOK };

    /* ModelProto：只要 graph(7) */
    int found_graph = 0;
    while (r.p < r.end && !r.err) {
        uint32_t wt;
        uint32_t f = pb_tag(&r, &wt);
        if (r.err) break;

        if (f == 7 && wt == 2) {
            const uint8_t* s; size_t n;
            if (!pb_bytes(&r, &s, &n)) break;
            YPbReader g = { s, s + n, YOK };
            parse_graph(&g, out);
            if (g.err) { r.err = g.err; break; }
            found_graph = 1;
        } else {
            pb_skip(&r, wt);   /* ir_version(1)、producer(2)、opset_import(8) 等 */
        }
    }

    if (r.err) {
        yonnx_model_free(out);
        yonnx_model_init(out);
        if (ylast_error()[0] == '\0')
            yerr_set("ONNX 解析失败：模型结构损坏");
        return r.err;
    }

    if (!found_graph) {
        yonnx_model_free(out);
        yonnx_model_init(out);
        yerr_set("ONNX 解析失败：未找到计算图（是否传入了非 ONNX 文件？）");
        return YERR_PARSE_FAILED;
    }

    if (yvec_size(&out->nodes) == 0) {
        yonnx_model_free(out);
        yonnx_model_init(out);
        yerr_set("ONNX 解析失败：计算图为空");
        return YERR_PARSE_FAILED;
    }

    return YOK;
}

YStatus yonnx_parse_file(const char* path, YOnnxModel* out)
{
    if (!path || !out) {
        yerr_set("加载模型失败：路径为空");
        return YERR_INVALID_ARG;
    }

    /* 用 Win32 API 读文件，避免 CRT 的 fopen/stdio 依赖 */
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        yerr_set("加载模型失败：无法打开文件 \"%s\"（错误码 %u）",
                 path, (unsigned)GetLastError());
        return YERR_FILE_NOT_FOUND;
    }

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) {
        CloseHandle(h);
        yerr_set("加载模型失败：文件为空或无法读取大小");
        return YERR_IO;
    }

    /* 32 位地址空间下，超大模型无法一次读入 */
    if (sz.QuadPart > (LONGLONG)(256 * 1024 * 1024)) {
        CloseHandle(h);
        yerr_set("加载模型失败：模型过大（%lld 字节，上限 256MB）",
                 (long long)sz.QuadPart);
        return YERR_OUT_OF_MEMORY;
    }

    size_t size = (size_t)sz.QuadPart;

    /*
     * 优先用内存映射：模型 10~90MB，原来要「堆分配 + 全量 ReadFile + 用完 free」，
     * 80MB 模型光这一步就 40~80ms，还会在 32 位地址空间里多占一份峰值内存。
     * 映射后解析器直接读页，解析完立刻解除映射（权重在解析时已复制进图里）。
     */
    {
        HANDLE hm = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
        if (hm) {
            const void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
            if (view) {
                YStatus st = yonnx_parse_memory(view, size, out);
                UnmapViewOfFile(view);
                CloseHandle(hm);
                CloseHandle(h);
                return st;
            }
            CloseHandle(hm);
        }
    }

    /* 映射失败（网络盘/权限/低内存碎片）回退到整块读取 */
    uint8_t* buf = (uint8_t*)yalloc(size);
    if (!buf) {
        CloseHandle(h);
        yerr_set("加载模型失败：无法分配 %u 字节读取缓冲", (unsigned)size);
        return YERR_OUT_OF_MEMORY;
    }

    DWORD total = 0;
    while (total < size) {
        DWORD got = 0;
        DWORD want = (DWORD)((size - total) > 0x10000000u ? 0x10000000u : (size - total));
        if (!ReadFile(h, buf + total, want, &got, NULL) || got == 0) break;
        total += got;
    }
    CloseHandle(h);

    if (total != size) {
        yfree(buf, size);
        yerr_set("加载模型失败：文件读取不完整（%u/%u 字节）",
                 (unsigned)total, (unsigned)size);
        return YERR_IO;
    }

    {
        YStatus st = yonnx_parse_memory(buf, size, out);
        yfree(buf, size);
        return st;
    }
}

/* ================= 查询 ================= */

const YOnnxTensor* yonnx_find_initializer(const YOnnxModel* m, const char* name)
{
    if (!m || !name) return NULL;
    size_t n = yvec_size(&m->initializers);
    for (size_t i = 0; i < n; i++) {
        const YOnnxTensor* t = (const YOnnxTensor*)yvec_at(&m->initializers, i);
        if (t && ystr_eq_cstr(&t->name, name)) return t;
    }
    return NULL;
}

const YOnnxValueInfo* yonnx_find_value_info(const YOnnxModel* m, const char* name)
{
    if (!m || !name) return NULL;

    size_t n = yvec_size(&m->value_info);
    for (size_t i = 0; i < n; i++) {
        const YOnnxValueInfo* v = (const YOnnxValueInfo*)yvec_at(&m->value_info, i);
        if (v && ystr_eq_cstr(&v->name, name)) return v;
    }
    return NULL;
}

int yonnx_node_count(const YOnnxModel* m)
{
    return m ? (int)yvec_size(&m->nodes) : 0;
}

size_t yonnx_weight_bytes(const YOnnxModel* m)
{
    if (!m) return 0;
    size_t total = 0;
    size_t n = yvec_size(&m->initializers);
    for (size_t i = 0; i < n; i++) {
        const YOnnxTensor* t = (const YOnnxTensor*)yvec_at(&m->initializers, i);
        if (!t) continue;
        total += yvec_size(&t->float_data) * 4;
        total += yvec_size(&t->int64_data) * 8;
        total += yvec_size(&t->raw_data);
    }
    return total;
}
