/*
 * ycommon.h -- YOLO 引擎公共定义
 *
 * 设计原则（对应双层架构）：
 *   - 引擎 DLL 层：允许用 C++17，但禁止依赖 C++ 运行时（STL/异常/chrono）
 *   - 所有内存由 ymem arena 管理，不调用 new/malloc
 *   - 零 C++ 异常：/EHs-c- 编译
 *
 * 许可证：引擎算法移植自 tiny-yolo-cpp（MIT），Copyright (c) 其作者
 * 本文件为新增的基础设施层。
 */
#ifndef YOLO_YCOMMON_H
#define YOLO_YCOMMON_H

#include <windows.h>
#include <stddef.h>
#include <stdint.h>

/* ---------- 导出宏 ---------- */
#if defined(YOLO_ENGINE_DLL)
    #define YAPI __declspec(dllexport)
#elif defined(__E_STATIC_LIB) || defined(YOLO_STATIC)
    #define YAPI
#else
    #define YAPI __declspec(dllimport)
#endif

/* ---------- SIMD 级 ---------- */
/*
 * 是否有 FMA3（Haswell 起）。
 * 单独一个开关：FMA 与 AVX2 同代出现但不是同一颗 CPUID 位，
 * 有 AVX2 无 FMA 的机器（如某些 Atom / Excavator）必须走纯乘加路径。
 */
YAPI int ysimd_has_fma(void);

#define YSIMD_SCALAR 0
#define YSIMD_SSE2   1
#define YSIMD_AVX2   2
#define YSIMD_AVX512 3

/* ---------- 热路径内联 / 指针别名 ---------- */
/* 指针别名是编译器最难判定的问题，标注 restrict 后才能向量化并消除运行时检查 */
#if defined(_MSC_VER)
    #define YFORCEINLINE  __forceinline
    #define YRESTRICT     __restrict
    #define YLIKELY(x)    (__builtin_expect(!!(x), 1))
    #define YUNLIKELY(x)  (__builtin_expect(!!(x), 0))
#else
    #define YFORCEINLINE  inline __attribute__((always_inline))
    #define YRESTRICT     __restrict__
    #define YLIKELY(x)    (x)
    #define YUNLIKELY(x)  (x)
#endif

/* ---------- 错误码（替代 C++ 异常） ---------- */
typedef enum {
    YOK = 0,
    YERR_UNKNOWN        = -1,
    YERR_INVALID_ARG    = -2,
    YERR_OUT_OF_MEMORY  = -3,   /* ★ 上游正是在这里崩溃过：所有分配点必须判空 */
    YERR_FILE_NOT_FOUND = -4,
    YERR_PARSE_FAILED   = -5,   /* ONNX 解析失败 */
    YERR_UNSUPPORTED    = -6,   /* 不支持的算子/格式 */
    YERR_NO_GPU         = -7,
    YERR_NOT_INIT       = -8,
    YERR_IO             = -9
} YStatus;

/* 线程局部错误信息（替代 std::runtime_error） */
YAPI const char* ylast_error(void);
YAPI YStatus    yerr_set(const char* fmt, ...);
YAPI void       yerr_clear(void);

/* ---------- 基础类型 ---------- */
typedef int64_t  YInt64;
typedef uint8_t  YByte;
typedef float    YFloat;

/* ---------- QPC 计时（与精准计时模块同源） ---------- */
YAPI YInt64 yqpc_ticks(void);
YAPI YInt64 yqpc_freq(void);
/* 返回微秒 */
YAPI YInt64 yqpc_us_since(YInt64 start_ticks);

/* ---------- SIMD 能力检测 ---------- */
YAPI int  ysimd_level(void);          /* 返回 YSIMD_* */
YAPI const char* ysimd_name(void);    /* "标量"/"SSE2"/"AVX2"/"AVX-512" */

#endif /* YOLO_YCOMMON_H */
