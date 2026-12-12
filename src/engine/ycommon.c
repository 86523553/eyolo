/*
 * ycommon.c -- 公共实现：错误信息 / QPC 计时 / SIMD 检测
 *
 * 编译：cl /MT /GS- /EHs-c- /GR-
 * 零 C++ 运行时依赖：无 new/malloc/异常/chrono
 */
/*
 * 反向哨兵：基线 TU 绝不能带 /arch:AVX2。
 * 一旦误加，本文件里那些普通循环会被编成 ymm 指令
 * （实测整数循环、结构体拷贝、定长 memset 都会被向量化），
 * 在老 CPU 上执行到就是 #UD，而且链接器不会报任何错。
 */
#ifdef __AVX2__
#error "基线编译单元不能加 /arch:AVX2 —— AVX2 代码只能放在 yavx2.c"
#endif

#include "ycommon.h"
#include "yavx2.h"

#include <stdlib.h>

#include <stdio.h>   /* vsnprintf（CRT 静态库内，安全） */
#include <stdarg.h>

/* ================= 线程局部错误信息 ================= */
/*
 * 上游用 throw std::runtime_error；我们改为线程局部缓冲区。
 * 用 __declspec(thread) 而非 thread_local —— 后者依赖 C++11 TLS 运行时。
 */
#define YERR_MAX 512

/*
 * 不用 __declspec(thread)：静态链接进易语言程序时，这些变量会并入宿主 exe 的
 * .tls 段，退出时由易语言自己的 CRT 统一清理。实测只要库执行过（哪怕什么值都
 * 不返回），程序退出就 0xC0000005。改用 Win32 TLS：数据放在我们自己分配的块里，
 * 宿主完全不知道，也不参与宿主的 .tls 链。
 */
static DWORD g_err_tls = TLS_OUT_OF_INDEXES;

/* 返回线程缓冲区（前 4 字节是"已设置"标志，返回指针跳过它） */
static char* yerr_buf(void)
{
    char* p;
    DWORD idx = g_err_tls;

    if (idx == TLS_OUT_OF_INDEXES) {
        DWORD nidx = TlsAlloc();
        if (nidx == TLS_OUT_OF_INDEXES) return NULL;
        if (InterlockedCompareExchange((volatile LONG*)&g_err_tls,
                                       (LONG)nidx, (LONG)TLS_OUT_OF_INDEXES) != (LONG)TLS_OUT_OF_INDEXES) {
            TlsFree(nidx);          /* 别的线程抢先分配了，用它的 */
            idx = g_err_tls;
        } else {
            idx = nidx;
        }
    }

    p = (char*)TlsGetValue(idx);
    if (!p) {
        p = (char*)LocalAlloc(LPTR, YERR_MAX + 8);
        if (!p) return NULL;
        TlsSetValue(idx, p);
    }
    return p + 4;
}

const char* ylast_error(void)
{
    char* b = yerr_buf();
    if (!b) return "";
    return (*(int*)(b - 4)) ? b : "";
}

YStatus yerr_set(const char* fmt, ...)
{
    char* b = yerr_buf();
    if (!b) return YERR_UNKNOWN;
    if (!fmt) { b[0] = '\0'; *(int*)(b - 4) = 0; return YERR_UNKNOWN; }

    va_list ap;
    va_start(ap, fmt);
    int n = _vsnprintf_s(b, YERR_MAX, _TRUNCATE, fmt, ap);
    va_end(ap);

    if (n < 0) b[0] = '\0';
    *(int*)(b - 4) = 1;
    return YERR_UNKNOWN;
}

void yerr_clear(void)
{
    char* b = yerr_buf();
    if (!b) return;
    b[0] = '\0';
    *(int*)(b - 4) = 0;
}

/* ================= QPC 计时 ================= */
/*
 * 与易语言「精准计时」模块同源（都用 kernel32!QueryPerformanceCounter），
 * 因此两边的时间基准可直接相减。
 *
 * 注意：模块返回毫秒（它内部做 QPF÷1000），本模块返回微秒。
 * 换算关系：微秒 ÷ 1000 = 毫秒。
 */

static LARGE_INTEGER g_freq = { 0, 0 };
static LONG          g_freq_inited = 0;

/* 惰性初始化频率（Win8+ 起 QPF 是常数，只需取一次） */
static void qpc_freq_init(void)
{
    if (InterlockedCompareExchange(&g_freq_inited, 1, 0) == 0) {
        LARGE_INTEGER f;
        if (QueryPerformanceFrequency(&f)) {
            g_freq = f;
        } else {
            g_freq.QuadPart = 0;
        }
    }
}

YInt64 yqpc_freq(void)
{
    qpc_freq_init();
    return g_freq.QuadPart;
}

YInt64 yqpc_ticks(void)
{
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (YInt64)c.QuadPart;
}

YInt64 yqpc_us_since(YInt64 start_ticks)
{
    YInt64 f = yqpc_freq();
    if (f <= 0) return 0;
    /* 先乘后除，避免大数相减丢精度 */
    return (yqpc_ticks() - start_ticks) * 1000000LL / f;
}

/* ================= SIMD 能力检测 ================= */
/*
 * 一次检测，全程复用。
 * 不用 /arch:AVX2 编译整个 TU —— MSVC 不允许同函数混编 AVX2 与标量，
 * 必须靠多文件拆分 + 运行时派发（见 ysimd.h）。
 */

#if defined(_MSC_VER)
#include <intrin.h>
#endif

static int g_simd = -1;   /* -1 = 未检测 */

/*
 * AVX2 内核是否可用（AVX2 + FMA3 都要有）。
 *
 * 放在这个文件（基线 TU，不带 /arch:AVX2）是有意为之：
 * 它是唯一一个必须在无 AVX2 机器上也能跑的判断函数。
 * 带 YOLO_NO_AVX2=1 可强制回落，用于 A/B 对拍。
 */
int yavx2_ok(void)
{
    static int s_cached = -1;
    if (s_cached >= 0) return s_cached;

    {
        const char* off = getenv("YOLO_NO_AVX2");
        if (off && off[0] && off[0] != '0') { s_cached = 0; return 0; }
    }

    /* FMA 与 AVX2 不是同一颗 CPUID 位：部分 Atom / Excavator 有 AVX2 无 FMA3，
       而内核里用了 _mm256_fmadd_ps，缺 FMA 会在那些机器上崩。 */
    s_cached = (ysimd_level() >= YSIMD_AVX2) && ysimd_has_fma();
    return s_cached;
}

int ysimd_has_fma(void)
{
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    int r[4];
    __cpuid(r, 1);
    /* FMA3 = leaf 1 ECX bit12 */
    return (r[2] & (1 << 12)) ? 1 : 0;
#else
    return 0;
#endif
}

int ysimd_level(void)
{
    if (g_simd >= 0) return g_simd;

    int level = YSIMD_SCALAR;

#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    int r[4];
    int have_sse2 = 0, have_avx = 0, have_osxsave = 0, have_avx2 = 0, have_avx512f = 0;

    /* --- SSE2 / AVX / OSXSAVE 全部取自 leaf 1 --- */
    __cpuid(r, 1);
    have_sse2    = (r[3] & (1 << 26)) ? 1 : 0;     /* EDX bit26 */
    have_osxsave = (r[2] & (1 << 27)) ? 1 : 0;     /* ECX bit27 */
    /*
     * AVX 在 ECX[28]，不是 EDX[28]！
     * EDX[28] 是 HTT（超线程），与 AVX 毫无关系。
     *
     * 这个错误在开发机上永远不会暴露：本机 ECX=7FFAFBFF、EDX=BFEBFBFF，
     * 两个 bit 恰好都是 1，读错也得到正确结论。
     * 但 HTT=0 且支持 AVX2 的 CPU（N100 / N97 / N95 / N305 这类
     * Alder Lake-N 纯 E-core 芯片，无超线程）会被判成只有 SSE2，
     * 整条 AVX2 路径静默关闭、无任何日志 —— 现场表现为"这台机器慢一倍"。
     * 这类无风扇边缘盒子恰恰是目标硬件，必须用 ECX。
     */
    have_avx     = (r[2] & (1 << 28)) ? 1 : 0;     /* ECX bit28 = AVX */
    /*注意：不要再对 r 调 __cpuidex(0x80000001)，否则 r[3] 被覆盖后
       上面读到的 AVX 位会变成另一个叶子的值（这正是之前的 bug）。*/

    /* --- AVX2 / AVX512F (leaf 7) --- */
    int r7[4];
    __cpuidex(r7, 7, 0);
    have_avx2    = (r7[1] & (1 <<  5)) ? 1 : 0;    /* EBX bit5  */
    have_avx512f = (r7[1] & (1 << 16)) ? 1 : 0;    /* EBX bit16 */

    /* --- OS 是否真的启用了 YMM/ZMM 状态保存 --- */
    if (have_avx && have_osxsave) {
        unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6) == 0x6) {                 /* bit1 SSE + bit2 YMM */
            if (have_avx2) level = YSIMD_AVX2;
            /* AVX512 需 ZMM_Hi256(bit6) + Hi16_ZMM(bit7) + opmask(bit5) */
            if (have_avx2 && have_avx512f && ((xcr0 & 0xE6) == 0xE6))
                level = YSIMD_AVX512;
        }
    }

    if (level == YSIMD_SCALAR && have_sse2)
        level = YSIMD_SSE2;

    g_simd = level;
#else
    g_simd = YSIMD_SCALAR;
#endif

    return g_simd;
}

const char* ysimd_name(void)
{
    switch (ysimd_level()) {
        case YSIMD_AVX512: return "AVX-512";
        case YSIMD_AVX2:   return "AVX2";
        case YSIMD_SSE2:   return "SSE2";
        default:           return "标量";
    }
}
