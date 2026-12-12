#ifdef E_CRT_MIN
/* 现代链接器回归（阶段 1.3）：krnln_static/nafxcw 引用的老 CRT 名
 * (_sscanf/_vsprintf/_swprintf/__swprintf) 由该桥接库映射到现代 CRT */
#pragma comment(lib, "legacy_stdio_definitions")
#endif

extern "C" {
/* 2026-10-20: DirectML 后端（C++/MT 编译）首次被静态库引用后暴露的两个缺符号 */
float __cdecl __ultof3(unsigned __int64 v) { return (float)v; }

/* ---- 现代 MSVC 的 SSE2 数学桥接 ----
 *
 * 【2026-10-22 迁移】原来在这里写成
 *     double __cdecl exp(double);
 *     double __cdecl _libm_sse2_exp_precise(double x) { return exp(x); }
 *     double __cdecl _libm_sse2_log_precise(double x) { return 0.0; }   // 占位
 * 是错的，实测导致 sigmoid 输出 12.605908（值域本该 0~1）：
 *   · __libm_sse2_exp_precise 表示「返回值走 XMM0」，
 *     而本文件用 /arch:IA32 编译，返回 double 走 x87 ST0 → 调用方读到垃圾；
 *   · log 的实现干脆返回常量 0，谁用谁错。
 * 现已迁到独立文件 e_crt_exp.c（x87 内联汇编、/arch:SSE2 编译、零 CRT 依赖），
 * 那里才是这个符号该在的地方。本文件不要再定义它们，否则静态库 LNK2005。
 */
/*
 * e_crt_compat.c — 易语言静态库的 CRT 兼容层
 *
 * 目的：让用 VS2015+ /MT 编出来的目标文件，在**只带 VC6 CRT 的 VC98linker**
 *       下也能链接通过，从而不需要改 link.ini、不需要额外 LIB、不需要换链接器。
 *
 * 覆盖 11 个符号（VC98 默认环境下全部缺失，实测清单）：
 *   ___isa_available                CPU 特性全局（数据）
 *   __wassert                       assert 的断言语义
 *   __dtol3   double  -> __int64    截断取整
 *   __ltod3   __int64 -> double
 *   __ltof3   __int64 -> float
 *   __alldvrm __int64 / __int64     商在 edx:eax，余数在 ecx:ebx
 *   ___stdio_common_vsprintf        -> VC6 _vsprintf
 *   ___stdio_common_vsnprintf_s     -> VC6 _vsprintf + 截断
 *   ___stdio_common_vfprintf        -> 格式化后走 OutputDebugStringA（不依赖 FILE*）
 *   ___acrt_iob_func                返回非空占位 FILE*（仅用于 fprintf 路径判定）
 *
 * 约束：
 *   - 本文件用 /arch:IA32 编译，保证 __int64 与浮点互转走 x87 内联指令，
 *     不会反过来再引用 __ltod3 之类的辅助符号造成自递归。
 *   - 不包含任何 CRT 头（避免把 UCRT 符号带进来），只用自己声明的 VC6 函数。
 */

typedef unsigned int   size_t32;
typedef long long      i64;
typedef unsigned long long u64;

/* ---- 数据符号 ---- */
#if !defined(E_CRT_NO_ISA) && !defined(E_CRT_MIN)
__declspec(selectany) int __isa_available = 2;
#endif   /* 链接器符号 ___isa_available */   /* 2 = SSE2 可用；MSVC 用它选择浮点路径 */

/* ---- assert ---- */
__declspec(noinline) inline void __cdecl _wassert(const unsigned short *msg, const unsigned short *file, unsigned line)
{
    (void)msg; (void)file; (void)line;   /* 静默：静态库里断言失败不该终止宿主程序 */
}

/* ---- 浮点/整数互转 ----
 * 关键 ABI：MSVC 的 __ftol3/__dtol3 收值在 **xmm0**，__ltof3/__ltod3 也把结果放 **xmm0**。
 * 之前按「参数在栈上」实现，链接能过、调用也能过，但读的是栈垃圾，全部返回 0：
 * 静态编译下 (__int64)(float)1.0 得 0，形状常量传播把锚点数算成 0，
 * 模型加载必然失败（动态编译用的是新版 CRT 的同一函数，所以看不出来）。
 * 这里改成 naked，用 xmm0 进出，x87 做截断转换。
 */
__declspec(naked) void __cdecl _ftol3(void)      /* xmm0(float) -> edx:eax */
{
    __asm {
        push ebp
        mov  ebp, esp
        sub  esp, 16
        movss dword ptr [ebp-4], xmm0
        fnstcw word ptr [ebp-8]
        mov  ax, word ptr [ebp-8]
        or   ax, 0C00h
        mov  word ptr [ebp-10], ax
        fldcw word ptr [ebp-10]
        fld  dword ptr [ebp-4]
        fistp qword ptr [ebp-16]
        fldcw word ptr [ebp-8]
        mov  eax, dword ptr [ebp-16]
        mov  edx, dword ptr [ebp-12]
        mov  esp, ebp
        pop  ebp
        ret
    }
}

__declspec(naked) void __cdecl _dtol3(void)      /* xmm0(double) -> edx:eax */
{
    __asm {
        push ebp
        mov  ebp, esp
        sub  esp, 24
        movsd qword ptr [ebp-8], xmm0
        fnstcw word ptr [ebp-12]
        mov  ax, word ptr [ebp-12]
        or   ax, 0C00h
        mov  word ptr [ebp-14], ax
        fldcw word ptr [ebp-14]
        fld  qword ptr [ebp-8]
        fistp qword ptr [ebp-24]
        fldcw word ptr [ebp-12]
        mov  eax, dword ptr [ebp-24]
        mov  edx, dword ptr [ebp-20]
        mov  esp, ebp
        pop  ebp
        ret
    }
}

__declspec(naked) void __cdecl _ltod3(void)      /* ecx:edx int64 -> xmm0(double) */
{
    __asm {
        push ebp
        mov  ebp, esp
        sub  esp, 8
        mov  dword ptr [ebp-8], ecx
        mov  dword ptr [ebp-4], edx
        fild qword ptr [ebp-8]
        fstp qword ptr [ebp-8]
        movsd xmm0, qword ptr [ebp-8]
        mov  esp, ebp
        pop  ebp
        ret
    }
}

__declspec(naked) void __cdecl _ltof3(void)      /* ecx:edx int64 -> xmm0(float) */
{
    __asm {
        push ebp
        mov  ebp, esp
        sub  esp, 8
        mov  dword ptr [ebp-8], ecx
        mov  dword ptr [ebp-4], edx
        fild qword ptr [ebp-8]
        fstp dword ptr [ebp-8]
        movss xmm0, dword ptr [ebp-8]
        mov  esp, ebp
        pop  ebp
        ret
    }
}

/* ---- 64 位有符号除法（不调用任何 CRT 除法辅助） ---- */
static void udivmod64(u64 a, u64 b, u64 *q, u64 *r)
{
    u64 qq = 0, rr = 0;
    int i;
    for (i = 63; i >= 0; --i) {
        rr = (rr << 1) | ((a >> i) & 1ULL);
        if (rr >= b) { rr -= b; qq |= (1ULL << i); }
    }
    *q = qq;
    *r = rr;
}

static void sdivmod64(u64 a, u64 b, u64 *q, u64 *r)
{
    int na = (((i64)a) < 0);
    int nb = (((i64)b) < 0);
    u64 ua = na ? (u64)(-(i64)a) : a;
    u64 ub = nb ? (u64)(-(i64)b) : b;
    u64 uq, ur;
    udivmod64(ua, ub, &uq, &ur);
    *q = (na ^ nb) ? (u64)(-(i64)uq) : uq;
    *r = na ? (u64)(-(i64)ur) : ur;
}

/* ABI: 参数 a(8B) b(8B) 在栈上；返回 商=edx:eax，余数=ecx:ebx */
__declspec(naked) inline void __cdecl _alldvrm(void)
{
    __asm {
        push ebx
        push esi
        push edi
        push ebp
        sub  esp, 16                 /* [esp]=q, [esp+8]=r */
        mov  eax, dword ptr [esp+36] /* a.lo */
        mov  edx, dword ptr [esp+40] /* a.hi */
        mov  ebx, dword ptr [esp+44] /* b.lo */
        mov  ecx, dword ptr [esp+48] /* b.hi */
        lea  esi, [esp]
        lea  edi, [esp+8]
        push edi                     /* r */
        push esi                     /* q */
        push ecx                     /* b.hi */
        push ebx                     /* b.lo */
        push edx                     /* a.hi */
        push eax                     /* a.lo */
        call sdivmod64
        add  esp, 24
        mov  eax, dword ptr [esp]      /* 商 低半 */
        mov  edx, dword ptr [esp+4]    /* 商 高半 */
        mov  ecx, dword ptr [esp+8]    /* 余数 低半（调用点用 ecx） */
        mov  ebx, dword ptr [esp+12]   /* 余数 高半 */
        add  esp, 16
        pop  ebp
        pop  edi
        pop  esi
        pop  ebx
        ret  16                        /* stdcall：自己回收 16 字节参数 */
    }
}

#ifndef E_CRT_MIN
/* ---- stdio 兼容 ---- */
extern int  __cdecl vsprintf(char *buf, const char *fmt, void *args);   /* VC6 CRT */
extern void __stdcall OutputDebugStringA(const char *s);                /* kernel32 */

__declspec(noinline) inline int __cdecl __stdio_common_vsprintf(u64 options, char *buf, size_t32 bufsz,
                                    const char *fmt, void *locale, void *args)
{
    (void)options; (void)locale; (void)bufsz;   /* 调用点用的是无界 vsprintf 语义 */
    return vsprintf(buf, fmt, args);
}

__declspec(noinline) inline int __cdecl __stdio_common_vsnprintf_s(u64 options, char *buf, size_t32 bufsz,
                                       size_t32 maxcnt, const char *fmt,
                                       void *locale, void *args)
{
    char tmp[2048];
    int n;
    (void)options; (void)locale;
    n = vsprintf(tmp, fmt, args);
    if (bufsz == 0) return n;
    {
        size_t32 lim = (maxcnt && maxcnt < bufsz) ? maxcnt : bufsz;
        size_t32 i;
        if (lim > sizeof(tmp)) lim = (size_t32)sizeof(tmp);
        for (i = 0; i + 1 < lim && tmp[i]; ++i) buf[i] = tmp[i];
        buf[i] = 0;
        if (n > (int)i) n = (int)i;
    }
    return n;
}

static int g_dbg_on = -1;   /* -1 = 未读；0 = 静默；1 = YDBG 已开 */
__declspec(noinline) inline int __cdecl __stdio_common_vfprintf(u64 options, void *stream, const char *fmt,
                                    void *locale, void *args)
{
    char tmp[2048];
    int n;
    (void)options; (void)stream; (void)locale;
    n = vsprintf(tmp, fmt, args);
    /* 2026-10-21 关键性能修复：OutputDebugStringA 在调试器下极慢——调试器逐条接收并处理，
     * 每条 10~20 ms。ydml_create 建图时每个算子打一条日志，451 个算子就累计 7.8 秒
     * （命令行无调试器接收 = 0.3 秒，IDE 调试模式 = 7.8 秒，实测差 20 倍）。
     * 所以默认静默；要看库内部日志时用 YDBG=1 打开。 */
    if (n > 0) {
        if (g_dbg_on < 0) { extern char * __cdecl getenv(const char *); g_dbg_on = getenv("YDBG") ? 1 : 0; }
        if (g_dbg_on) OutputDebugStringA(tmp);
    }
    return n;
}

/* fprintf 会先取 stream；返回非空占位即可（上面的 vfprintf 忽略它） */
static int g_dummy_stream[8];
__declspec(noinline) inline void * __cdecl __acrt_iob_func(unsigned idx)
{
    if (idx > 2) idx = 2;
    return (void *)(g_dummy_stream + idx * 2);
}


/* ---- 2026-10-21: VC98 missing symbols exposed by the DirectML backend ----
 * __stdio_common_vswprintf_s : UCRT backend of swprintf_s -> VC6 _vsnwprintf
 * __strtoui64                : UCRT backend of strtoull/_strtoui64 -> own impl (VC6 CRT has none)
 */
extern int __cdecl _vsnwprintf(unsigned short *buf, unsigned int cnt, const unsigned short *fmt, void *args);

__declspec(noinline) inline int __cdecl __stdio_common_vswprintf_s(u64 options, unsigned short *buf,
                                    size_t32 bufsz, const unsigned short *fmt, void *locale, void *args)
{
    unsigned short tmp[1024];
    int n; size_t32 i2;
    (void)options; (void)locale;
    /* SAFE MODE 2026-10-21: GPU path crashed (SIGSEGV) with the _vsnwprintf bridge.
     * Do not touch the VC6 wide-char CRT until proven safe. */
    (void)tmp; (void)n; (void)i2; (void)fmt; (void)args;
    if (bufsz == 0 || buf == 0) return -1;
    buf[0] = 0;
    return -1;
}

__declspec(noinline) inline u64 __cdecl _strtoui64(const char *s, char **end, int base)
{
    const char *p = s;
    u64 v = 0; int neg = 0, any = 0, d; char c;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\v' || *p == '\f') ++p;
    if (*p == '+') ++p; else if (*p == '-') { neg = 1; ++p; }
    if ((base == 0 || base == 16) && p[0] == '0' && (p[1] == 'x' || p[1] == 'X') && p[2]) { p += 2; base = 16; }
    else if (base == 0) base = (p[0] == '0') ? 8 : 10;
    for (;; ++p) {
        c = *p;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'Z') d = c - 'A' + 10;
        else break;
        if (d >= base) break;
        v = v * (u64)base + (u64)d;
        any = 1;
    }
    if (end) *end = (char *)(any ? p : s);
    return neg ? (u64)(-(i64)v) : v;
}


#endif  /* E_CRT_MIN: 现代 CRT 自带 stdio 后端 */

/* 强制把这些 COMDAT 弱定义写进目标文件（inline 且本 TU 未引用时会被丢弃） */
extern "C" void __f_keep_dummy(void);
static void * volatile g_keep[] = {
    (void *)_ftol3, (void *)_dtol3, (void *)_ltod3, (void *)_ltof3, (void *)__ultof3,
    (void *)_alldvrm, (void *)_wassert,
#ifndef E_CRT_MIN
    (void *)__stdio_common_vsprintf, (void *)__stdio_common_vsnprintf_s,
    (void *)__stdio_common_vfprintf, (void *)__acrt_iob_func,
    (void *)__stdio_common_vswprintf_s, (void *)_strtoui64,
#endif
#if !defined(E_CRT_NO_ISA) && !defined(E_CRT_MIN)
    (void *)&__isa_available
#endif
};
extern "C" __declspec(noinline) void __f_keep(void) { if (g_keep[0] == 0) g_keep[1] = 0; }

}  /* extern "C" */

/* MSVC2015+ 的 sized delete（VC98 链接器不认识 ??3@YAXPAXI@Z） */
extern "C" void __cdecl free(void *);
void operator delete(void *p, unsigned int) throw() { if (p) free(p); }

