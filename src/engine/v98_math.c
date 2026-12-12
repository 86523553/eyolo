/*
 * v98_math.c -- VC98 CRT 缺失符号的自带实现（静态库专用）
 *
 * 背景：现代 MSVC（/fp:precise 默认）把 sqrt/pow 编译成对
 * __libm_sse2_*_precise 帮助函数的调用，这些符号只存在于新版 CRT。
 * 静态库要兼容 VC98 link.exe 链接（易语言静态编译走 VC98），
 * 必须自己提供这几个符号。
 *
 * ==========================================================================
 * 【2026-10-22 修正 1】ABI 错配导致 pow/sqrt 结果完全错误
 * ==========================================================================
 * 原实现写成普通 C 函数：
 *     double _libm_sse2_pow_precise(double x, double y) { ...x87... return r; }
 * 这在【直接调用】时是对的（两边都按 __cdecl 从 ST(0) 取值），
 * 正是这个巧合让当年误判为"实测正确"。
 *
 * 但编译器生成的真正调用点是这样的（obj/yops_ew.obj 反汇编实测）：
 *     cvtps2pd  xmm0, xmm0       ; x -> xmm0
 *     cvtss2sd  xmm1, xmm1       ; y -> xmm1
 *     call      __libm_sse2_pow_precise
 *     cvtsd2ss  xmm0, xmm0       ; 返回值从 XMM0 取
 * 即：__libm_sse2_*_precise 是 MSVC【内部 CRT 函数】，不遵守 __cdecl：
 *       入参：xmm0 = 第 1 个 double，xmm1 = 第 2 个 double（不压栈）
 *       返回：xmm0            （不是 x87 的 ST(0)）
 *
 * 于是调用方拿到的 XMM0 是【入参 x 的残留】——实测表现为
 * powf(0.25,2)=0.25 / powf(1.35,2)=1.35 / powf(-3,2)=-3，一律等于 x 本身。
 * 后果：Depth-Anything-v2 的 LayerNorm 里 (x-mean)^2 退化成 (x-mean)，
 * 方差被算成 ~1e-8，Div 后放大上千倍，深度图数值炸到 9e13。
 *
 * 修复：用 __declspec(naked) 手写桥接，显式按 xmm0/xmm1 收参、xmm0 返回。
 * 不再依赖编译开关的隐式行为（e_crt_exp.c 当年"必须用 /arch:SSE2 编"
 * 的写法属于同类坑，见该文件头）。
 *
 * ==========================================================================
 * 【2026-10-22 修正 2】__asm 块内严禁中文注释（会静默吞掉指令）
 * ==========================================================================
 * MSVC 按代码页 936（GBK）逐字节解析源文件。本文件若存成 UTF-8，
 * 而 __asm 块内注释含中文，则 UTF-8 字节流被按 GBK 拆字后，
 * 末端孤立字节会吞掉紧随的换行符，使【下一行汇编指令被并入注释而消失】。
 * 实测 e_crt_exp.c 中 `fld st(0) ; 复制一份` 的下一行 `frndint` 被吃掉，
 * exp 退化成 2^trunc(x)，编译无任何报错（只有被忽略的 C4819）。
 * 因此：__asm 块内注释一律用 ASCII；本文件整体存为 GBK。
 * 检测脚本：构建/工具/scan_asm_utf8.py
 *
 * 数值内核仍用 C 写（便于处理边界、便于单测），桥接层只做寄存器搬运。
 * 计算走 x87（fyl2x / f2xm1 / fscale / fsqrt），零 CRT 依赖，不会递归。
 * 仅 32 位 x86（本项目只有 x86 目标）。
 */
#if defined(_M_IX86)

/* ---- 特殊值构造：不依赖 CRT 的 INFINITY / NAN 宏 ---- */
static double ym_inf(void)
{
    union { unsigned long long u; double d; } v;
    v.u = 0x7FF0000000000000ull;
    return v.d;
}

static double ym_nan(void)
{
    union { unsigned long long u; double d; } v;
    v.u = 0x7FF8000000000000ull;
    return v.d;
}

/* v 是否为整数：x87 frndint 取最近整数后比较（零 CRT 依赖） */
static int ym_is_integer(double v)
{
    double ip = 0.0;
    __asm {
        fld  qword ptr [v]
        frndint
        fstp qword ptr [ip]
    }
    return (ip == v) ? 1 : 0;
}

/* v 取最近整数（用于 pow 负底数时判断奇偶） */
static int ym_round_i(double v)
{
    int r = 0;
    __asm {
        fld   qword ptr [v]
        frndint
        fistp dword ptr [r]
    }
    return r;
}

/* ------------------------------------------------------------------ *
 * pow 正底数内核：pow(x,y) = 2^(y*log2(x))，要求 x > 0
 * ------------------------------------------------------------------ */
static double ym_pow_pos(double x, double y)
{
    double r = 0.0;
    __asm {
        fld   qword ptr [y]      ; st0 = y
        fld   qword ptr [x]      ; st0 = x,  st1 = y
        fyl2x                    ; st0 = y * log2(x)
        fld   st(0)              ; st0 = v,  st1 = v
        frndint                  ; st0 = n,  st1 = v
        fsub  st(1), st(0)       ; st1 = v - n = f, |f| <= 0.5
        fxch  st(1)              ; st0 = f,  st1 = n
        f2xm1                    ; st0 = 2^f - 1
        fld1                     ; st0 = 1
        fadd                     ; st0 = 2^f  (FADD no-operand: st0+=st1 then pop)
        fscale                   ; st0 = 2^f * 2^n
        fstp  st(1)              ; pop n, st0 = result
        fstp  qword ptr [r]
    }
    return r;
}

/* ------------------------------------------------------------------ *
 * pow 完整内核：处理 C 标准要求的边界
 * 注意：原实现缺少边界处理，x==0 时 fyl2x 得到 -inf，
 *       -inf - (-inf) = NaN，会让 LayerNorm 中恰好等于均值的元素变 NaN，
 *       进而污染整层输出。这里必须逐个分支挡掉。
 * ------------------------------------------------------------------ */
static double __declspec(noinline) ym_pow_impl(double x, double y)
{
    /* NaN 传播 */
    if (x != x || y != y) return ym_nan();
    /* y == 0 -> 1（含 0^0，C 标准规定为 1） */
    if (y == 0.0) return 1.0;
    /* x == 1 -> 1 */
    if (x == 1.0) return 1.0;
    /* x == 0：y>0 -> 0；y<0 -> +inf */
    if (x == 0.0) return (y > 0.0) ? 0.0 : ym_inf();
    /* y 为无穷的常规情形 */
    if (y == ym_inf())  return (x < 0.0) ? (x > -1.0 ? 0.0 : ym_inf()) : ym_inf();
    if (y == -ym_inf()) return (x < 0.0) ? (x > -1.0 ? ym_inf() : 0.0) : 0.0;

    if (x < 0.0) {
        /* 负底数：仅当 y 为整数时有定义，否则按标准返回 NaN */
        if (!ym_is_integer(y)) return ym_nan();
        {
            double r = ym_pow_pos(-x, y);
            return (ym_round_i(y) & 1) ? -r : r;
        }
    }
    return ym_pow_pos(x, y);
}

/* ------------------------------------------------------------------ *
 * sqrt 内核
 * ------------------------------------------------------------------ */
static double __declspec(noinline) ym_sqrt_impl(double x)
{
    double r = 0.0;
    if (x != x)  return ym_nan();      /* NaN */
    if (x < 0.0) return ym_nan();      /* 负 -> NaN（C 标准） */
    if (x == 0.0) return 0.0;          /* 含 -0.0，这里统一给 0.0 */
    __asm {
        fld  qword ptr [x]
        fsqrt
        fstp qword ptr [r]
    }
    return r;
}

/* ================================================================== *
 * ABI 桥接层：xmm0/xmm1 进，xmm0 出
 * 用 naked 手写，不依赖任何编译开关（/arch:IA32 或 SSE2 都正确）
 * ================================================================== */

__declspec(naked) void __cdecl _libm_sse2_pow_precise(void)
{
    __asm {
        sub     esp, 16
        movsd   qword ptr [esp],    xmm0   ; arg1 = x
        movsd   qword ptr [esp+8],  xmm1   ; arg2 = y
        call    ym_pow_impl                ; __cdecl, result in ST(0)
        fstp    qword ptr [esp]            ; store result over dead args
        movsd   xmm0, qword ptr [esp]      ; return via XMM0
        add     esp, 16
        ret                                ; no stack args, NOT "ret 8"
    }
}

__declspec(naked) void __cdecl _libm_sse2_sqrt_precise(void)
{
    __asm {
        sub     esp, 8
        movsd   qword ptr [esp], xmm0      ; arg1 = x
        call    ym_sqrt_impl               ; __cdecl, result in ST(0)
        fstp    qword ptr [esp]
        movsd   xmm0, qword ptr [esp]
        add     esp, 8
        ret
    }
}

/* 注意：__libm_sse2_exp_precise / __libm_sse2_log_precise 由 e_crt_exp.c 提供，
 * 那里同样改用 naked 桥接。这里不能重复定义，
 * 否则静态库归档后 LNK2005 重复符号。 */

#endif /* _M_IX86 */
