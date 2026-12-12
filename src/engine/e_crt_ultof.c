/* e_crt_ultof.c -- VC98 link shim: __ultof3 (unsigned __int64 -> float)
 * Modern MSVC lowers (float)unsigned __int64 to CRT helper __ultof3, missing in VC6 CRT.
 * NOTE: this is a C file, so the symbol gets one leading underscore;
 * declaring _ultof3 here produces exactly __ultof3.
 */
float __cdecl _ultof3(unsigned __int64 v) { return (float)v; }
