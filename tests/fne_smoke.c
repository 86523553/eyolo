#include <windows.h>
#include <wtypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lib2.h"

static INT WINAPI host_notify(INT msg, DWORD p1, DWORD p2)
{
    (void)p2;
    if (msg == NRS_MALLOC) return (INT)(ULONG_PTR)malloc(p1);
    return 0;
}

#ifdef SMOKE_STATIC
extern INT WINAPI YOLO_ProcessNotifyLib(INT, DWORD, DWORD);
extern void __cdecl YL_GetVersion(PMDATA_INF, INT, PMDATA_INF);
#endif

int main(int argc, char **argv)
{
    MDATA_INF value = {0};
    if (sizeof(MDATA_INF) != 12) return 1;
#ifdef SMOKE_STATIC
    YOLO_ProcessNotifyLib(NL_SYS_NOTIFY_FUNCTION, (DWORD)(ULONG_PTR)host_notify, 0);
    YL_GetVersion(&value, 0, NULL);
    YOLO_ProcessNotifyLib(NL_FREE_LIB_DATA, 0, 0);
#else
    if (argc != 2) return 2;
    HMODULE h = LoadLibraryA(argv[1]);
    if (!h) { printf("LoadLibrary: %lu\n", GetLastError()); return 3; }
    PFN_GET_LIB_INFO get_info = (PFN_GET_LIB_INFO)GetProcAddress(h, "GetNewInf");
    if (!get_info) return 4;
    PLIB_INFO lib = get_info();
    if (!lib || lib->m_nCmdCount != 40 || !lib->m_pCmdsFunc || !lib->m_pfnNotify) return 5;
    lib->m_pfnNotify(NL_SYS_NOTIFY_FUNCTION, (DWORD)(ULONG_PTR)host_notify, 0);
    lib->m_pCmdsFunc[0](&value, 0, NULL);
    lib->m_pfnNotify(NL_FREE_LIB_DATA, 0, 0);
    FreeLibrary(h);
#endif
    if (!value.m_pText || !strstr(value.m_pText, "1.0") || !strstr(value.m_pText, "20261020")) return 6;
    puts("version command OK (1.0, build 20261020)");
    free(value.m_pText);
    return 0;
}
