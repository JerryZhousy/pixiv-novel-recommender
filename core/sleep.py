"""把本机置入睡眠（S3）：报告页「🌙 睡眠」按钮的后端实现。

为什么不用 PowerShell + Add-Type（sleep-mode skill 里的那种做法）：那要一个终端窗口，
而这里的使用场景是"躺床上用手机点一下、电脑去睡"，没有终端可开。所以直接调同一个
Win32 API —— powrprof.SetSuspendState —— 只是换成 ctypes，省掉启动 PowerShell 的开销。

三个容易踩的点：

  * 调用进程的令牌必须持有 SE_SHUTDOWN_NAME，否则 SetSuspendState 直接返回 FALSE。
    表现出来就是"点了没反应、也没有任何错误码"，所以先 AdjustTokenPrivileges 提权。
  * bHibernate 必须传 False 才是 S3 睡眠；传 True 是休眠（写盘、唤醒慢）。
  * 不要用 `rundll32 powrprof.dll,SetSuspendState 0,1,0`：在开了休眠的机器上它会
    静默变成休眠而不是睡眠。

SetSuspendState 会**阻塞到机器被唤醒**才返回，因此调用方（server.py）必须放到后台
线程里执行，否则会一起挂住正在写 HTTP 响应的请求线程。
"""
import ctypes
import sys

TOKEN_ADJUST_PRIVILEGES = 0x0020
TOKEN_QUERY = 0x0008
SE_PRIVILEGE_ENABLED = 0x00000002
SE_SHUTDOWN_NAME = "SeShutdownPrivilege"
ERROR_NOT_ALL_ASSIGNED = 1300


def available() -> bool:
    """当前平台是否支持本模块（只有 Windows 有 SetSuspendState）。"""
    return sys.platform == "win32"


def unavailable_reason() -> str:
    return f"睡眠按钮仅支持 Windows（当前系统是 {sys.platform}）"


def _enable_shutdown_privilege() -> str:
    """把 SE_SHUTDOWN_NAME 提到当前进程令牌上；返回 "ok" 或失败原因。"""
    import ctypes.wintypes as wt

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

    class LUID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Luid", LUID), ("Attributes", wt.DWORD)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wt.DWORD),
                    ("Privileges", LUID_AND_ATTRIBUTES * 1)]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # argtypes/restype 必须显式声明：不声明时 GetCurrentProcess 返回的伪句柄 -1 会
    # 按 32 位 int 传进 OpenProcessToken，直接回 ERROR_INVALID_HANDLE(6)
    kernel32.GetCurrentProcess.restype = wt.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    advapi32.OpenProcessToken.argtypes = [wt.HANDLE, wt.DWORD,
                                          ctypes.POINTER(wt.HANDLE)]
    advapi32.OpenProcessToken.restype = wt.BOOL
    advapi32.LookupPrivilegeValueW.argtypes = [wt.LPCWSTR, wt.LPCWSTR,
                                               ctypes.POINTER(LUID)]
    advapi32.LookupPrivilegeValueW.restype = wt.BOOL
    advapi32.AdjustTokenPrivileges.argtypes = [
        wt.HANDLE, wt.BOOL, ctypes.POINTER(TOKEN_PRIVILEGES),
        wt.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    advapi32.AdjustTokenPrivileges.restype = wt.BOOL

    token = wt.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(),
                                     TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                                     ctypes.byref(token)):
        return f"OpenProcessToken 失败（错误码 {ctypes.get_last_error()}）"

    luid = LUID()
    if not advapi32.LookupPrivilegeValueW(None, SE_SHUTDOWN_NAME, ctypes.byref(luid)):
        return f"LookupPrivilegeValue 失败（错误码 {ctypes.get_last_error()}）"

    tp = TOKEN_PRIVILEGES()
    tp.PrivilegeCount = 1
    tp.Privileges[0].Luid = luid
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED

    if not advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(tp), 0, None, None):
        return f"AdjustTokenPrivileges 失败（错误码 {ctypes.get_last_error()}）"
    # AdjustTokenPrivileges 成功但权限没拿到时只置 last_error，不返回 FALSE
    if ctypes.get_last_error() == ERROR_NOT_ALL_ASSIGNED:
        return "当前进程没有 SE_SHUTDOWN 权限"
    return "ok"


def sleep_now():
    """请求系统进入睡眠。返回 (ok, 说明)。

    注意：成功时这个调用会阻塞到机器被唤醒才返回，所以一定要在后台线程里调。
    """
    if not available():
        return False, unavailable_reason()

    priv = _enable_shutdown_privilege()
    if priv != "ok":
        return False, priv

    import ctypes.wintypes as wt
    powrprof = ctypes.WinDLL("powrprof", use_last_error=True)
    powrprof.SetSuspendState.argtypes = [wt.BOOLEAN, wt.BOOLEAN, wt.BOOLEAN]
    powrprof.SetSuspendState.restype = wt.BOOLEAN
    # bHibernate=False → S3 睡眠；bForce=False；bWakeupEventsDisabled=False
    ok = bool(powrprof.SetSuspendState(False, False, False))
    if ok:
        return True, "ok"
    return False, f"SetSuspendState 失败（错误码 {ctypes.get_last_error()}）"
