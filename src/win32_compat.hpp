#pragma once
// WarpGrid Windows (Win64 / MinGW / Clang / MSVC) compatibility shim.
// Completely inactive on Linux/macOS (#ifdef _WIN32). Zero external dependencies beyond Win32 + ws2_32.
#ifdef _WIN32

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(_MSC_VER)
#include <BaseTsd.h>
using ssize_t = SSIZE_T;
#ifndef strcasecmp
#define strcasecmp _stricmp
#endif
#ifndef strncasecmp
#define strncasecmp _strnicmp
#endif
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace ink {
using socket_t = SOCKET;
inline constexpr socket_t kInvalidSocket = INVALID_SOCKET;
}  // namespace ink

namespace ink::win32 {

// One-time Winsock2 initializer for HTTP server & OTLP telemetry on Windows.
inline bool ensure_winsock() {
    static const bool ok = []() {
        WSADATA wsa{};
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    return ok;
}

inline int close_socket(socket_t fd) {
    return ::closesocket(fd);
}

// Convert UTF-8 path/string to UTF-16 for Win32 *W APIs (supports full Unicode paths).
inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (wlen <= 0) {
        wlen = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (wlen <= 0) return {};
        std::wstring out(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), wlen);
        return out;
    }
    std::wstring out(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), out.data(), wlen);
    return out;
}

inline uint64_t available_ram_bytes() {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullAvailPhys);
    return 0;
}

inline uint64_t total_ram_bytes() {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullTotalPhys);
    return 0;
}

// Prefetch memory-mapped GGUF pages into RAM (Windows equivalent of madvise(MADV_WILLNEED)).
inline void prefetch_memory(const void* addr, size_t bytes) {
    if (!addr || bytes == 0) return;
    struct Range {
        void* VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Range*, ULONG);
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    if (!k32) return;
    auto fn = reinterpret_cast<Fn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
    if (!fn) return;
    Range r{const_cast<void*>(addr), static_cast<SIZE_T>(bytes)};
    (void)fn(GetCurrentProcess(), 1, &r, 0);
}

// Windows Turbo Max Mode (--turbo-max or WARPGRID_TURBO_MAX=1):
// 1) Raises process priority to HIGH_PRIORITY_CLASS.
// 2) Disables Windows 11 EcoQoS / ProcessPowerThrottling (prevents Intel Core Ultra / Snapdragon
//    hybrid schedulers from demoting compute threads to LP-E cores).
// 3) Prevents idle sleep/clock drop (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
// 4) Sets 1 ms timer resolution via winmm.dll (timeBeginPeriod(1)) to slash thread-pool wake jitter.
struct TurboMaxGuard {
    bool active = false;
    bool timer_1ms = false;
    bool eco_modified_ = false;
    HMODULE winmm_ = nullptr;
    DWORD prev_priority = NORMAL_PRIORITY_CLASS;

    TurboMaxGuard() = default;
    TurboMaxGuard(const TurboMaxGuard&) = delete;
    TurboMaxGuard& operator=(const TurboMaxGuard&) = delete;
    TurboMaxGuard(TurboMaxGuard&&) = delete;
    TurboMaxGuard& operator=(TurboMaxGuard&&) = delete;

    void enable(bool quiet = false) {
        if (active) return;
        active = true;
        HANDLE self = GetCurrentProcess();
        prev_priority = GetPriorityClass(self);
        const bool prio_ok = SetPriorityClass(self, HIGH_PRIORITY_CLASS) != 0;

        bool eco_off = false;
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) {
            struct PowerThrottlingState {
                ULONG Version;
                ULONG ControlMask;
                ULONG StateMask;
            };
            using SetProcInfoFn = BOOL(WINAPI*)(HANDLE, int, void*, DWORD);
            auto fn = reinterpret_cast<SetProcInfoFn>(GetProcAddress(k32, "SetProcessInformation"));
            if (fn) {
                // ProcessPowerThrottling = 4, PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1,
                // PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
                PowerThrottlingState pts{1u, 0x1u, 0x0u};
                eco_off = (fn(self, 4, &pts, sizeof(pts)) != 0);
            }
        }
        eco_modified_ = eco_off;

        const bool exec_ok = (SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) != 0);

#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
        winmm_ = LoadLibraryExA("winmm.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (winmm_) {
            using TimeBeginFn = UINT(WINAPI*)(UINT);
            auto tbp = reinterpret_cast<TimeBeginFn>(GetProcAddress(winmm_, "timeBeginPeriod"));
            if (tbp && tbp(1) == 0) timer_1ms = true;
        }

        if (!quiet) {
            std::fprintf(stderr,
                         "[warpgrid-win32] Turbo Max enabled: prio=%s EcoQoS=%s timer_1ms=%s exec_state=%s\n",
                         prio_ok ? "HIGH" : "unchanged",
                         eco_off ? "OFF" : "n/a",
                         timer_1ms ? "ON" : "n/a",
                         exec_ok ? "SYSTEM_REQUIRED" : "n/a");
        }
    }

    ~TurboMaxGuard() {
        if (!active) return;
        SetThreadExecutionState(ES_CONTINUOUS);
        if (prev_priority != 0) SetPriorityClass(GetCurrentProcess(), prev_priority);
        if (eco_modified_) {
            HMODULE k32 = GetModuleHandleA("kernel32.dll");
            if (k32) {
                struct PowerThrottlingState {
                    ULONG Version;
                    ULONG ControlMask;
                    ULONG StateMask;
                };
                using SetProcInfoFn = BOOL(WINAPI*)(HANDLE, int, void*, DWORD);
                auto fn = reinterpret_cast<SetProcInfoFn>(GetProcAddress(k32, "SetProcessInformation"));
                if (fn) {
                    PowerThrottlingState pts{1u, 0x0u, 0x0u};
                    fn(GetCurrentProcess(), 4, &pts, sizeof(pts));
                }
            }
        }
        if (timer_1ms && winmm_) {
            using TimeEndFn = UINT(WINAPI*)(UINT);
            auto tep = reinterpret_cast<TimeEndFn>(GetProcAddress(winmm_, "timeEndPeriod"));
            if (tep) tep(1);
        }
        if (winmm_) {
            FreeLibrary(winmm_);
            winmm_ = nullptr;
        }
    }
};

}  // namespace ink::win32

#else  // !_WIN32

#include <unistd.h>
#include <sys/socket.h>

namespace ink {
using socket_t = int;
inline constexpr socket_t kInvalidSocket = -1;
}  // namespace ink

namespace ink::win32 {
inline int close_socket(socket_t fd) {
    return ::close(fd);
}
}  // namespace ink::win32

#endif  // _WIN32
