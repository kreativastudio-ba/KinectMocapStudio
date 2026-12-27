// Native Windows GUI Launcher for Kinect Mocap Studio
// - Zero console window flash (WIN32 subsystem)
// - Auto-bootstraps Python 3.12 + RTX CUDA 13 AI runtime on first launch if .venv is missing
// - Captures any immediate startup crash into studio_last_run.log and shows a clear dialog

#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shlwapi.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma comment(lib, "shlwapi.lib")

namespace {

std::wstring get_exe_dir() {
    std::vector<wchar_t> buf(32768, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    std::wstring path(buf.data(), len);
    size_t pos = path.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : path.substr(0, pos);
}

bool file_exists(const std::wstring& path) {
    DWORD attr = GetFileAttributesW(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::wstring read_tail_utf8_as_wide(const std::wstring& path, size_t max_bytes = 2048) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs.is_open()) return L"";
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz <= 0) return L"";
    std::streamoff start = (sz > static_cast<std::streamoff>(max_bytes)) ? (sz - static_cast<std::streamoff>(max_bytes)) : 0;
    ifs.seekg(start, std::ios::beg);
    std::string raw(static_cast<size_t>(sz - start), '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(raw.size()));
    int wlen = MultiByteToWideChar(CP_UTF8, 0, raw.c_str(), static_cast<int>(raw.size()), nullptr, 0);
    if (wlen <= 0) return L"";
    std::wstring out(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, raw.c_str(), static_cast<int>(raw.size()), out.data(), wlen);
    return out;
}

bool run_runtime_bootstrap(const std::wstring& app_dir) {
    std::wstring script = app_dir + L"\\installer\\install_runtime.ps1";
    if (!file_exists(script)) {
        script = app_dir + L"\\setup.ps1";
    }
    if (!file_exists(script)) {
        MessageBoxW(
            nullptr,
            L"The AI runtime environment (.venv) is not installed yet and install_runtime.ps1 was not found.\n\n"
            L"Please re-run the Kinect Mocap Studio installer.",
            L"Kinect Mocap Studio — Setup Required",
            MB_OK | MB_ICONERROR
        );
        return false;
    }

    int ans = MessageBoxW(
        nullptr,
        L"First-time setup is required to download and configure the isolated Python 3.12 + RTX CUDA 13 AI runtime.\n\n"
        L"Click OK to open the automated setup window (internet connection required; ~3.5 GB download).",
        L"Kinect Mocap Studio — First-Time Runtime Setup",
        MB_OKCANCEL | MB_ICONINFORMATION
    );
    if (ans != IDOK) {
        return false;
    }

    std::wstring cmd = L"powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"" + script + L"\"";
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE, nullptr, app_dir.c_str(), &si, &pi)) {
        MessageBoxW(nullptr, L"Failed to start PowerShell runtime setup.", L"Kinect Mocap Studio", MB_OK | MB_ICONERROR);
        return false;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return exit_code == 0;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR cmd_line, int) {
    std::wstring app_dir = get_exe_dir();
    std::wstring args = cmd_line ? std::wstring(cmd_line) : L"";
    bool want_console = (args.find(L"--console") != std::wstring::npos);

    std::wstring pythonw = app_dir + L"\\.venv\\Scripts\\pythonw.exe";
    std::wstring python_cli = app_dir + L"\\.venv\\Scripts\\python.exe";

    if (!file_exists(pythonw)) {
        if (!run_runtime_bootstrap(app_dir) || !file_exists(pythonw)) {
            return 1;
        }
    }

    // Ensure Python uses UTF-8 I/O cleanly
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");

    std::wstring exe = want_console ? python_cli : pythonw;
    std::wstring full_cmd = L"\"" + exe + L"\" -m app.main";
    std::vector<wchar_t> cmd_buf(full_cmd.begin(), full_cmd.end());
    cmd_buf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};

    HANDLE log_handle = INVALID_HANDLE_VALUE;
    std::vector<wchar_t> tmp_buf(MAX_PATH + 1, L'\0');
    DWORD tmp_len = GetTempPathW(static_cast<DWORD>(tmp_buf.size()), tmp_buf.data());
    std::wstring log_path = (tmp_len > 0)
        ? (std::wstring(tmp_buf.data(), tmp_len) + L"KinectMocapStudio_last_run.log")
        : (app_dir + L"\\studio_last_run.log");
    DWORD creation_flags = want_console ? CREATE_NEW_CONSOLE : CREATE_NO_WINDOW;

    if (!want_console) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        log_handle = CreateFileW(
            log_path.c_str(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (log_handle != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdOutput = log_handle;
            si.hStdError = log_handle;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        }
    }

    BOOL ok = CreateProcessW(
        exe.c_str(),
        cmd_buf.data(),
        nullptr,
        nullptr,
        (!want_console && log_handle != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
        creation_flags,
        nullptr,
        app_dir.c_str(),
        &si,
        &pi
    );

    if (log_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(log_handle);
    }

    if (!ok) {
        std::wstring msg = L"Could not launch Kinect Mocap Studio:\n\n" + exe + L"\n\nTry reinstalling or running installer\\install_runtime.ps1.";
        MessageBoxW(nullptr, msg.c_str(), L"Kinect Mocap Studio — Launch Error", MB_OK | MB_ICONERROR);
        return 1;
    }

    // Wait briefly to catch any immediate startup error cleanly
    if (!want_console) {
        DWORD wait_res = WaitForSingleObject(pi.hProcess, 2500);
        if (wait_res == WAIT_OBJECT_0) {
            DWORD exit_code = 0;
            GetExitCodeProcess(pi.hProcess, &exit_code);
            if (exit_code != 0) {
                std::wstring tail = read_tail_utf8_as_wide(log_path);
                std::wstring msg = L"Kinect Mocap Studio exited unexpectedly during startup (code " + std::to_wstring(exit_code) + L").\n\n";
                if (!tail.empty()) {
                    msg += L"Log details:\n" + tail;
                } else {
                    msg += L"See studio_last_run.log for details.";
                }
                MessageBoxW(nullptr, msg.c_str(), L"Kinect Mocap Studio — Startup Error", MB_OK | MB_ICONERROR);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                return static_cast<int>(exit_code);
            }
        }
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
