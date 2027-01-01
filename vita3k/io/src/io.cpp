// Vita3K emulator project
// Copyright (C) 2026 Vita3K team
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along
// with this program; if not, write to the Free Software Foundation, Inc.,
// 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

#include <chrono>

#include <io/device.h>
#include <io/functions.h>
#include <io/io.h>
#include <io/state.h>
#include <io/types.h>
#include <io/util.h>
#include <io/vfs.h>

#include <rtc/rtc.h>
#include <util/log.h>
#include <util/preprocessor.h>
#include <util/string_utils.h>

#include <mem/ptr.h>
#include <mem/state.h>
#include <mem/util.h>
#include <util/align.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <shared_mutex>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cassert>
#include <cerrno>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>

#if defined(__aarch64__) && defined(__APPLE__)
#define stat64 stat
#endif

// ****************************
// * Utility functions *
// ****************************

static int io_error_impl(const int retval, const char *export_name, const char *func_name) {
    LOG_WARN("{} ({}) returned {}", func_name, export_name, log_hex(retval));
    return retval;
}

#define IO_ERROR(retval) io_error_impl(retval, export_name, __func__)
#define IO_ERROR_UNK() IO_ERROR(-1)

constexpr bool log_file_op = true;
constexpr bool log_file_read = false;
constexpr bool log_file_seek = false;
constexpr bool log_file_stat = false;

static long long ms_since(const std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
}

namespace {

struct SlowIoCall {
    const char *call;
    const char *path;
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~SlowIoCall() {
        const long long ms = ms_since(start);
        if (ms >= 1000)
            LOG_WARN("{} of {} took {} ms", call ? call : "file call", path ? path : "?", ms);
    }
};

} // namespace

namespace vfs {

bool read_file(const VitaIoDevice device, FileBuffer &buf, const fs::path &vita_fs_path, const fs::path &vfs_file_path) {
    const auto host_file_path = device::construct_emulated_path(device, vfs_file_path, vita_fs_path).generic_path();
    return fs_utils::read_data(host_file_path, buf);
}

bool read_app_file(FileBuffer &buf, const fs::path &vita_fs_path, const std::string &app_path, const fs::path &vfs_file_path) {
    return read_file(VitaIoDevice::ux0, buf, vita_fs_path, fs::path("app") / app_path / vfs_file_path);
}

SceSize get_directory_used_size(const VitaIoDevice device, const std::string &vfs_path, const fs::path &vita_fs_path) {
    const auto emuenv_path = device::construct_emulated_path(device, vfs_path, vita_fs_path);

    SceSize total_size = 0;
    // a folder the host refuses must not terminate the emulator inside an HLE call
    boost::system::error_code ec;
    for (fs::recursive_directory_iterator entry(emuenv_path, ec), end; !ec && entry != end; entry.increment(ec)) {
        boost::system::error_code entry_ec;
        if (fs::is_regular_file(entry->path(), entry_ec)) {
            const auto size_bytes = fs::file_size(entry->path(), entry_ec);
            if (!entry_ec)
                total_size += static_cast<SceSize>(size_bytes);
        }
    }

    return total_size;
}

} // namespace vfs

// ****************************
// * End utility functions *
// ****************************

static bool is_valid_output_path(const VitaIoDevice device) {
    return !(device == VitaIoDevice::savedata0 || device == VitaIoDevice::savedata1 || device == VitaIoDevice::app0
        || device == VitaIoDevice::_INVALID || device == VitaIoDevice::addcont0 || device == VitaIoDevice::tty0
        || device == VitaIoDevice::tty1 || device == VitaIoDevice::tty2 || device == VitaIoDevice::tty3
        || device == VitaIoDevice::music0 || device == VitaIoDevice::photo0 || device == VitaIoDevice::video0
        || device == VitaIoDevice::memory);
}

static bool is_read_only_device(const VitaIoDevice device) {
    return device == VitaIoDevice::app0 || device == VitaIoDevice::addcont0 || device == VitaIoDevice::os0 || device == VitaIoDevice::pd0
        || device == VitaIoDevice::sa0 || device == VitaIoDevice::tm0 || device == VitaIoDevice::vs0;
}

bool init(IOState &io, const fs::path &cache_path, const fs::path &log_path, const fs::path &vita_fs_path, bool redirect_stdio) {
    // Iterate through the entire list of devices and create the subdirectories if they do not exist
    boost::mp11::mp_for_each<boost::describe::describe_enumerators<VitaIoDevice>>([&vita_fs_path](auto i) {
        if (is_valid_output_path(i.value))
            fs::create_directories(vita_fs_path / i.name);
    });

    const fs::path ux0{ vita_fs_path / "ux0" };
    const fs::path uma0{ vita_fs_path / "uma0" };
    const fs::path vd0{ vita_fs_path / "vd0" };

    fs::create_directories(ux0 / "data");
    fs::remove_all(ux0 / "data/memory");
    fs::create_directories(ux0 / "data/memory");
    fs::create_directories(ux0 / "app");
    fs::create_directories(ux0 / "music");
    fs::create_directories(ux0 / "picture");
    fs::create_directories(ux0 / "theme");
    fs::create_directories(ux0 / "video");
    fs::create_directories(ux0 / "user");
    fs::create_directories(uma0 / "data");
    fs::create_directories(vd0 / "registry");
    fs::create_directories(vd0 / "network");

    fs::create_directories(cache_path / "shaders");
    fs::create_directory(log_path / "shaderlog");
    fs::create_directory(log_path / "texturelog");

    io.redirect_stdio = redirect_stdio;

#ifndef _WIN32
    io.case_isens_find_enabled = true;
#endif

    return true;
}

void io_deinit(IOState &io) {
    io.std_files.clear();
    io.dir_entries.clear();
    io.tty_files.clear();

    io.next_fd = 0;

    io.device_paths = {};
    io.addcont.clear();
    io.content_id.clear();
    io.savedata.clear();
    io.title_id.clear();
    io.app_path.clear();

    {
        const std::lock_guard<std::mutex> lock(io.cachemap_mutex);
        io.cachemap.clear();
        io.indexed_roots.clear();
    }

    {
        std::lock_guard<std::mutex> lock(io.overlay_mutex);
        io.overlays.clear();
        io.next_overlay_id = 1;
    }
}

void init_device_paths(IOState &io) {
    io.device_paths.savedata0 = "user/" + io.user_id + "/savedata/" + io.savedata;
    io.device_paths.savedata1.clear();
    io.device_paths.app0 = "app/" + io.app_path;
    io.device_paths.addcont0 = "addcont/" + io.addcont;
}

bool init_savedata_app_path(IOState &io, const fs::path &vita_fs_path) {
    const fs::path user_id_path{ vita_fs_path / "ux0" / "user" / io.user_id };
    const fs::path savedata_path{ user_id_path / "savedata" };
    const fs::path savedata_game_path{ savedata_path / io.savedata };

    boost::system::error_code ec;
    fs::create_directories(user_id_path, ec);
    fs::create_directories(savedata_path, ec);
    fs::create_directories(savedata_game_path, ec);

    return true;
}

bool find_case_isens_path(IOState &io, VitaIoDevice &device, const fs::path &translated_path, const fs::path &system_path) {
    std::string final_path{};

    switch (device) {
    case VitaIoDevice::app0: {
        std::string app_id = translated_path.string().substr(0, 14);
        final_path = system_path.string().substr(0, system_path.string().find(app_id)) + app_id;
        break;
    }
    case VitaIoDevice::addcont0: {
        std::string addcont_id = translated_path.string().substr(0, 18);
        final_path = system_path.string().substr(0, system_path.string().find(addcont_id)) + addcont_id;
        break;
    }
    case VitaIoDevice::vs0: {
        // This only works if ALL the parent folders of the path are the correct case or are in a case insensitive fs
        // Only the file's name is searched for, not the parent folders
        final_path = system_path.string().substr(0, system_path.string().find_last_of('/'));
        break;
    }
    default: {
        return false;
    }
    }

    {
        const std::lock_guard<std::mutex> lock(io.cachemap_mutex);
        if (io.indexed_roots.contains(final_path))
            return true;
    }

    boost::system::error_code ec;
    if (!fs::exists(final_path, ec))
        return false;

    const auto walk_start = std::chrono::steady_clock::now();
    auto next_report = walk_start + std::chrono::seconds(2);
    LOG_INFO("Case-insensitive lookup of {}: indexing {}", system_path, final_path);
    std::vector<std::pair<std::string, std::string>> found;
    for (fs::recursive_directory_iterator file(final_path, ec), end; !ec && file != end; file.increment(ec)) {
        found.emplace_back(string_utils::tolower(file->path().string()), file->path().string());
        if ((found.size() % 32) == 0 && std::chrono::steady_clock::now() >= next_report) {
            next_report = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            LOG_WARN("Case-insensitive lookup of {}: still indexing {} after {} ms, {} entries so far, now at {}", system_path, final_path, ms_since(walk_start),
                found.size(), found.back().second);
        }
    }
    const long long walk_ms = ms_since(walk_start);
    if (ec)
        LOG_WARN("Case-insensitive lookup of {}: indexing {} stopped after {} entries and {} ms, after {}: {} (the index is not kept, so the next miss walks it again)",
            system_path, final_path, found.size(), walk_ms, found.empty() ? final_path : found.back().second, ec.message());
    else if (walk_ms >= 1000)
        LOG_WARN("Case-insensitive lookup of {}: indexing {} took {} ms for {} entries", system_path, final_path, walk_ms, found.size());
    else
        LOG_INFO("Case-insensitive lookup of {}: indexed {} entries of {} in {} ms", system_path, found.size(), final_path, walk_ms);
    const std::lock_guard<std::mutex> lock(io.cachemap_mutex);
    for (auto &[lower, original] : found)
        io.cachemap.emplace(std::move(lower), std::move(original));
    if (!ec)
        io.indexed_roots.insert(final_path);

    return true;
}

static fs::path savedata_case_variant(const IOState &io, const VitaIoDevice device, const fs::path &path, const bool may_be_new = false) {
    if (!io.case_isens_find_enabled || (device != VitaIoDevice::savedata0 && device != VitaIoDevice::savedata1))
        return {};
    const std::string &save_dir = (device == VitaIoDevice::savedata0) ? io.device_paths.savedata0 : io.device_paths.savedata1;
    const std::string full = path.generic_string();
    const auto pos = save_dir.empty() ? std::string::npos : full.find(save_dir);
    if (pos == std::string::npos)
        return {};
    boost::system::error_code ec;
    fs::path resolved = full.substr(0, pos + save_dir.size());
    if (fs::exists(path, ec) || !fs::is_directory(resolved, ec))
        return {};
    bool other_case = false;
    bool past_existing = false;
    for (const auto &component : fs::path(full.substr(pos + save_dir.size()))) {
        const std::string name = component.string();
        if (name.empty() || name == "/" || name == ".")
            continue;
        if (past_existing || fs::exists(resolved / component, ec)) {
            resolved /= component;
            continue;
        }
        const std::string lower = string_utils::tolower(name);
        fs::path match;
        boost::system::error_code list_ec;
        for (fs::directory_iterator entry(resolved, list_ec), end; !list_ec && entry != end; entry.increment(list_ec)) {
            if (string_utils::tolower(entry->path().filename().string()) == lower) {
                match = entry->path();
                break;
            }
        }
        if (match.empty()) {
            if (!may_be_new)
                return {};
            past_existing = true;
            resolved /= component;
            continue;
        }
        other_case = true;
        resolved = match;
    }
    if (!other_case)
        return {};
    static std::atomic<uint32_t> found{ 0 };
    const uint32_t n = found.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0)
        LOG_INFO("Save data {} found as {}: the Vita ignores case in file names (#{})", path, resolved, n);
    return resolved;
}

fs::path find_in_cache(IOState &io, const std::string &system_path) {
    const std::lock_guard<std::mutex> lock(io.cachemap_mutex);
    const auto find_path = io.cachemap.find(system_path);

    if (find_path != io.cachemap.end()) {
        return fs::path{ find_path->second.c_str() };
    } else {
        return fs::path{};
    }
}

std::string translate_path(const char *path, VitaIoDevice &device, const IOState::DevicePaths &device_paths) {
    auto relative_path = device::remove_duplicate_device(path, device);

    // replace invalid slashes with proper forward slash
    string_utils::replace(relative_path, "\\", "/");
    string_utils::replace(relative_path, "/./", "/");
    string_utils::replace(relative_path, "//", "/");
    // TODO: Handle dot-dot paths

    switch (device) {
    case VitaIoDevice::savedata0: { // Redirect savedata0: to ux0:user/00/savedata/<title_id>
        relative_path = device::remove_device_from_path(relative_path, device, device_paths.savedata0);
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::savedata1: { // Redirect savedata1: to the save data mounted by sceAppUtilSaveDataMount
        relative_path = device::remove_device_from_path(relative_path, device, device_paths.savedata1.empty() ? "savedata1_not_mounted" : device_paths.savedata1);
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::app0: { // Redirect app0: to ux0:app/<title_id>
        relative_path = device::remove_device_from_path(relative_path, device, device_paths.app0);
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::addcont0: { // Redirect addcont0: to ux0:addcont/<title_id>
        relative_path = device::remove_device_from_path(relative_path, device, device_paths.addcont0);
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::music0: { // Redirect music0: to ux0:music
        relative_path = device::remove_device_from_path(relative_path, device, "music");
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::photo0: { // Redirect photo0: to ux0:picture
        relative_path = device::remove_device_from_path(relative_path, device, "picture");
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::memory: { // Redirect memory: (RAM work directory) to ux0:data/memory
        relative_path = device::remove_device_from_path(relative_path, device, "data/memory");
        device = VitaIoDevice::ux0;
        break;
    }
    case VitaIoDevice::video0: { // Redirect video0: to ux0:video
        relative_path = device::remove_device_from_path(relative_path, device, "video");
        device = VitaIoDevice::ux0;
        break;
    }

    case VitaIoDevice::host0:
    case VitaIoDevice::gro0:
    case VitaIoDevice::grw0:
    case VitaIoDevice::imc0:
    case VitaIoDevice::os0:
    case VitaIoDevice::pd0:
    case VitaIoDevice::sa0:
    case VitaIoDevice::sd0:
    case VitaIoDevice::tm0:
    case VitaIoDevice::ud0:
    case VitaIoDevice::uma0:
    case VitaIoDevice::ur0:
    case VitaIoDevice::ux0:
    case VitaIoDevice::vd0:
    case VitaIoDevice::vs0:
    case VitaIoDevice::xmc0: {
        relative_path = device::remove_device_from_path(relative_path, device);
        break;
    }
    case VitaIoDevice::tty0:
    case VitaIoDevice::tty1:
    case VitaIoDevice::tty2:
    case VitaIoDevice::tty3: {
        return std::string{};
    }
    default: {
        LOG_CRITICAL_IF(relative_path.contains(':'), "Unknown device with path {} used. Report this to the developers!", relative_path);
        return std::string{};
    }
    }

    // If the path is empty, the request is the device itself
    if (relative_path.empty())
        return std::string{};

    if (relative_path.front() == '/' || relative_path.front() == '\\')
        relative_path.erase(0, 1);

    return relative_path;
}

fs::path expand_path(IOState &io, const char *path, const fs::path &vita_fs_path) {
    auto device = device::get_device(path);

    const auto translated_path = translate_path(path, device, io.device_paths);
    return device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio).string();
}

SceUID open_file(IOState &io, const char *path, const int flags, const fs::path &vita_fs_path, const char *export_name) {
    const SlowIoCall slow_call{ export_name, path };
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    auto device = device::get_device(path);
    auto device_for_icase = device;
    if (device == VitaIoDevice::_INVALID) {
        LOG_ERROR("Cannot find device for path: {}", path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    if ((device == VitaIoDevice::tty0) || (device == VitaIoDevice::tty1) || (device == VitaIoDevice::tty2) || (device == VitaIoDevice::tty3)) {
        assert(flags >= 0);

        auto tty_type = TTY_UNKNOWN;
        if (flags & SCE_O_RDONLY)
            tty_type |= TTY_IN;
        if (flags & SCE_O_WRONLY)
            tty_type |= TTY_OUT;

        const auto fd = io.next_fd++;
        {
            const std::lock_guard<std::mutex> lock(io.file_mutex);
            io.tty_files.emplace(fd, tty_type);
        }

        LOG_TRACE_IF(log_file_op, "{}: Opening terminal {}:", export_name, device);
        return fd;
    }

    const auto translated_path = translate_path(path, device, io.device_paths);
    if (translated_path.empty()) {
        LOG_ERROR("Cannot translate path: {}", path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    auto system_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, system_path, (flags & SCE_O_CREAT) != 0); !variant.empty())
        system_path = variant;
    boost::system::error_code fs_ec;
    if (fs::is_directory(system_path, fs_ec)) {
        LOG_ERROR("Cannot open directory: {}", system_path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    // Do not allow any new files if they do not have a write flag.
    if (!fs::exists(system_path, fs_ec)) {
        if (!(flags & SCE_O_CREAT)) {
            if (io.case_isens_find_enabled) {
                // Attempt a case-insensitive file search.
                const auto original_system_path = system_path;
                const auto cached_path = find_in_cache(io, string_utils::tolower(system_path.string()));
                if (!cached_path.empty()) {
                    system_path = cached_path;
                    LOG_TRACE("Found cached filepath at {}", system_path);
                } else {
                    const bool path_found = find_case_isens_path(io, device_for_icase, translated_path, system_path);
                    system_path = find_in_cache(io, string_utils::tolower(system_path.string()));
                    if (!system_path.empty() && path_found) {
                        LOG_TRACE("Found file on case-sensitive filesystem at {}", system_path);
                    } else {
                        LOG_ERROR("Missing file at {} (target path: {})", original_system_path, path);
                        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
                    }
                }
            } else {
                LOG_ERROR("Missing file at {} (target path: {})", system_path, path);
                return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
            }
        } else {
            if (!fs::exists(system_path.parent_path(), fs_ec)) {
                fs::create_directories(system_path.parent_path(), fs_ec);
            }
            fs::ofstream file(system_path);
        }
    }

    const auto normalized_path = device::construct_normalized_path(device, translated_path);

    if ((flags & SCE_O_TRUNC) && (flags & SCE_O_WRONLY) && !is_read_only_device(device::get_device(path))) {
        fs::resize_file(system_path, 0, fs_ec);
        if (fs_ec)
            LOG_WARN("Cannot truncate file {} (target path: {}): {}", system_path, path, fs_ec.message());
    }

    FileStats f{ path, normalized_path, system_path, flags };
    if (!f.get_file_pointer()) {
        LOG_ERROR("Cannot open file {} (target path: {}), errno {}", system_path, path, errno);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }
    const auto fd = io.next_fd++;
    {
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        io.std_files.emplace(fd, f);
    }

    LOG_TRACE_IF(log_file_op, "{}: Opening file {} ({}), fd: {}", export_name, path, normalized_path, log_hex(fd));
    return fd;
}

TitleFileLoadingDelay find_title_file_loading_delay(const std::string &title_id) {
    struct TitleDelay {
        const char *title_id;
        const char *game;
        int delay;
    };
    static constexpr TitleDelay titles[] = {
        { "PCSB00051", "EA SPORTS FIFA Football", 20 },
        { "PCSB00052", "EA SPORTS FIFA Football", 20 },
        { "PCSG00039", "EA SPORTS FIFA Football", 20 },
        { "PCSB00082", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSB00083", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSB00084", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSB00085", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSB00086", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSE00055", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSE00059", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSE00060", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSG90012", "EA SPORTS FIFA Football Demo", 20 },
        { "PCSB00170", "FIFA 13", 20 },
        { "PCSB00171", "FIFA 13", 20 },
        { "PCSB00174", "FIFA 13", 20 },
        { "PCSE00093", "FIFA 13", 20 },
        { "PCSE00096", "FIFA 13", 20 },
        { "PCSG00107", "FIFA 13", 20 },
        { "PCSE00011", "Silent Hill: Book of Memories", 5 },
        { "PCSB00115", "Silent Hill: Book of Memories", 5 },
        { "PCSG00049", "Silent Hill: Book of Memories", 5 },
        { "PCSE00121", "Silent Hill: Book of Memories Demo", 5 },
        { "PCSB00193", "Silent Hill: Book of Memories Demo", 5 },
        { "PCSG90036", "Silent Hill: Book of Memories Demo", 5 },
    };
    for (const auto &title : titles) {
        if (title_id == title.title_id)
            return { title.game, title.delay };
    }
    return { "", 0 };
}

int effective_file_loading_delay(const int configured, const IOState &io) {
    return configured > 0 ? configured : io.title_file_loading_delay;
}

static constexpr bool IODIAG_ENABLED = false;

void iodiag_log_read_dst(const char *kind, SceUID fd, SceOff offset, SceSize nbyte, int result,
    Address dst, const char *block, const char *thread) {
    if (!IODIAG_ENABLED || nbyte < 4096)
        return;
    using namespace std::chrono;
    static steady_clock::time_point burst_start{};
    static uint32_t burst_count = 0;
    const auto now = steady_clock::now();
    if (now - burst_start >= seconds(5)) {
        burst_start = now;
        burst_count = 0;
    }
    if (burst_count >= 24)
        return;
    burst_count++;
    LOG_INFO("[IODIAG] {} dst=0x{:08X}..0x{:08X} block='{}' fd={} off={} size={} -> {} thread='{}'",
        kind, dst, dst + nbyte, block, log_hex(fd), offset, nbyte, result, thread);
}

int read_file_at(void *data, IOState &io, const SceUID fd, const SceSize size, const SceOff offset, const char *export_name) {
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    assert(data != nullptr);
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    if (!io.file_mutex.try_lock()) {
        const uint64_t contended = io.concurrent_positional_io.fetch_add(1, std::memory_order_relaxed) + 1;
        if (contended <= 8 || contended % 1000 == 0)
            LOG_WARN("[IODIAG] concurrent positional IO on fd {} (contended {} times)", log_hex(fd), contended);
        io.file_mutex.lock();
    }
    const std::lock_guard<std::mutex> lock(io.file_mutex, std::adopt_lock);

    const auto file = io.std_files.find(fd);
    if (file == io.std_files.end())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const SceOff previous = file->second.tell();
    if (previous < 0)
        return static_cast<int>(previous);
    if (!file->second.seek(offset, SCE_SEEK_SET))
        return IO_ERROR_UNK();

    const auto read = file->second.read(data, 1, size);

    // put the shared position back exactly as we found it
    file->second.seek(previous, SCE_SEEK_SET);

    if (IODIAG_ENABLED) {
        using namespace std::chrono;
        static steady_clock::time_point burst_start{};
        static uint32_t burst_count = 0;
        const auto now = steady_clock::now();
        if (now - burst_start >= seconds(5)) {
            burst_start = now;
            burst_count = 0;
        }
        if (burst_count < 16) {
            burst_count++;
            LOG_INFO("[IODIAG] pread fd={} offset={} size={} -> {}{}", log_hex(fd), offset, size,
                read, (read != size) ? "  SHORT READ" : "");
        }
    }
    return static_cast<int>(read);
}

int read_file_into_guest(MemState &mem, Address dst, IOState &io, SceUID fd, SceSize size, SceOff offset, const char *export_name) {
    const auto read_to = [&](void *host) {
        return offset < 0 ? read_file(host, io, fd, size, export_name) : read_file_at(host, io, fd, size, offset, export_name);
    };
    if (!mem.use_page_table || size == 0 || dst == 0)
        return read_to(Ptr<void>(dst).get(mem));

    const std::shared_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);

    uint8_t *const base = mem.page_table[dst / KiB(4)];
    bool contiguous = true;
    for (Address page = align_down(dst, KiB(4)) + KiB(4); page < dst + size; page += KiB(4)) {
        if (mem.page_table[page / KiB(4)] != base) {
            contiguous = false;
            break;
        }
    }

    static std::atomic<uint32_t> mapped_reads{ 0 };
    static std::atomic<uint32_t> split_reads{ 0 };
    if (base != mem.memory.get()) {
        const uint32_t n = mapped_reads.fetch_add(1, std::memory_order_relaxed) + 1;
        {
            static std::atomic<uint32_t> gpu_range_logs{ 0 };
            static std::atomic<int64_t> gpu_range_last_us{ 0 };
            const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            int64_t last = gpu_range_last_us.load(std::memory_order_relaxed);
            if (gpu_range_logs.fetch_add(1, std::memory_order_relaxed) < 8
                || (now_us - last >= 60'000'000 && gpu_range_last_us.compare_exchange_strong(last, now_us, std::memory_order_relaxed)))
                LOG_INFO("[IO] {}: file read of {} bytes into a GPU-mapped guest range 0x{:X}, resolved under the transition lock ({} such reads so far, {} split across backings)", export_name, size, dst, n, split_reads.load(std::memory_order_relaxed));
        }
    }
    if (contiguous)
        return read_to(Ptr<void>(dst).get(mem));

    split_reads.fetch_add(1, std::memory_order_relaxed);
    static thread_local std::vector<uint8_t> temp;
    temp.resize(size);
    const int got = read_to(temp.data());
    if (got <= 0)
        return got;
    uint32_t off = 0;
    while (off < static_cast<uint32_t>(got)) {
        const Address cur = dst + off;
        const uint32_t chunk = std::min<uint32_t>(static_cast<uint32_t>(got) - off, static_cast<uint32_t>(KiB(4) - (cur & 0xFFFu)));
        memcpy(Ptr<uint8_t>(cur).get(mem), temp.data() + off, chunk);
        off += chunk;
    }
    return got;
}

int write_file_at(const SceUID fd, const void *data, const SceSize size, const SceOff offset, IOState &io, const char *export_name) {
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    assert(data != nullptr);
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    const auto file = io.std_files.find(fd);
    if (file == io.std_files.end())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
    if (!file->second.can_write_file())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const SceOff previous = file->second.tell();
    if (previous < 0)
        return static_cast<int>(previous);
    if (!file->second.seek(offset, SCE_SEEK_SET))
        return IO_ERROR_UNK();

    const auto written = file->second.write(data, 1, size);
    file->second.seek(previous, SCE_SEEK_SET);
    return static_cast<int>(written);
}

int read_file(void *data, IOState &io, const SceUID fd, const SceSize size, const char *export_name) {
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    assert(data != nullptr);
    assert(size >= 0);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    const auto file = io.std_files.find(fd);
    if (file != io.std_files.end()) {
        const auto read = file->second.read(data, 1, size);
        LOG_TRACE_IF(log_file_op && log_file_read, "{}: Reading {} bytes of fd {}", export_name, read, log_hex(fd));
        return static_cast<int>(read);
    }

    const auto tty_file = io.tty_files.find(fd);
    if (tty_file != io.tty_files.end()) {
        if (tty_file->second == TTY_IN) {
            std::cin.read(static_cast<char *>(data), size);
            LOG_TRACE_IF(log_file_op && log_file_read, "{}: Reading terminal fd: {}, size: {}", export_name, log_hex(fd), size);
            return size;
        }
        return IO_ERROR_UNK();
    }

    return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
}

int write_file(SceUID fd, const void *data, const SceSize size, const IOState &io, const char *export_name) {
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    assert(data != nullptr);
    assert(size >= 0);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    if (fd < 0) {
        LOG_WARN("Error writing fd: {}, size: {}", log_hex(fd), size);
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
    }

    const auto tty_file = io.tty_files.find(fd);
    if (tty_file != io.tty_files.end()) {
        if (tty_file->second & TTY_OUT) {
            std::string s(static_cast<char const *>(data), size);

            // trim newline
            if (io.redirect_stdio) {
                std::cout << s;
            } else {
                if (!s.empty() && s.back() == '\n')
                    s.pop_back();
                // Always log it. This is the guest telling us what went wrong in its own words
                if (!s.empty())
                    LOG_INFO("*** TTY: {}", s);
            }

            return size;
        }
        return IO_ERROR_UNK();
    }

    const auto file = io.std_files.find(fd);
    if (file == io.std_files.end())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    boost::system::error_code parent_ec;
    if (!fs::is_directory(file->second.get_system_location().parent_path(), parent_ec)) {
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT); // TODO: Is it the right error code?
    }

    if (file->second.can_write_file()) {
        const auto written = file->second.write(data, 1, size);
        LOG_TRACE_IF(log_file_op, "{}: Writing to fd: {}, size: {}", export_name, log_hex(fd), size);
        return static_cast<int>(written);
    }

    return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
}

int write_file_from_guest(MemState &mem, Address src, IOState &io, SceUID fd, SceSize size, SceOff offset, const char *export_name) {
    const auto write_from = [&](const void *host) {
        return offset < 0 ? write_file(fd, host, size, io, export_name) : write_file_at(fd, host, size, offset, io, export_name);
    };
    if (src == 0 || size == 0 || !is_valid_addr_range(mem, src, src + size))
        return write_from(Ptr<const void>(src).get(mem));

    std::vector<uint8_t> copy(size);
    {
        const std::shared_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
        uint32_t off = 0;
        while (off < size) {
            const Address cur = src + off;
            const uint32_t chunk = std::min<uint32_t>(size - off, static_cast<uint32_t>(KiB(4) - (cur & 0xFFFu)));
            memcpy(copy.data() + off, Ptr<const uint8_t>(cur).get(mem), chunk);
            off += chunk;
        }
    }
    return write_from(copy.data());
}

int truncate_file(const SceUID fd, unsigned long long length, const IOState &io, const char *export_name) {
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const std::lock_guard<std::mutex> lock(io.file_mutex);
    const auto file = io.std_files.find(fd);
    if (file == io.std_files.end())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
    auto trunc = file->second.truncate(length);
    LOG_TRACE_IF(log_file_op, "{}: Truncating fd: {}, to size: {}", export_name, log_hex(fd), length);
    return trunc;
}

SceOff seek_file(const SceUID fd, const SceOff offset, const SceIoSeekMode whence, IOState &io, const char *export_name) {
    if (!(whence == SCE_SEEK_SET || whence == SCE_SEEK_CUR || whence == SCE_SEEK_END))
        return IO_ERROR(SCE_ERROR_ERRNO_EOPNOTSUPP);

    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    const auto file = io.std_files.find(fd);
    if (file == io.std_files.end())
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
    if (!file->second.seek(offset, whence))
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    const auto log_mode = [](const SceIoSeekMode whence) -> const char * {
        switch (whence) {
            STR_CASE(SCE_SEEK_SET);
            STR_CASE(SCE_SEEK_CUR);
            STR_CASE(SCE_SEEK_END);
        default:
            return "INVALID";
        }
    };

    LOG_TRACE_IF(log_file_op && log_file_seek, "{}: Seeking fd: {}, offset: {}, whence: {}", export_name, log_hex(fd), log_hex(offset), log_mode(whence));
    return file->second.tell();
}

SceOff tell_file(IOState &io, const SceUID fd, const char *export_name) {
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EMFILE);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    const auto std_file = io.std_files.find(fd);

    if (std_file == io.std_files.end()) {
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
    }

    return std_file->second.tell();
}

int stat_file(IOState &io, const char *file, SceIoStat *statp, const fs::path &vita_fs_path, const char *export_name, const SceUID fd) {
    const SlowIoCall slow_call{ export_name, file };
    assert(statp != nullptr);

    memset(statp, '\0', sizeof(SceIoStat));

    fs::path file_path = "";
    if (fd == invalid_fd) {
        auto device = device::get_device(file);
        auto device_for_icase = device;
        if (device == VitaIoDevice::_INVALID) {
            LOG_ERROR("Cannot find device for path: {}", file);
            return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
        }

        const auto translated_path = translate_path(file, device, io.device_paths);
        file_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio);
        if (const fs::path variant = savedata_case_variant(io, device_for_icase, file_path); !variant.empty())
            file_path = variant;

        boost::system::error_code stat_ec;
        if (!fs::exists(file_path, stat_ec)) {
            if (io.case_isens_find_enabled) {
                // Attempt a case-insensitive file search.
                const auto original_file_path = file_path;
                const auto cached_path = find_in_cache(io, string_utils::tolower(file_path.string()));
                if (!cached_path.empty()) {
                    file_path = cached_path;
                    LOG_TRACE("Found cached filepath at {}", file_path);
                } else {
                    const bool path_found = find_case_isens_path(io, device_for_icase, translated_path, file_path);
                    file_path = find_in_cache(io, string_utils::tolower(file_path.string()));
                    if (!file_path.empty() && path_found) {
                        LOG_TRACE("Found file on case-sensitive filesystem at {}", file_path);
                    } else {
                        LOG_ERROR("Missing file at {} (target path: {})", original_file_path, file);
                        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
                    }
                }
            } else {
                LOG_ERROR("Missing file at {} (target path: {})", file_path, file);
                return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
            }
        }
        LOG_TRACE_IF(log_file_op && log_file_stat, "{}: Statting file: {} ({})", export_name, file, device::construct_normalized_path(device, translated_path));
    } else { // We have previously opened and defined the location
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        const auto fd_file = io.std_files.find(fd);
        if (fd_file == io.std_files.end())
            return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

        file_path = fd_file->second.get_system_location();
        LOG_TRACE_IF(log_file_op && log_file_stat, "{}: Statting fd: {}", export_name, log_hex(fd));

        statp->st_attr = fd_file->second.get_file_mode();
    }

    std::uint64_t last_access_time_ticks;
    std::uint64_t creation_time_ticks;
    std::uint64_t last_modification_time_ticks;

#ifdef _WIN32
    struct _stati64 sb;
    if (_wstati64(file_path.generic_path().wstring().c_str(), &sb) < 0)
        return IO_ERROR_UNK();
#else
    struct stat64 sb;
    if (stat64(file_path.generic_path().string().c_str(), &sb) < 0)
        return IO_ERROR_UNK();
#endif

    last_access_time_ticks = RTC_OFFSET + (uint64_t)sb.st_atime * VITA_CLOCKS_PER_SEC;
    creation_time_ticks = RTC_OFFSET + (uint64_t)sb.st_ctime * VITA_CLOCKS_PER_SEC;
    last_modification_time_ticks = RTC_OFFSET + (uint64_t)sb.st_mtime * VITA_CLOCKS_PER_SEC;

#ifndef _WIN32
#undef st_atime
#undef st_mtime
#undef st_ctime
#endif

    // report regular files as readable but not executable
    statp->st_mode = SCE_S_IRUSR | SCE_S_IRGRP | SCE_S_IROTH;

    boost::system::error_code type_ec;
    if (fs::is_regular_file(file_path, type_ec)) {
        const auto size_bytes = fs::file_size(file_path, type_ec);
        statp->st_size = type_ec ? 0 : size_bytes;
        statp->st_attr = SCE_SO_IFREG;
        statp->st_mode |= SCE_S_IFREG;
    }
    if (fs::is_directory(file_path, type_ec)) {
        statp->st_attr = SCE_SO_IFDIR;
        statp->st_mode |= SCE_S_IFDIR | SCE_S_IXUSR | SCE_S_IXGRP | SCE_S_IXOTH;
    }

    __RtcTicksToPspTime(&statp->st_atime, last_access_time_ticks);
    __RtcTicksToPspTime(&statp->st_mtime, last_modification_time_ticks);
    __RtcTicksToPspTime(&statp->st_ctime, creation_time_ticks);

    return 0;
}

int stat_file_by_fd(IOState &io, const SceUID fd, SceIoStat *statp, const fs::path &vita_fs_path, const char *export_name) {
    assert(statp != nullptr);
    memset(statp, '\0', sizeof(SceIoStat));

    std::string vita_loc;
    {
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        const auto std_file = io.std_files.find(fd);
        if (std_file == io.std_files.end()) {
            return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
        }
        vita_loc = std_file->second.get_vita_loc();
    }

    return stat_file(io, vita_loc.c_str(), statp, vita_fs_path, export_name, fd);
}

int close_file(IOState &io, const SceUID fd, const char *export_name) {
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EMFILE);

    const std::lock_guard<std::mutex> lock(io.file_mutex);

    LOG_TRACE_IF(log_file_op, "{}: Closing file fd: {}", export_name, log_hex(fd));

    const auto file = io.std_files.find(fd);
    const bool complete = file == io.std_files.end() || !(file->second.get_open_mode() & SCE_O_WRONLY) || fflush(file->second.get_file_pointer()) == 0;

    io.tty_files.erase(fd);
    io.std_files.erase(fd);

    return complete ? 0 : IO_ERROR(SCE_ERROR_ERRNO_ENOSPC);
}

int remove_file(IOState &io, const char *file, const fs::path &vita_fs_path, const char *export_name) {
    auto device = device::get_device(file);
    const auto device_for_icase = device;
    if (device == VitaIoDevice::_INVALID) {
        LOG_ERROR("Cannot find device for path: {}", file);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    const auto translated_path = translate_path(file, device, io.device_paths);
    if (translated_path.empty()) {
        LOG_ERROR("Cannot translate path: {}", translated_path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    auto emulated_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, emulated_path); !variant.empty())
        emulated_path = variant;
    boost::system::error_code probe_ec;
    if (!fs::exists(emulated_path, probe_ec) || fs::is_directory(emulated_path, probe_ec)) {
        LOG_ERROR("File does not exist at path: {} (target path: {})", emulated_path, file);
    }

    LOG_TRACE_IF(log_file_op, "{}: Removing file {} ({})", export_name, file, device::construct_normalized_path(device, translated_path));

    boost::system::error_code error_code{};
    auto res = fs::detail::remove(emulated_path, &error_code);

    if (!(res && !(error_code.value()))) {
        LOG_ERROR("Cannot remove file: {} ({})", file, device::construct_normalized_path(device, translated_path));
        LOG_ERROR("Error code: {} ({})", error_code.value(), error_code.message());
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    return 0;
}

int rename(IOState &io, const char *old_name, const char *new_name, const fs::path &vita_fs_path, const char *export_name) {
    auto device = device::get_device(old_name);
    const auto device_for_icase = device;
    if (device == VitaIoDevice::_INVALID) {
        LOG_ERROR("Cannot find device for path: {}", old_name);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    const auto translated_old_path = translate_path(old_name, device, io.device_paths);
    if (translated_old_path.empty()) {
        LOG_ERROR("Cannot translate path: {}", translated_old_path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    std::string full_new_name = new_name;
    if (!full_new_name.contains(':')) {
        const std::string_view old_view = old_name;
        const bool bare_name = full_new_name.find_first_of("/\\") == std::string::npos;
        full_new_name.insert(0, old_view.substr(0, (bare_name ? old_view.find_last_of("/\\:") : old_view.find(':')) + 1));
    }

    auto new_device = device::get_device(full_new_name);
    const auto new_device_for_icase = new_device;
    if (new_device == VitaIoDevice::_INVALID) {
        LOG_ERROR("Cannot find device for path: {}", new_name);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    const auto translated_new_path = translate_path(full_new_name.c_str(), new_device, io.device_paths);
    if (translated_new_path.empty()) {
        LOG_ERROR("Cannot translate path: {}", translated_new_path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    auto emulated_old_path = device::construct_emulated_path(device, translated_old_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, emulated_old_path); !variant.empty())
        emulated_old_path = variant;
    boost::system::error_code probe_ec;
    if (!fs::exists(emulated_old_path, probe_ec)) {
        LOG_ERROR("File does not exist at path: {} (target path: {})", emulated_old_path, old_name);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    auto emulated_new_path = device::construct_emulated_path(new_device, translated_new_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, new_device_for_icase, emulated_new_path, true); !variant.empty()) {
        // the same file means only its case changes, which keeps the new spelling
        emulated_new_path = (variant == emulated_old_path) ? variant.parent_path() / emulated_new_path.filename() : variant;
    }

    LOG_TRACE_IF(log_file_op, "{}: Renaming file {} to {} ({} to {})", export_name, old_name, new_name, emulated_old_path, emulated_new_path);

    boost::system::error_code error_code{};
    fs::rename(emulated_old_path, emulated_new_path, error_code);

    if (error_code.value()) {
        LOG_ERROR("Cannot rename file: {} to {} ({} to {})", old_name, new_name, emulated_old_path, emulated_new_path);
        LOG_ERROR("Error code: {} ({})", error_code.value(), error_code.message());
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    return 0;
}

SceUID open_dir(IOState &io, const char *path, const fs::path &vita_fs_path, const char *export_name) {
    const SlowIoCall slow_call{ export_name, path };
    io.guest_io_ops.fetch_add(1, std::memory_order_relaxed);
    auto device = device::get_device(path);
    auto device_for_icase = device;
    const auto translated_path = translate_path(path, device, io.device_paths);

    auto dir_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio) / "";
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, dir_path); !variant.empty())
        dir_path = variant / "";
    boost::system::error_code probe_ec;
    if (!fs::exists(dir_path, probe_ec)) {
        if (io.case_isens_find_enabled) {
            // Attempt a case-insensitive file search.
            const auto original_dir_path = dir_path;
            const auto cached_path = find_in_cache(io, string_utils::tolower(dir_path.string()));
            if (!cached_path.empty()) {
                dir_path = cached_path;
                LOG_TRACE("Found cached directory path at {}", dir_path);
            } else {
                const bool path_found = find_case_isens_path(io, device_for_icase, translated_path, dir_path);
                dir_path = find_in_cache(io, string_utils::tolower(fs::path(dir_path).remove_trailing_separator().string()));
                if (!dir_path.empty() && path_found) {
                    LOG_TRACE("Found directory on case-sensitive filesystem at {}", dir_path);
                } else {
                    LOG_ERROR("Directory does not exist at {} (target path: {})", original_dir_path, path);
                    return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
                }
            }
        } else {
            LOG_ERROR("Directory does not exist at: {} (target path: {})", dir_path, path);
            return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
        }
    }

    const DirPtr opened = create_shared_dir(dir_path);
    if (!opened) {
        LOG_ERROR("Failed to open directory at: {} (target path: {})", dir_path, path);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    const auto normalized = device::construct_normalized_path(device, translated_path);
    const DirStats d{ path, normalized, dir_path, opened };
    const auto fd = io.next_fd++;
    {
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        io.dir_entries.emplace(fd, d);
    }

    LOG_TRACE_IF(log_file_op, "{}: Opening dir {} ({}), fd: {}", export_name, path, normalized, log_hex(fd));

    return fd;
}

SceUID read_dir(IOState &io, const SceUID fd, SceIoDirent *dent, const fs::path &vita_fs_path, const char *export_name) {
    assert(dent != nullptr);

    memset(dent->d_name, '\0', sizeof(dent->d_name));

    std::optional<DirStats> dir;
    {
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        const auto found = io.dir_entries.find(fd);
        if (found != io.dir_entries.end())
            dir.emplace(found->second);
    }

    if (dir) {
        // Refuse any fd that is not explicitly a directory
        if (!dir->is_directory())
            return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

        const auto d = dir->get_dir_ptr();
        if (!d)
            return 0;

        const auto d_name_utf8 = get_file_in_dir(d);
        strncpy(dent->d_name, d_name_utf8.c_str(), sizeof(dent->d_name) - 1);

        const auto cur_path = dir->get_system_location() / d_name_utf8;
        if (!(cur_path.filename_is_dot() || cur_path.filename_is_dot_dot())) {
            const auto file_path = std::string(dir->get_vita_loc()) + '/' + d_name_utf8;

            LOG_TRACE_IF(log_file_op, "{}: Reading entry {} of fd: {}", export_name, file_path, log_hex(fd));
            if (stat_file(io, file_path.c_str(), &dent->d_stat, vita_fs_path, export_name) < 0)
                return IO_ERROR(SCE_ERROR_ERRNO_EMFILE);
            else
                return 1; // move to the next file
        }
        return read_dir(io, fd, dent, vita_fs_path, export_name);
    }

    return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);
}

bool copy_path(const fs::path &src_path, const fs::path &vita_fs_path, const std::string &app_title_id, const std::string &app_category) {
    // Check if is path
    if (app_category.contains("gp")) {
        const auto app_path{ vita_fs_path / "ux0/app" / app_title_id };
        if (!fs_utils::copy_directory_contents(src_path, app_path))
            return false;

        boost::system::error_code ec;
        fs::remove_all(src_path, ec);
        if (ec)
            LOG_WARN("Update installed, but its folder {} could not be removed: {}", src_path, ec.message());
    }

    return true;
}

int create_dir(IOState &io, const char *dir, int mode, const fs::path &vita_fs_path, const char *export_name, const bool recursive) {
    auto device = device::get_device(dir);
    const auto device_for_icase = device;
    const auto translated_path = translate_path(dir, device, io.device_paths);
    if (translated_path.empty()) {
        LOG_ERROR("Failed to translate path: {}", dir);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    auto emulated_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, emulated_path, true); !variant.empty())
        emulated_path = variant;
    boost::system::error_code ec;
    if (recursive)
        return fs::create_directories(emulated_path, ec);
    if (fs::exists(emulated_path, ec))
        return IO_ERROR(SCE_ERROR_ERRNO_EEXIST);

    const auto parent_path = fs::path(emulated_path).remove_trailing_separator().parent_path();
    if (!fs::exists(parent_path, ec)) // Vita cannot recursively create directories
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);

    LOG_TRACE_IF(log_file_op, "{}: Creating new dir {} ({})", export_name, dir, device::construct_normalized_path(device, translated_path));

    if (!fs::create_directory(emulated_path, ec)) {
        LOG_ERROR("Failed to create directory at {} (target path: {})", emulated_path, dir);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    return 0;
}

int close_dir(IOState &io, const SceUID fd, const char *export_name) {
    if (fd < 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EMFILE);

    size_t erased_entries = 0;
    {
        const std::lock_guard<std::mutex> lock(io.file_mutex);
        erased_entries = io.dir_entries.erase(fd);
    }

    LOG_TRACE_IF(log_file_op, "{}: Closing dir fd: {}", export_name, log_hex(fd));

    if (erased_entries == 0)
        return IO_ERROR(SCE_ERROR_ERRNO_EBADFD);

    return 0;
}

int remove_dir(IOState &io, const char *dir, const fs::path &vita_fs_path, const char *export_name) {
    auto device = device::get_device(dir);
    const auto device_for_icase = device;
    if (device == VitaIoDevice::_INVALID) {
        LOG_ERROR("Cannot find device for path: {}", dir);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    const auto translated_path = translate_path(dir, device, io.device_paths);
    if (translated_path.empty()) {
        LOG_ERROR("Cannot translate path: {}", dir);
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    LOG_TRACE_IF(log_file_op, "{}: Removing dir {} ({})", export_name, dir, device::construct_normalized_path(device, translated_path));

    auto emulated_path = device::construct_emulated_path(device, translated_path, vita_fs_path, io.redirect_stdio);
    if (const fs::path variant = savedata_case_variant(io, device_for_icase, emulated_path); !variant.empty())
        emulated_path = variant;
    boost::system::error_code ec;
    const auto removed = fs::remove_all(emulated_path, ec);
    if (ec || removed == 0) {
        LOG_ERROR("Cannot remove dir: {} ({})", dir, device::construct_normalized_path(device, translated_path));
        return IO_ERROR(SCE_ERROR_ERRNO_ENOENT);
    }

    return 0;
}

static std::string standardize_path(std::string_view path) {
    // replace app0:... by app0:/...
    bool start_with_app0 = path.starts_with("app0:");
    if (start_with_app0 && path.size() >= 6 && path[5] != '/')
        return "app0:/" + std::string(path.substr(5));
    else
        return std::string(path);
}

SceUID create_overlay(IOState &io, SceFiosProcessOverlay *fios_overlay) {
    std::lock_guard<std::mutex> lock(io.overlay_mutex);

    FiosOverlay overlay{
        .id = io.next_overlay_id++,
        .type = fios_overlay->type,
        .order = fios_overlay->order,
        .process_id = fios_overlay->process_id,
        .dst = standardize_path(fios_overlay->dst),
        .src = standardize_path(fios_overlay->src)
    };

    // find location where to put it
    size_t overlay_index = 0;
    // lower order first and in case of equality, last one inserted first
    while (overlay_index < io.overlays.size() && io.overlays[overlay_index].order < overlay.order)
        overlay_index++;
    auto res = overlay.id;
    io.overlays.insert(io.overlays.begin() + overlay_index, std::move(overlay));

    return res;
}

std::string resolve_path(IOState &io, const char *input, const fs::path &vita_fs_path, const SceUInt32 min_order, const SceUInt32 max_order) {
    std::lock_guard<std::mutex> lock(io.overlay_mutex);

    const std::string curr_path = input;

    size_t overlay_idx = 0;
    while (overlay_idx < io.overlays.size() && io.overlays[overlay_idx].order < min_order)
        overlay_idx++;

    for (; overlay_idx < io.overlays.size(); overlay_idx++) {
        const FiosOverlay &overlay = io.overlays[overlay_idx];

        if (overlay.order > max_order)
            break;

        if (!curr_path.starts_with(overlay.dst))
            continue;

        const std::string candidate = overlay.src + curr_path.substr(overlay.dst.size());

        if (overlay.type == SCE_FIOS_OVERLAY_TYPE_OPAQUE)
            return candidate;

        VitaIoDevice candidate_device = device::get_device(candidate.c_str());
        if (candidate_device == VitaIoDevice::_INVALID)
            continue;

        const fs::path host_path = expand_path(io, candidate.c_str(), vita_fs_path);
        if (fs::exists(host_path))
            return candidate;
    }

    return curr_path;
}
