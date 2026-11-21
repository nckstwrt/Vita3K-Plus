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

#include "interface.h"
#include "archive.h"

#include "module/load_module.h"

#include <cheat/functions.h>
#include <config/state.h>
#include <ctime>
#include <ctrl/state.h>
#include <dialog/state.h>
#include <display/functions.h>
#include <display/state.h>
#include <emuenv/state.h>
#include <io/functions.h>
#include <io/vfs.h>
#include <kernel/state.h>
#include <lang/state.h>
#include <packages/pkg.h>
#include <packages/sfo.h>
#include <renderer/state.h>
#include <renderer/texture_cache.h>

#include <miniz.h>
#include <pugixml.hpp>

#include <modules/module_parent.h>
#include <string>
#include <util/log.h>
#include <util/string_utils.h>
#include <util/vector_utils.h>
#include <util/vita_theme_utils.h>

#include <cpu/functions.h>
#include <gdbstub/functions.h>
#include <stb_image_write.h>

#if USE_DISCORD
#include <app/discord.h>
#endif

#include "patch/patch.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <memory>
#include <numeric>
#include <regex>

typedef std::shared_ptr<mz_zip_archive> ZipPtr;

inline void delete_zip(mz_zip_archive *zip) {
    mz_zip_reader_end(zip);
    delete zip;
}

static size_t write_to_buffer(void *pOpaque, mz_uint64 file_ofs, const void *pBuf, size_t n) {
    vfs::FileBuffer *const buffer = static_cast<vfs::FileBuffer *>(pOpaque);
    assert(file_ofs == buffer->size());
    const uint8_t *const first = static_cast<const uint8_t *>(pBuf);
    const uint8_t *const last = &first[n];
    buffer->insert(buffer->end(), first, last);

    return n;
}

static const char *miniz_get_error(const ZipPtr &zip) {
    return mz_zip_get_error_string(mz_zip_get_last_error(zip.get()));
}

static std::string fallback_theme_root_name(const std::string &content_path) {
    std::string trimmed = content_path;
    while (!trimmed.empty() && ((trimmed.back() == '/') || (trimmed.back() == '\\')))
        trimmed.pop_back();

    if (trimmed.empty())
        return {};

    const auto separator = trimmed.find_last_of("/\\");
    return (separator == std::string::npos) ? trimmed : trimmed.substr(separator + 1);
}

// an archive entry must stay inside the folder its content installs into
static bool is_safe_archive_path(std::string_view relative) {
    if (relative.starts_with('/') || relative.starts_with('\\') || relative.find(':') != std::string_view::npos)
        return false;
    while (!relative.empty()) {
        const size_t separator = relative.find_first_of("/\\");
        if (relative.substr(0, separator) == "..")
            return false;
        if (separator == std::string_view::npos)
            break;
        relative.remove_prefix(separator + 1);
    }
    return true;
}

static bool is_nonpdrm(EmuEnvState &emuenv, const fs::path &output_path, std::string *failure = nullptr) {
    const auto app_license_path{ emuenv.vita_fs_path / "ux0/license" / emuenv.app_info.app_title_id / fmt::format("{}.rif", emuenv.app_info.app_content_id) };
    const auto is_patch_found_app_license = (emuenv.app_info.app_category == "gp") && fs::exists(app_license_path);
    if (fs::exists(output_path / "sce_sys/package/work.bin") || is_patch_found_app_license) {
        fs::path licpath = is_patch_found_app_license ? app_license_path : output_path / "sce_sys/package/work.bin";
        LOG_INFO("Decrypt layer: {}", output_path);
        if (!decrypt_install_nonpdrm(emuenv, licpath, output_path, failure)) {
            LOG_ERROR("NoNpDrm installation failed, deleting data!");
            boost::system::error_code ec;
            fs::remove_all(output_path, ec);
            return false;
        }
        return true;
    }

    if (failure)
        *failure = fmt::format("{} could not be decrypted: no licence was found (its sce_sys/package folder has no work.bin, and no licence for {} is installed).",
            emuenv.app_info.app_title, emuenv.app_info.app_title_id);
    return false;
}

static bool set_content_path(EmuEnvState &emuenv, const bool is_theme, fs::path &dest_path, std::string *failure = nullptr) {
    const auto reject = [&](std::string reason) {
        LOG_ERROR("Rejecting content: {}", reason);
        if (failure)
            *failure = std::move(reason);
        return false;
    };
    // these ids name folders a reinstall removes so an empty or path-like id must never reach them
    const bool is_theme_content = emuenv.app_info.app_category == "ac" && is_theme;
    if (!is_theme_content && !sfo::is_safe_folder_name(emuenv.app_info.app_title_id))
        return reject(fmt::format("{}: its title ID '{}' cannot be used as a folder name.", emuenv.app_info.app_title, emuenv.app_info.app_title_id));
    const auto app_path = dest_path / "app" / emuenv.app_info.app_title_id;

    if (emuenv.app_info.app_category == "ac") {
        if (is_theme) {
            if (!sfo::is_safe_folder_name(emuenv.app_info.app_content_id))
                return reject(fmt::format("{}: the theme's content ID '{}' cannot be used as a folder name.", emuenv.app_info.app_title, emuenv.app_info.app_content_id));
            dest_path /= fs::path("theme") / emuenv.app_info.app_content_id;
            emuenv.app_info.app_title += " (Theme)";
        } else {
            if (emuenv.app_info.app_content_id.size() <= 20 || !sfo::is_safe_folder_name(emuenv.app_info.app_content_id.substr(20)))
                return reject(fmt::format("{}: the DLC's content ID '{}' cannot be used as a folder name.", emuenv.app_info.app_title, emuenv.app_info.app_content_id));
            emuenv.app_info.app_content_id = emuenv.app_info.app_content_id.substr(20);
            dest_path /= fs::path("addcont") / emuenv.app_info.app_title_id / emuenv.app_info.app_content_id;
            emuenv.app_info.app_title += " (DLC)";
        }
    } else if (emuenv.app_info.app_category.contains("gp")) {
        if (!fs::exists(app_path) || fs::is_empty(app_path))
            return reject(fmt::format("{} (Patch): install the game itself ({}) before this update.", emuenv.app_info.app_title, emuenv.app_info.app_title_id));
        dest_path /= fs::path("patch") / emuenv.app_info.app_title_id;
        emuenv.app_info.app_title += " (Patch)";
    } else {
        dest_path = app_path;
        emuenv.app_info.app_title += " (App)";
    }

    return true;
}

static void set_theme_name(EmuEnvState &emuenv, const vfs::FileBuffer &buffer, const std::string &fallback_id_hint = {}) {
    std::string content_id;
    std::string title;

    pugi::xml_document doc;
    if (doc.load_buffer(buffer.data(), buffer.size())) {
        const auto info = doc.child("theme").child("InfomationProperty");
        content_id = info.child("m_contentId").text().as_string();
        title = info.child("m_title").child("m_default").text().as_string();
    } else {
        LOG_WARN("Unable to parse theme.xml metadata during install, falling back to folder/title-derived theme identity");
    }

    const std::string resolved_id = vita_theme_utils::resolve_theme_id(
        content_id,
        fallback_id_hint,
        title,
        buffer.empty() ? nullptr : buffer.data(),
        buffer.size());
    emuenv.app_info.app_content_id = resolved_id;
    emuenv.app_info.app_title_id = resolved_id;

    if (!title.empty()) {
        emuenv.app_info.app_title = title;
    } else if (emuenv.app_info.app_title.empty()) {
        emuenv.app_info.app_title = resolved_id;
    }
}

static std::string describe_unpack_failure(const std::string &title, const InstallStorage &storage, const mz_zip_error error, const int io_errno,
    const std::string &entry, const fs::path &file_output, const uint64_t still_needed) {
    switch (error) {
    case MZ_ZIP_NO_ERROR:
    case MZ_ZIP_DECOMPRESSION_FAILED:
    case MZ_ZIP_UNEXPECTED_DECOMPRESSED_SIZE:
    case MZ_ZIP_CRC_CHECK_FAILED:
    case MZ_ZIP_INVALID_HEADER_OR_CORRUPTED: {
        const char *what = (error == MZ_ZIP_NO_ERROR)        ? "its compressed data is invalid"
            : (error == MZ_ZIP_INVALID_HEADER_OR_CORRUPTED)  ? "its header is damaged"
            : (error == MZ_ZIP_UNEXPECTED_DECOMPRESSED_SIZE) ? "it unpacked to the wrong size"
                                                             : "the unpacked data does not match the archive's checksum";
        return fmt::format("The archive is damaged: {} could not be unpacked ({}), so {} was not installed. Download the archive again, or test it on a PC with 7-Zip (Test archive).",
            entry, what, title);
    }
    case MZ_ZIP_FILE_READ_FAILED:
    case MZ_ZIP_FILE_SEEK_FAILED:
        return fmt::format("Reading the archive failed at {}{}, so {} was not installed. The archive may be incomplete, or the storage it is on may have a problem.",
            entry, errno_suffix(io_errno), title);
    case MZ_ZIP_UNSUPPORTED_METHOD:
    case MZ_ZIP_UNSUPPORTED_ENCRYPTION:
    case MZ_ZIP_UNSUPPORTED_FEATURE:
        return fmt::format("{} uses a zip feature the installer cannot unpack ({}), so {} was not installed. Make the archive again as a plain zip (Deflate or Store, no password).",
            entry, mz_zip_get_error_string(error), title);
    case MZ_ZIP_WRITE_CALLBACK_FAILED:
    case MZ_ZIP_FILE_OPEN_FAILED:
    case MZ_ZIP_FILE_CREATE_FAILED:
    case MZ_ZIP_FILE_WRITE_FAILED:
    case MZ_ZIP_FILE_CLOSE_FAILED:
        if (storage_ran_out(io_errno, storage.folder, still_needed))
            return not_enough_storage_message(title, storage);
        return fmt::format("{}: could not write {}{}.", title, fs_utils::path_to_utf8(file_output), errno_suffix(io_errno));
    case MZ_ZIP_ALLOC_FAILED:
        return fmt::format("{}: ran out of memory while unpacking {}.", title, entry);
    default:
        return fmt::format("{}: unpacking {} failed ({}).", title, entry, mz_zip_get_error_string(error));
    }
}

static bool install_archive_content(EmuEnvState &emuenv, const ZipPtr &zip, const std::string &content_path, const std::function<void(ArchiveContents)> &progress_callback, const ReinstallCallback &reinstall_callback, std::string &failure) {
    std::string sfo_path = "sce_sys/param.sfo";
    std::string theme_path = "theme.xml";
    vfs::FileBuffer buffer, theme;
    const std::string content_name = content_path.empty() ? "<archive root>" : content_path;
    const auto fail = [&](std::string reason) {
        LOG_ERROR("Install of archive content '{}' failed: {}", content_name, reason);
        failure = std::move(reason);
        return false;
    };

    LOG_INFO("Installing archive content '{}'", content_name);

    const auto is_theme = mz_zip_reader_extract_file_to_callback(zip.get(), (content_path + theme_path).c_str(), &write_to_buffer, &theme, 0);
    const std::string theme_root_name = fallback_theme_root_name(content_path);

    LOG_INFO("Reading {}{} from archive...", content_path, sfo_path);
    auto output_path{ emuenv.vita_fs_path / "ux0" };
    if (mz_zip_reader_extract_file_to_callback(zip.get(), (content_path + sfo_path).c_str(), &write_to_buffer, &buffer, 0)) {
        LOG_INFO("param.sfo read ({} bytes)", buffer.size());
        if (!sfo::get_param_info(emuenv.app_info, buffer, emuenv.cfg.sys_lang)) {
            LOG_ERROR("Rejecting content '{}': param.sfo failed to parse ({} bytes)", content_path, buffer.size());
            return fail(fmt::format("{}{} in the archive is damaged, so that content could not be installed.", content_path, sfo_path));
        }
        if (!set_content_path(emuenv, is_theme, output_path, &failure))
            return false;
    } else if (is_theme) {
        set_theme_name(emuenv, theme, theme_root_name);
        output_path /= fs::path("theme") / emuenv.app_info.app_content_id;
    } else {
        LOG_CRITICAL("miniz error: {} extracting file: {}", miniz_get_error(zip), sfo_path);
        return fail(fmt::format("{}{} could not be read from the archive (it may be damaged).", content_path, sfo_path));
    }

    const std::string title = emuenv.app_info.app_title;
    LOG_INFO("Content {} [{}] installs to {}", title, emuenv.app_info.app_title_id, output_path);

    InstallStorage storage{ emuenv.vita_fs_path };
    bool has_package_folder = false;
    bool has_work_bin = false;
    for (mz_uint i = 0, count = mz_zip_reader_get_num_files(zip.get()); i < count; i++) {
        mz_zip_archive_file_stat file_stat;
        if (!mz_zip_reader_file_stat(zip.get(), i, &file_stat))
            continue;
        const std::string_view entry_name = file_stat.m_filename;
        if (!entry_name.starts_with(content_path))
            continue;
        const std::string_view relative = entry_name.substr(content_path.size());
        if (!is_safe_archive_path(relative)) {
            LOG_ERROR("Rejecting content '{}': archive entry '{}' would extract outside its folder", content_path, entry_name);
            return fail(fmt::format("The archive is damaged or unsafe: {} would be written outside the folder of {}.", entry_name, title));
        }
        storage.unpacked += file_stat.m_uncomp_size;
        has_package_folder |= relative.starts_with("sce_sys/package/");
        has_work_bin |= relative == "sce_sys/package/work.bin";
    }
    {
        boost::system::error_code license_ec;
        const auto app_license_path{ emuenv.vita_fs_path / "ux0/license" / emuenv.app_info.app_title_id / fmt::format("{}.rif", emuenv.app_info.app_content_id) };
        const bool patch_with_license = emuenv.app_info.app_category == "gp" && fs::exists(app_license_path, license_ec);
        storage.decrypts = has_package_folder && emuenv.app_info.app_title_id.starts_with("PCS") && (has_work_bin || patch_with_license);
    }

    boost::system::error_code ec;
    const auto created = fs::create_directories(output_path, ec);
    if (ec) {
        return fail(storage_ran_out(storage_errno(ec), output_path, 0) ? not_enough_storage_message(title, storage)
                                                                       : fmt::format("{}: could not create the folder {} ({}).", title, fs_utils::path_to_utf8(output_path), ec.message()));
    }
    if (!created) {
        if (reinstall_callback) {
            if (!reinstall_callback(emuenv.app_info.app_title, emuenv.app_info.app_title_id)) {
                LOG_INFO("{} already installed, skipping", emuenv.app_info.app_title_id);
                return true;
            }
        }
        const auto remove_start = std::chrono::steady_clock::now();
        LOG_INFO("Removing previous install at {} before reinstall...", output_path);
        fs::remove_all(output_path, ec);
        if (ec)
            return fail(fmt::format("{}: the previous install at {} could not be removed ({}).", title, fs_utils::path_to_utf8(output_path), ec.message()));
        LOG_INFO("Previous install removed in {} ms", std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - remove_start).count());
    }

    FailedInstallCleanup cleanup{ { output_path, fs_utils::path_concat(output_path, "_dec") } };
    storage.free_at_start = available_storage(output_path);
    LOG_INFO("{} unpacks to {}{}; {} free in {}", title, format_storage_size(storage.unpacked),
        storage.decrypts ? fmt::format(", then is decrypted into a second copy (about {} needed while installing)", format_storage_size(storage.unpacked * 2)) : std::string(),
        storage.free_at_start ? format_storage_size(*storage.free_at_start) : std::string("unknown"), emuenv.vita_fs_path);

    float file_progress = 0;
    float decrypt_progress = 0;

    const auto update_progress = [&]() {
        if (progress_callback)
            progress_callback({ {}, {}, { file_progress * 0.7f + decrypt_progress * 0.3f } });
    };

    mz_uint num_files = mz_zip_reader_get_num_files(zip.get());
    LOG_INFO("Extracting {} archive file(s) to {}...", num_files, output_path);
    for (mz_uint i = 0; i < num_files; i++) {
        mz_zip_archive_file_stat file_stat;
        if (!mz_zip_reader_file_stat(zip.get(), i, &file_stat)) {
            continue;
        }
        const std::string m_filename = file_stat.m_filename;
        if (m_filename.starts_with(content_path)) {
            file_progress = static_cast<float>(i) / num_files * 100.0f;
            update_progress();

            std::string replace_filename = m_filename.substr(content_path.size());
            const fs::path file_output = (output_path / fs_utils::utf8_to_path(replace_filename)).generic_path();
            const bool entry_is_folder = mz_zip_reader_is_file_a_directory(zip.get(), i);
            const fs::path folder = entry_is_folder ? file_output : file_output.parent_path();
            fs::create_directories(folder, ec);
            if (ec) {
                LOG_ERROR("Could not create {}: {}", folder, ec.message());
                return fail(storage_ran_out(storage_errno(ec), output_path, 0) ? not_enough_storage_message(title, storage)
                                                                               : fmt::format("{}: could not create the folder {} ({}).", title, fs_utils::path_to_utf8(folder), ec.message()));
            }
            if (!entry_is_folder) {
                LOG_INFO("Extracting {}", file_output);
                // miniz keeps its last error across calls (the theme.xml probe above leaves "file not found") and sets none when inflating fails
                mz_zip_clear_last_error(zip.get());
                errno = 0;
                if (!mz_zip_reader_extract_to_file(zip.get(), i, fs_utils::path_to_utf8(file_output).c_str(), 0)) {
                    const int io_errno = errno;
                    const mz_zip_error error = mz_zip_peek_last_error(zip.get());
                    boost::system::error_code size_ec;
                    const uint64_t written = fs::exists(file_output, size_ec) ? fs::file_size(file_output, size_ec) : 0;
                    const uint64_t still_needed = file_stat.m_uncomp_size > written ? file_stat.m_uncomp_size - written : 0;
                    const std::optional<uint64_t> free_now = available_storage(output_path);
                    LOG_ERROR("Failed to extract {}: {} (miniz error {}, errno {}{}, {} of {} bytes written, {} free)", file_output,
                        error == MZ_ZIP_NO_ERROR ? "inflating its data failed" : mz_zip_get_error_string(error), static_cast<int>(error), io_errno, errno_suffix(io_errno),
                        written, file_stat.m_uncomp_size, free_now ? format_storage_size(*free_now) : std::string("unknown"));
                    return fail(describe_unpack_failure(title, storage, error, io_errno, m_filename, file_output, still_needed));
                }
            }
        }
    }

    if (fs::exists(output_path / "sce_sys/package/", ec) && emuenv.app_info.app_title_id.starts_with("PCS")) {
        update_progress();
        if (!is_nonpdrm(emuenv, output_path, &failure))
            return fail(failure.empty() ? fmt::format("{}: decrypting it failed.", title) : failure);
        decrypt_progress = 100.f;
    }
    if (!copy_path(output_path, emuenv.vita_fs_path, emuenv.app_info.app_title_id, emuenv.app_info.app_category)) {
        const std::optional<uint64_t> free_now = available_storage(emuenv.vita_fs_path);
        const bool full = free_now && *free_now < INSTALL_STORAGE_FLOOR;
        return fail(fmt::format("{} The game may now be partly updated.", full ? not_enough_storage_message(title, storage) : fmt::format("{}: copying the update into the game's folder failed: install the update again.", title)));
    }

    update_progress();

    LOG_INFO("{} [{}] installed successfully!", emuenv.app_info.app_title, emuenv.app_info.app_title_id);

    cleanup.finished = true;
    return true;
}

static std::vector<std::string> get_archive_contents_path(const ZipPtr &zip, bool *vitamin = nullptr) {
    mz_uint num_files = mz_zip_reader_get_num_files(zip.get());
    std::vector<std::string> content_path;
    std::string sfo_path = "sce_sys/param.sfo";
    std::string theme_path = "theme.xml";

    for (mz_uint i = 0; i < num_files; i++) {
        mz_zip_archive_file_stat file_stat;
        if (!mz_zip_reader_file_stat(zip.get(), i, &file_stat))
            continue;

        std::string m_filename = std::string(file_stat.m_filename);
        if (m_filename.contains("sce_module/steroid.suprx")) {
            LOG_CRITICAL("A Vitamin dump was detected, aborting installation...");
            if (vitamin)
                *vitamin = true;
#ifdef __ANDROID__
            // SDL_ShowAndroidToast("Vitamin dumps are not supported!", 1, -1, 0, 0);
#endif
            content_path.clear();
            break;
        }

        const auto is_content = m_filename.contains(sfo_path) || m_filename.contains(theme_path);
        if (is_content) {
            const auto content_type = m_filename.contains(sfo_path) ? sfo_path : theme_path;
            m_filename.erase(m_filename.find(content_type));
            vector_utils::push_if_not_exists(content_path, m_filename);
        }
    }

    return content_path;
}

static bool archive_content_is_patch(const ZipPtr &zip, const std::string &content_path) {
    vfs::FileBuffer buffer;
    if (!mz_zip_reader_extract_file_to_callback(zip.get(), (content_path + "sce_sys/param.sfo").c_str(), &write_to_buffer, &buffer, 0))
        return false;
    sfo::SfoAppInfo info;
    return sfo::get_param_info(info, buffer, 0) && info.app_category.contains("gp");
}

static bool archive_holds_only_patches(const fs::path &archive_path) {
    FILE *fp = FOPEN(archive_path.c_str(), "rb");
    if (!fp)
        return false;
    bool only_patches = false;
    {
        const ZipPtr zip(new mz_zip_archive, delete_zip);
        std::memset(zip.get(), 0, sizeof(*zip));
        if (mz_zip_reader_init_cfile(zip.get(), fp, 0, 0)) {
            const auto contents = get_archive_contents_path(zip);
            only_patches = !contents.empty() && std::all_of(contents.begin(), contents.end(), [&](const std::string &content) { return archive_content_is_patch(zip, content); });
        }
    }
    fclose(fp);
    return only_patches;
}

std::vector<size_t> archive_install_order(const std::vector<fs::path> &archives) {
    std::vector<bool> only_patches(archives.size());
    for (size_t i = 0; i < archives.size(); i++)
        only_patches[i] = archive_holds_only_patches(archives[i]);
    std::vector<size_t> order(archives.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_partition(order.begin(), order.end(), [&](size_t index) { return !only_patches[index]; });
    return order;
}

std::vector<ContentInfo> install_archive(EmuEnvState &emuenv, const fs::path &archive_path, const std::function<void(ArchiveContents)> &progress_callback, const ReinstallCallback &reinstall_callback, std::string *failure) {
    const std::string archive_name = fs_utils::path_to_utf8(archive_path.filename());
    const auto fail = [&](std::string reason) {
        LOG_ERROR("Archive install failed: {}", reason);
        if (failure)
            *failure = std::move(reason);
        return std::vector<ContentInfo>{};
    };

    FILE *vpk_fp = FOPEN(archive_path.c_str(), "rb");
    if (!vpk_fp) {
        const int open_errno = errno;
        LOG_CRITICAL("Failed to load archive file in path: {}", fs_utils::path_to_utf8(archive_path));
        return fail(fmt::format("Could not open {}{}.", archive_name, errno_suffix(open_errno)));
    }

    const ZipPtr zip(new mz_zip_archive, delete_zip);
    std::memset(zip.get(), 0, sizeof(*zip));

    if (!mz_zip_reader_init_cfile(zip.get(), vpk_fp, 0, 0)) {
        const mz_zip_error error = mz_zip_peek_last_error(zip.get());
        LOG_CRITICAL("miniz error reading archive: {}", miniz_get_error(zip));
        fclose(vpk_fp);
        return fail(fmt::format("{} is not a readable zip archive ({}). It may be incomplete or damaged: download it again.", archive_name, mz_zip_get_error_string(error)));
    }

    const mz_uint archive_num_files = mz_zip_reader_get_num_files(zip.get());
    bool vitamin = false;
    auto content_path = get_archive_contents_path(zip, &vitamin);
    LOG_INFO("Archive {}: {} file(s), {} content(s) found", archive_name, archive_num_files, content_path.size());
    if (content_path.empty()) {
        for (mz_uint i = 0; i < std::min<mz_uint>(archive_num_files, 8); i++) {
            mz_zip_archive_file_stat file_stat;
            if (mz_zip_reader_file_stat(zip.get(), i, &file_stat))
                LOG_ERROR("No installable content found; archive entry {}: '{}'", i, file_stat.m_filename);
        }
        fclose(vpk_fp);
        return fail(vitamin ? fmt::format("{} is a Vitamin dump, which cannot be installed. Use a NoNpDrm dump instead.", archive_name)
                            : fmt::format("No PS Vita game, update, DLC or theme was found in {} (nothing in it has a sce_sys/param.sfo or a theme.xml).", archive_name));
    }

    std::stable_partition(content_path.begin(), content_path.end(), [&](const std::string &path) { return !archive_content_is_patch(zip, path); });

    const auto count = static_cast<float>(content_path.size());
    float current = 0.f;
    const auto update_progress = [&]() {
        if (progress_callback)
            progress_callback({ count, current, {} });
    };
    update_progress();

    std::vector<ContentInfo> content_installed{};
    for (auto &path : content_path) {
        current++;
        update_progress();
        std::string content_failure;
        bool state = false;
        try {
            state = install_archive_content(emuenv, zip, path, progress_callback, reinstall_callback, content_failure);
        } catch (const std::exception &e) {
            // a file call that throws (a full storage, a refused folder) must not take the app down; the content's folder went on the way out
            LOG_ERROR("Install of archive content '{}' stopped: {}", path, e.what());
            const std::optional<uint64_t> free_now = available_storage(emuenv.vita_fs_path);
            content_failure = free_now && *free_now < INSTALL_STORAGE_FLOOR ? not_enough_storage_message(emuenv.app_info.app_title, InstallStorage{ emuenv.vita_fs_path })
                                                                            : fmt::format("{}: the install stopped with an error ({}).", emuenv.app_info.app_title, e.what());
        }
        // Can't use emplace_back due to Clang 15 for macos
        content_installed.push_back({ emuenv.app_info.app_title, emuenv.app_info.app_title_id, emuenv.app_info.app_category, emuenv.app_info.app_content_id, path, state, content_failure });
    }

    fclose(vpk_fp);
    return content_installed;
}

static std::vector<fs::path> get_contents_path(const fs::path &path) {
    std::vector<fs::path> contents_path;

    for (const auto &p : fs::recursive_directory_iterator(path)) {
        auto filename = p.path().filename();
        const auto is_content = (filename == "param.sfo") || (filename == "theme.xml");
        if (is_content) {
            auto parent_path = p.path().parent_path();
            const auto content_path = (filename == "param.sfo") ? parent_path.parent_path() : parent_path;
            vector_utils::push_if_not_exists(contents_path, content_path);
        }
    }

    return contents_path;
}

static bool install_content(EmuEnvState &emuenv, const fs::path &content_path) {
    const auto sfo_path{ content_path / "sce_sys/param.sfo" };
    const auto theme_path{ content_path / "theme.xml" };
    vfs::FileBuffer buffer;

    const auto is_theme = fs::exists(theme_path);
    auto dst_path{ emuenv.vita_fs_path / "ux0" };
    if (fs_utils::read_data(sfo_path, buffer)) {
        if (!sfo::get_param_info(emuenv.app_info, buffer, emuenv.cfg.sys_lang)) {
            LOG_ERROR("Rejecting content at {}: param.sfo failed to parse", content_path);
            return false;
        }
        if (!set_content_path(emuenv, is_theme, dst_path))
            return false;

        if (exists(dst_path))
            fs::remove_all(dst_path);

    } else if (fs_utils::read_data(theme_path, buffer)) {
        set_theme_name(emuenv, buffer, fs_utils::path_to_utf8(content_path.filename()));
        dst_path /= fs::path("theme") / emuenv.app_info.app_title_id;
    } else {
        LOG_ERROR("Param.sfo file is missing in path", sfo_path);
        return false;
    }

    if (!fs_utils::copy_directory_contents(content_path, dst_path)) {
        LOG_ERROR("Failed to copy directory to: {}", dst_path);
        return false;
    }

    if (fs::exists(dst_path / "sce_sys/package/") && !is_nonpdrm(emuenv, dst_path))
        return false;

    if (!copy_path(dst_path, emuenv.vita_fs_path, emuenv.app_info.app_title_id, emuenv.app_info.app_category))
        return false;

    LOG_INFO("{} [{}] installed successfully!", emuenv.app_info.app_title, emuenv.app_info.app_title_id);

    return true;
}

uint32_t install_contents(EmuEnvState &emuenv, const fs::path &path) {
    const auto src_path = get_contents_path(path);

    LOG_WARN_IF(src_path.empty(), "No found any content compatible on this path: {}", path);

    uint32_t installed = 0;
    for (const auto &src : src_path) {
        if (install_content(emuenv, src))
            ++installed;
    }

    if (installed) {
        LOG_INFO("Successfully installed {} content!", installed);
    }

    return installed;
}

static void do_patches(MemState &mem, const Patches &patches, const SceKernelModuleInfo &sceKernelModuleInfo) {
    for (const auto &patch : patches) {
        if (patch.seg < MODULE_INFO_NUM_SEGMENTS) {
            auto &seg = sceKernelModuleInfo.segments[patch.seg];
            auto seg_ptr = seg.vaddr.cast<uint8_t>();
            if (seg_ptr) {
                LOG_INFO("Patching segment {} at offset 0x{:X} with {} values", patch.seg, patch.offset, patch.values.size());
                if (patch.offset + patch.values.size() <= seg.memsz) {
                    memcpy(seg_ptr.get(mem) + patch.offset, patch.values.data(), patch.values.size());
                } else {
                    LOG_ERROR("Patch out of bounds for segment {} at offset 0x{:X}", patch.seg, patch.offset);
                }
            }
        }
    }
}

// Registers the modules a `$B2` code can pick from along with the cheat file of the title.
static void load_cheats(EmuEnvState &emuenv, const SceKernelModuleInfo &module_info) {
    cheat::unload(emuenv.cheat);

    const cheat::JitInvalidate invalidate_jit = [&emuenv](uint32_t address, size_t size) {
        emuenv.kernel.invalidate_jit_cache(address, size);
    };
    cheat::set_enabled(emuenv.cheat, emuenv.cfg.enable_cheats, emuenv.mem, invalidate_jit);

    // A `$B2` code with module index 0 refers to the main executable.
    CheatModule main_module;
    main_module.name = std::string(module_info.module_name, strnlen(module_info.module_name, sizeof(module_info.module_name)));
    static_assert(main_module.segments.size() == MODULE_INFO_NUM_SEGMENTS);
    for (size_t i = 0; i < main_module.segments.size(); i++) {
        main_module.segments[i].address = module_info.segments[i].vaddr.address();
        main_module.segments[i].size = module_info.segments[i].memsz;
    }
    cheat::add_module(emuenv.cheat, main_module);

    if (cheat::load(emuenv.cheat, emuenv.cheat_path, emuenv.io.title_id)) {
        LOG_INFO("{} cheats are turned on for {}", cheat::enabled_cheat_count(emuenv.cheat), emuenv.io.title_id);
    }
}

static ExitCode load_app_impl(SceUID &main_module_id, EmuEnvState &emuenv, const AppLaunchRequest &launch_request) {
    const auto call_import = [&emuenv](CPUState &cpu, uint32_t nid, SceUID thread_id) {
        ::call_import(emuenv, cpu, nid, thread_id);
    };
    emuenv.kernel.process_exit_callback = [&emuenv](int res, std::optional<AppLaunchRequest> relaunch) {
        emuenv.post_app_launch_request(relaunch.value_or(AppLaunchRequest{ .reason = AppLaunchReason::ProcessExit }));
    };
    emuenv.kernel.accurate_thread_scheduling = emuenv.cfg.current_config.accurate_thread_scheduling;
    // preempt-on-wake goes with accurate thread scheduling on every platform
    emuenv.kernel.preempt_on_wake = emuenv.cfg.current_config.accurate_thread_scheduling;
    emuenv.kernel.preempt_on_wake_us = emuenv.cfg.current_config.preempt_on_wake_us;
    LOG_INFO("CONFIG (applied): memory_mapping={} accurate_thread_scheduling={} preempt_on_wake={} high_accuracy={} res_multiplier={} guest_cores={} disable_surface_sync={} file_loading_delay={}",
        emuenv.cfg.current_config.memory_mapping, emuenv.cfg.current_config.accurate_thread_scheduling,
        emuenv.kernel.preempt_on_wake,
        emuenv.cfg.current_config.high_accuracy, emuenv.cfg.current_config.resolution_multiplier, emuenv.cfg.current_config.guest_cores,
        emuenv.cfg.current_config.disable_surface_sync, emuenv.cfg.current_config.file_loading_delay);
    guest_sched_set_cores(emuenv.cfg.current_config.guest_cores);
    if (emuenv.kernel.accurate_thread_scheduling)
        LOG_INFO("Accurate thread scheduling enabled: default-affinity guest threads run one at a time, by priority");
    if (emuenv.kernel.preempt_on_wake)
        LOG_INFO("Preempt-on-wake enabled ({}us window): a thread that wakes a higher-priority thread waits for it only when the woken thread has no free core to run on", emuenv.kernel.preempt_on_wake_us);
    static uint32_t game_boots = 0;
    game_boots++;
    core_lock_begin_boot(game_boots);
    guest_assert_begin_boot();

    if (!emuenv.kernel.init(emuenv.mem, call_import, emuenv.cfg.current_config.cpu_opt)) {
        LOG_WARN("Failed to init kernel!");
        return KernelInitFailed;
    }

    if (emuenv.cfg.archive_log) {
        const fs::path log_directory{ emuenv.log_path / "logs" };
        fs::create_directory(log_directory);
        const auto log_path{ log_directory / fs_utils::utf8_to_path(emuenv.io.title_id + " - [" + string_utils::remove_special_chars(emuenv.current_app_title) + "].log") };
        if (logging::add_sink(log_path) != Success)
            return InitConfigFailed;
        logging::set_level(static_cast<spdlog::level::level_enum>(emuenv.cfg.log_level));
    }

    LOG_INFO("CPU Optimisation state: {}", emuenv.cfg.current_config.cpu_opt);
    LOG_INFO("ngs state: {}", emuenv.cfg.current_config.ngs_enable);
    LOG_INFO("Resolution multiplier: {} (global setting {})", emuenv.cfg.current_config.resolution_multiplier, emuenv.cfg.resolution_multiplier);

    if (emuenv.ctrl.controllers_num) {
        LOG_INFO("{} Controllers Connected", emuenv.ctrl.controllers_num);
        for (auto controller_it = emuenv.ctrl.controllers.begin(); controller_it != emuenv.ctrl.controllers.end(); ++controller_it) {
            LOG_INFO("Controller {}: {}", controller_it->second.port, controller_it->second.name);
        }
        if (emuenv.ctrl.has_motion_support)
            LOG_INFO("Controller has motion support");
    }
    constexpr std::array modules_mode_names{ "Automatic", "Auto & Manual", "Manual" };
    LOG_INFO("modules mode: {}", modules_mode_names.at(emuenv.cfg.current_config.modules_mode));
    if ((emuenv.cfg.current_config.modules_mode != ModulesMode::AUTOMATIC) && !emuenv.cfg.current_config.lle_modules.empty()) {
        std::string modules;
        for (const auto &mod : emuenv.cfg.current_config.lle_modules) {
            modules += mod + ",";
        }
        modules.pop_back();
        LOG_INFO("lle-modules: {}", modules);
    }

    LOG_INFO("Title: {}", emuenv.current_app_title);
    LOG_INFO("Serial: {}", emuenv.io.title_id);
    const TitleFileLoadingDelay title_delay = find_title_file_loading_delay(emuenv.io.title_id);
    emuenv.io.title_file_loading_delay = title_delay.delay;
    if (title_delay.delay > 0) {
        if (emuenv.cfg.current_config.file_loading_delay > 0)
            LOG_INFO("File loading delay: {} ms from settings; the title table's {} ms for {} is not used", emuenv.cfg.current_config.file_loading_delay, title_delay.delay, title_delay.game);
        else
            LOG_INFO("File loading delay: {} ms for {} from the title table (the setting is 0)", title_delay.delay, title_delay.game);
    }
    LOG_INFO("Version: {}", emuenv.app_info.app_version);
    LOG_INFO("Category: {}", emuenv.app_info.app_category);

    init_device_paths(emuenv.io);
    init_savedata_app_path(emuenv.io, emuenv.vita_fs_path);

    // Load param.sfo
    vfs::FileBuffer param_sfo;
    if (vfs::read_app_file(param_sfo, emuenv.vita_fs_path, emuenv.io.app_path, "sce_sys/param.sfo"))
        sfo::load(emuenv.sfo_handle, param_sfo);

    init_exported_vars(emuenv);

    // Load main executable
    if (!launch_request.self_path.empty()) {
        emuenv.self_path = launch_request.self_path;
    } else {
        emuenv.self_path = !emuenv.cfg.self_path.empty() ? emuenv.cfg.self_path : EBOOT_PATH;
    }

    main_module_id = load_module(emuenv, "app0:" + emuenv.self_path);

    if (main_module_id >= 0) {
        const auto module = emuenv.kernel.loaded_modules[main_module_id];
        LOG_INFO("Main executable {} ({}) loaded", module->info.module_name, emuenv.self_path);
        const Patches patches = get_patches(emuenv.patch_path, emuenv.io.title_id, "app0:" + emuenv.self_path);
        if (!patches.empty())
            do_patches(emuenv.mem, patches, module->info);
        load_cheats(emuenv, module->info);
    } else
        return FileNotFound;
    // Set self name from self path, can contain folder, get file name only
    emuenv.self_name = fs_utils::path_to_utf8(fs::path(emuenv.self_path).filename());

    // get list of preload modules
    SceUInt32 process_preload_disabled = 0;
    auto process_param = emuenv.kernel.process_param.get(emuenv.mem);
    if (process_param) {
        auto preload_disabled_ptr = Ptr<SceUInt32>(process_param->process_preload_disabled);
        if (preload_disabled_ptr) {
            process_preload_disabled = *preload_disabled_ptr.get(emuenv.mem);
        }
    }
    const auto module_app_path{ emuenv.vita_fs_path / "ux0/app" / emuenv.io.app_path / "sce_module" };

    std::vector<std::string> lib_load_list = {};
    // todo: check if module is imported
    auto add_preload_module = [&](uint32_t code, SceSysmoduleModuleId module_id, const std::string &name, bool load_from_app) {
        if ((process_preload_disabled & code) == 0) {
            if (is_lle_module(name, emuenv)) {
                const auto module_name_file = fmt::format("{}.suprx", name);
                if (load_from_app && fs::exists(module_app_path / module_name_file))
                    lib_load_list.emplace_back(fmt::format("app0:sce_module/{}", module_name_file));
                else if (fs::exists(emuenv.vita_fs_path / "vs0/sys/external" / module_name_file))
                    lib_load_list.emplace_back(fmt::format("vs0:sys/external/{}", module_name_file));
            }

            if (module_id != SCE_SYSMODULE_INVALID)
                emuenv.kernel.loaded_sysmodules[module_id] = {};
        }
    };
    lib_load_list.emplace_back("os0:kd/bootimage.skprx");
    lib_load_list.emplace_back("os0:kd/sysmodule.skprx");
    add_preload_module(0x00010000, SCE_SYSMODULE_INVALID, "libc", true);
    add_preload_module(0x00020000, SCE_SYSMODULE_DBG, "libdbg", false);
    add_preload_module(0x00080000, SCE_SYSMODULE_INVALID, "libshellsvc", false);
    add_preload_module(0x00100000, SCE_SYSMODULE_INVALID, "libcdlg", false);
    add_preload_module(0x00200000, SCE_SYSMODULE_FIOS2, "libfios2", true);
    add_preload_module(0x00400000, SCE_SYSMODULE_APPUTIL, "apputil", false);
    add_preload_module(0x00800000, SCE_SYSMODULE_INVALID, "libSceFt2", false);
    add_preload_module(0x01000000, SCE_SYSMODULE_INVALID, "libpvf", false);
    add_preload_module(0x02000000, SCE_SYSMODULE_PERF, "libperf", false); // if DEVELOPMENT_MODE dipsw is set

    for (const auto &module_path : lib_load_list) {
        auto res = load_module(emuenv, module_path);
        LOG_ERROR_IF(res < 0, "Failed to load preloaded module: {}. Ignoring this error.", module_path);
    }

    // Load taiHEN plugins configured for this title
    load_taihen_plugins_for_title(emuenv, emuenv.io.title_id);

    return Success;
}

void toggle_texture_replacement(EmuEnvState &emuenv) {
    emuenv.cfg.current_config.import_textures = !emuenv.cfg.current_config.import_textures;
    emuenv.renderer->get_texture_cache()->set_replacement_state(emuenv.cfg.current_config.import_textures, emuenv.cfg.current_config.export_textures, emuenv.cfg.current_config.export_as_png);
}

static std::vector<uint32_t> get_current_app_frame(EmuEnvState &emuenv, uint32_t &width, uint32_t &height) {
    // Dump the current frame from the emulator display
    std::vector<uint32_t> frame = emuenv.renderer->dump_frame_on_render_thread(emuenv.display, width, height);
    if (frame.empty() || (frame.size() != (width * height))) {
        return {};
    }

    // Force alpha channel to 255 (fully opaque) for every pixel
    for (uint32_t &pixel : frame) {
        pixel |= 0xFF000000;
    }

    return frame;
}

void take_screenshot(EmuEnvState &emuenv) {
    if (emuenv.cfg.screenshot_format == None)
        return;

    if (emuenv.io.title_id.empty()) {
        LOG_ERROR("Trying to take a screenshot while not ingame");
        return;
    }

    uint32_t width, height;
    auto frame = get_current_app_frame(emuenv, width, height);
    if (frame.empty()) {
        LOG_ERROR("Failed to take screenshot");
        return;
    }

    const fs::path save_folder = emuenv.shared_path / "screenshots" / fmt::format("{}", string_utils::remove_special_chars(emuenv.current_app_title));
    fs::create_directories(save_folder);

    auto t = std::time(nullptr);
    struct tm localtime;
#ifdef _WIN32
    localtime_s(&localtime, &t);
#else
    localtime_r(&t, &localtime);
#endif

    const auto img_format = emuenv.cfg.screenshot_format == JPEG ? ".jpg" : ".png";
    const fs::path save_file = save_folder / fmt::format("{}_{:%Y-%m-%d-%H%M%OS}{}", string_utils::remove_special_chars(emuenv.current_app_title), localtime, img_format);
    constexpr int quality = 85; // google recommended value
    if (emuenv.cfg.screenshot_format == JPEG) {
        if (stbi_write_jpg(fs_utils::path_to_utf8(save_file).c_str(), width, height, 4, frame.data(), quality) == 1)
            LOG_INFO("Successfully saved screenshot to {}", save_file);
        else
            LOG_INFO("Failed to save screenshot");
    } else {
        if (stbi_write_png(fs_utils::path_to_utf8(save_file).c_str(), width, height, 4, frame.data(), width * 4) == 1)
            LOG_INFO("Successfully saved screenshot to {}", save_file);
        else
            LOG_INFO("Failed to save screenshot");
    }
}

ExitCode load_app(int32_t &main_module_id, EmuEnvState &emuenv) {
    return load_app(main_module_id, emuenv, AppLaunchRequest{
                                                .app_path = emuenv.io.app_path,
                                            });
}

ExitCode load_app(int32_t &main_module_id, EmuEnvState &emuenv, const AppLaunchRequest &launch_request) {
    if (load_app_impl(main_module_id, emuenv, launch_request) != Success) {
        std::string message = fmt::format(fmt::runtime(lang::get(lang::str::load_app_failed_msg)), emuenv.vita_fs_path / "ux0/app" / emuenv.io.app_path / emuenv.self_path);
        LOG_ERROR(message);
        return ModuleLoadFailed;
    }

    // Breakpoint instructions only halt a thread when someone can resume it
    set_breakpoints_halt(emuenv.cfg.gdbstub);
    if (emuenv.cfg.gdbstub) {
        emuenv.kernel.debugger.wait_for_debugger = true;
        server_open(emuenv);
    }

#if USE_DISCORD
    if (emuenv.cfg.discord_rich_presence)
        discordrpc::update_presence(emuenv.io.title_id, emuenv.current_app_title);
#endif

    return Success;
}

static std::vector<std::string> split(const std::string &input, const std::string &regex) {
    std::regex re(regex);
    std::sregex_token_iterator
        first{ input.begin(), input.end(), re, -1 },
        last;
    return { first, last };
}

ExitCode run_app(EmuEnvState &emuenv, int32_t main_module_id) {
    return run_app(emuenv, main_module_id, AppLaunchRequest{
                                               .app_path = emuenv.io.app_path,
                                           });
}

ExitCode run_app(EmuEnvState &emuenv, int32_t main_module_id, const AppLaunchRequest &launch_request) {
    auto entry_point = emuenv.kernel.loaded_modules[main_module_id]->info.start_entry;
    auto process_param = emuenv.kernel.process_param.get(emuenv.mem);

    SceInt32 priority = SCE_KERNEL_DEFAULT_PRIORITY_USER;
    SceInt32 stack_size = SCE_KERNEL_STACK_SIZE_USER_MAIN;
    SceInt32 affinity = SCE_KERNEL_THREAD_CPU_AFFINITY_MASK_DEFAULT;
    if (process_param) {
        auto priority_ptr = Ptr<int32_t>(process_param->main_thread_priority);
        if (priority_ptr) {
            priority = *priority_ptr.get(emuenv.mem);
        }

        auto stack_size_ptr = Ptr<int32_t>(process_param->main_thread_stacksize);
        if (stack_size_ptr) {
            stack_size = *stack_size_ptr.get(emuenv.mem);
        }

        auto affinity_ptr = Ptr<SceInt32>(process_param->main_thread_cpu_affinity_mask);
        if (affinity_ptr) {
            affinity = *affinity_ptr.get(emuenv.mem);
        }
    }
    const ThreadStatePtr main_thread = emuenv.kernel.create_thread(emuenv.mem, emuenv.io.title_id.c_str(), entry_point, priority, affinity, stack_size, nullptr);
    if (!main_thread) {
        LOG_ERROR("Failed to init main thread.");
        return InitThreadFailed;
    }
    emuenv.main_thread_id = main_thread->id;

    // Run `module_start` export (entry point) of loaded libraries
    for (auto &[_, module] : emuenv.kernel.loaded_modules) {
        if (module->info.modid != main_module_id)
            start_module(emuenv, module->info);
    }

    SceKernelThreadOptParam param{ 0, 0 };
    std::vector<std::string> cfg_args;
    const auto *args = &launch_request.argv;
    if (args->empty() && !emuenv.cfg.app_args.empty()) {
        cfg_args = split(emuenv.cfg.app_args, ",\\s+");
        args = &cfg_args;
    }
    if (!args->empty()) {
        // why is this flipped
        std::vector<uint8_t> buf;
        for (const auto &arg : *args)
            buf.insert(buf.end(), arg.c_str(), arg.c_str() + arg.size() + 1);
        auto arr = Ptr<uint8_t>(alloc(emuenv.mem, static_cast<uint32_t>(buf.size()), "arg"));
        memcpy(arr.get(emuenv.mem), buf.data(), buf.size());
        param.size = static_cast<SceSize>(buf.size());
        param.attr = arr.address();
    }
    if (main_thread->start(param.size, Ptr<void>(param.attr), true) < 0) {
        LOG_ERROR("Failed to run main thread.");
        return RunThreadFailed;
    }

    start_sync_thread(emuenv);

    return Success;
}
