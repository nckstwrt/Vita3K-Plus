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

/**
 * @file pkg.cpp
 * @brief PlayStation Vita software package (`.pkg`) handling
 */

#include <F00DKeyEncryptorFactory.h>
#include <PsvPfsParserConfig.h>
#include <Utils.h>
#include <openssl/evp.h>
#include <rif2zrif.h>

#include <io/functions.h>

#include <config/state.h>
#include <emuenv/state.h>

#include <packages/functions.h>
#include <packages/license.h>
#include <packages/pkg.h>
#include <packages/sce_types.h>
#include <packages/sfo.h>

#include <util/bytes.h>
#include <util/log.h>

#include <algorithm>
#include <cerrno>
#include <iostream>
#include <sstream>
#include <system_error>

// Credits to mmozeiko https://github.com/mmozeiko/pkg2zip

static void ctr_init(uint8_t *counter, uint8_t *iv, uint64_t n) {
    for (int i = 15; i >= 0; i--) {
        n = n + iv[i];
        counter[i] = (uint8_t)n;
        n >>= 8;
    }
}

static int execute(std::string &zrif, fs::path &title_src, fs::path &title_dst, F00DEncryptorTypes type, std::string &f00d_arg) {
    std::string title_src_str = title_src.string();
    std::string title_dst_str = title_dst.string();
    return execute(zrif, title_src_str, title_dst_str, type, f00d_arg);
}

std::optional<uint64_t> available_storage(const fs::path &path) {
    boost::system::error_code ec;
    fs::path probe = path;
    while (!probe.empty() && !fs::exists(probe, ec))
        probe = probe.parent_path();
    if (probe.empty())
        return std::nullopt;
    const fs::space_info info = fs::space(probe, ec);
    if (ec || info.capacity == 0 || info.available > info.capacity)
        return std::nullopt;
    return static_cast<uint64_t>(info.available);
}

std::string format_storage_size(const uint64_t bytes) {
    if (bytes >= 1'000'000'000ull)
        return fmt::format("{:.1f} GB", static_cast<double>(bytes) / 1e9);
    return fmt::format("{} MB", (bytes + 500'000) / 1'000'000);
}

std::string not_enough_storage_message(const std::string &title, const InstallStorage &storage) {
    std::string message = fmt::format("Not enough free storage to install {}.", title);
    if (storage.unpacked != 0) {
        if (storage.decrypts)
            message += fmt::format(" It needs about {} free while installing: {} for the unpacked files, then about {} more while they are decrypted into a second copy (the first copy is removed afterwards).",
                format_storage_size(storage.unpacked * 2), format_storage_size(storage.unpacked), format_storage_size(storage.unpacked));
        else
            message += fmt::format(" It needs about {} free for its unpacked files.", format_storage_size(storage.unpacked));
    }
    if (storage.free_at_start)
        message += fmt::format(" About {} was free in {} when the install started.", format_storage_size(*storage.free_at_start), fs_utils::path_to_utf8(storage.folder));
    return message + " Free up space and install it again.";
}

int storage_errno(const boost::system::error_code &error) {
    if (!error)
        return 0;
    if (error == boost::system::errc::no_space_on_device)
        return ENOSPC;
    const boost::system::error_condition condition = error.default_error_condition();
    return condition.category() == boost::system::generic_category() ? condition.value() : 0;
}

bool storage_ran_out(const int write_errno, const fs::path &where, const uint64_t still_needed) {
    if (write_errno == ENOSPC)
        return true;
#ifdef EDQUOT
    if (write_errno == EDQUOT)
        return true;
#endif
    const std::optional<uint64_t> available = available_storage(where);
    return available && (*available < INSTALL_STORAGE_FLOOR || *available < still_needed);
}

std::string errno_suffix(const int error) {
    return error ? fmt::format(" ({})", std::generic_category().message(error)) : std::string();
}

void remove_failed_install(const fs::path &folder) {
    boost::system::error_code ec;
    if (folder.empty() || !fs::exists(folder, ec))
        return;
    const auto removed = fs::remove_all(folder, ec);
    if (ec)
        LOG_ERROR("Could not remove the unfinished install at {}: {}", folder, ec.message());
    else
        LOG_INFO("Removed the unfinished install at {} ({} entries)", folder, removed);
}

// bytes in the regular files under folder
static uint64_t folder_bytes(const fs::path &folder) {
    uint64_t total = 0;
    boost::system::error_code ec;
    for (fs::recursive_directory_iterator entry(folder, ec), end; !ec && entry != end; entry.increment(ec)) {
        boost::system::error_code file_ec;
        if (fs::is_regular_file(entry->path(), file_ec)) {
            const auto size = fs::file_size(entry->path(), file_ec);
            if (!file_ec)
                total += size;
        }
    }
    return total;
}

static bool decrypt_title_copy(EmuEnvState &emuenv, std::string &zrif, fs::path &src, fs::path &dst, const bool keystone_optional, std::string *failure) {
    const uint64_t title_bytes = folder_bytes(src);
    const std::optional<uint64_t> free_before = available_storage(src);
    LOG_INFO("Decrypting {} ({} in its files, {} free) into a second copy at {}", src, format_storage_size(title_bytes),
        free_before ? format_storage_size(*free_before) : std::string("unknown"), dst);

    std::ostringstream parser_output;
    int result = -1;
    std::string thrown;
    {
        std::streambuf *const console = std::cout.rdbuf(parser_output.rdbuf());
        try {
            F00DEncryptorTypes f00d_enc_type = F00DEncryptorTypes::native;
            std::string f00d_arg;
            result = execute(zrif, src, dst, f00d_enc_type, f00d_arg);
        } catch (const std::exception &e) {
            thrown = e.what();
        }
        std::cout.rdbuf(console);
    }
    const std::optional<uint64_t> free_after = available_storage(src);
    const bool short_of_room = free_before && *free_before < title_bytes;
    const bool storage_full = free_after && *free_after < INSTALL_STORAGE_FLOOR;
    boost::system::error_code ec;
    bool decrypted = thrown.empty() && (result >= 0 || keystone_optional) && fs::is_directory(dst, ec);
    if (decrypted && storage_full && short_of_room) {
        LOG_ERROR("Decryption reported success but left the storage full ({} free, the title is {}): the parser does not check its writes, so the copy is incomplete",
            format_storage_size(*free_after), format_storage_size(title_bytes));
        decrypted = false;
    }
    if (decrypted)
        return true;

    const std::string output = parser_output.str();
    std::vector<std::string_view> lines;
    for (size_t begin = 0; begin < output.size();) {
        const size_t end = std::min(output.find('\n', begin), output.size());
        if (end > begin)
            lines.emplace_back(output.data() + begin, end - begin);
        begin = end + 1;
    }
    for (size_t i = lines.size() > 30 ? lines.size() - 30 : 0; i < lines.size(); i++)
        LOG_ERROR("Decryption output: {}", lines[i]);
    if (!thrown.empty())
        LOG_ERROR("Decryption stopped with an exception: {}", thrown);
    const bool copy_started = fs::exists(dst, ec);
    LOG_ERROR("Decrypting {} failed (parser result {}, second copy {}, {} free before, {} after, the title is {})", src, result, copy_started ? "started" : "not started",
        free_before ? format_storage_size(*free_before) : std::string("unknown"), free_after ? format_storage_size(*free_after) : std::string("unknown"),
        format_storage_size(title_bytes));

    if (failure) {
        if (storage_full || (short_of_room && copy_started)) {
            InstallStorage storage{ emuenv.vita_fs_path, title_bytes, true };
            if (free_before)
                storage.free_at_start = *free_before + title_bytes; // this install wrote the unpacked files
            *failure = not_enough_storage_message(emuenv.app_info.app_title, storage);
        } else {
            const std::string last = !thrown.empty() ? thrown : lines.empty() ? std::string()
                                                                              : std::string(lines.back());
            *failure = fmt::format("Decrypting {} failed{}. Its licence (work.bin or zRIF) may not belong to this game, or the game files are damaged.",
                emuenv.app_info.app_title, last.empty() ? std::string() : fmt::format(" ({})", last));
        }
    }
    return false;
}

bool decrypt_install_nonpdrm(EmuEnvState &emuenv, const fs::path &drmlicpath, const fs::path &title_path, std::string *failure) {
    fs::path title_id_src = title_path;
    fs::path title_id_dst = fs_utils::path_concat(title_path, "_dec");
    fs::ifstream binfile(drmlicpath, std::ios::in | std::ios::binary | std::ios::ate);
    std::string zRIF = rif2zrif(binfile);

    const bool is_theme = title_path.parent_path().filename() == "theme";
    boost::system::error_code ec;
    if (!decrypt_title_copy(emuenv, zRIF, title_id_src, title_id_dst, is_theme, failure)) {
        fs::remove_all(title_id_dst, ec);
        return false;
    }

    if (!emuenv.app_info.app_category.contains("gp"))
        copy_license(emuenv, drmlicpath);

    fs::remove_all(title_id_src, ec);
    if (!ec)
        fs::rename(title_id_dst, title_id_src, ec);
    if (ec) {
        LOG_ERROR("Could not put the decrypted copy of {} in place: {}", title_path, ec.message());
        if (failure)
            *failure = fmt::format("{}: the decrypted files could not be moved into place ({}).", emuenv.app_info.app_title, ec.message());
        fs::remove_all(title_id_dst, ec);
        return false;
    }

    return true;
}

static bool is_safe_entry_name(std::string_view name) {
    if (name.starts_with('/') || name.starts_with('\\') || name.find(':') != std::string_view::npos)
        return false;
    while (!name.empty()) {
        const size_t separator = name.find_first_of("/\\");
        if (name.substr(0, separator) == "..")
            return false;
        if (separator == std::string_view::npos)
            break;
        name.remove_prefix(separator + 1);
    }
    return true;
}

static bool install_pkg_impl(const fs::path &pkg_path, EmuEnvState &emuenv, std::string &p_zRIF, const std::function<void(float)> &progress_callback, std::string *failure, FailedInstallCleanup &cleanup) {
    const auto fail = [&](std::string reason) {
        LOG_ERROR("Package install failed: {}", reason);
        if (failure)
            *failure = std::move(reason);
        return false;
    };
    const std::string pkg_name = fs_utils::path_to_utf8(pkg_path.filename());

    FILE *infile = FOPEN(pkg_path.c_str(), "rb");
    if (!infile) {
        const int open_errno = errno;
        LOG_CRITICAL("Failed to load pkg file in path: {}", fs_utils::path_to_utf8(pkg_path));
        return fail(fmt::format("Could not open {}{}.", pkg_name, errno_suffix(open_errno)));
    }

    fseek(infile, 0, SEEK_END);
    const uint64_t pkg_size = ftell(infile);

    PkgHeader pkg_header;
    PkgExtHeader ext_header;
    fseek(infile, 0, SEEK_SET);
    fread(reinterpret_cast<void *>(&pkg_header), sizeof(PkgHeader), 1, infile);
    fseek(infile, sizeof(PkgHeader), SEEK_SET);
    fread(reinterpret_cast<char *>(&ext_header), sizeof(PkgExtHeader), 1, infile);

    progress_callback(0);

    if (byte_swap(pkg_header.magic) != 0x7F504b47 || byte_swap(ext_header.magic) != 0x7F657874) {
        LOG_ERROR("Not a valid pkg file!");
        fclose(infile);
        return fail(fmt::format("{} is not a PS Vita package.", pkg_name));
    }

    if (pkg_size < byte_swap(pkg_header.total_size)) {
        LOG_ERROR("The pkg file is too small");
        fclose(infile);
        return fail(fmt::format("{} is incomplete ({} of {} bytes). Download it again.", pkg_name, pkg_size, byte_swap(pkg_header.total_size)));
    }

    if (pkg_size < byte_swap(pkg_header.data_offset) + byte_swap(pkg_header.file_count) * 32) {
        LOG_ERROR("The pkg file is too small");
        fclose(infile);
        return fail(fmt::format("{} is incomplete or damaged. Download it again.", pkg_name));
    }

    uint32_t info_offset = byte_swap(pkg_header.info_offset);
    uint32_t content_type = 0;
    uint32_t sfo_offset = 0;
    uint32_t sfo_size = 0;
    uint32_t items_offset = 0;

    for (uint32_t i = 0; i < byte_swap(pkg_header.info_count); i++) {
        uint32_t block[4];
        fseek(infile, info_offset, SEEK_SET);
        fread(block, sizeof(block), 1, infile);

        auto type = byte_swap(block[0]);
        auto size = byte_swap(block[1]);

        switch (type) {
        case 2:
            content_type = byte_swap(block[2]);
            break;
        case 13:
            items_offset = byte_swap(block[2]);
            break;
        case 14:
            sfo_offset = byte_swap(block[2]);
            sfo_size = byte_swap(block[3]);
            break;
        default:
            break;
        }

        info_offset += 2 * sizeof(uint32_t) + size;
    }

    PkgType type;

    switch (content_type) {
    case 0x15:
        type = PkgType::PKG_TYPE_VITA_APP;
        break;
    case 0x16:
        type = PkgType::PKG_TYPE_VITA_DLC;
        break;
    case 0x1F:
        type = PkgType::PKG_TYPE_VITA_THEME;
        break;
    default:
        LOG_ERROR("Unsupported content type: {}", content_type);
        fclose(infile);
        return fail(fmt::format("{} holds a kind of content that cannot be installed (content type 0x{:X}).", pkg_name, content_type));
    }

    auto key_type = byte_swap(ext_header.data_type2) & 7;

    uint8_t main_key[16];
    const uint8_t *pkg_vita_key = nullptr;
    switch (key_type) {
    case 2:
        pkg_vita_key = pkg_vita_2;
        break;
    case 3:
        pkg_vita_key = pkg_vita_3;
        break;
    case 4:
        pkg_vita_key = pkg_vita_4;
        break;
    default:
        LOG_ERROR("Unknown encryption key");
        fclose(infile);
        return fail(fmt::format("{} uses an unknown encryption key (type {}).", pkg_name, key_type));
    }

    EVP_CIPHER_CTX *cipher_ctx = EVP_CIPHER_CTX_new();
    EVP_CIPHER *cipher_CTR = EVP_CIPHER_fetch(nullptr, "AES-128-CTR", nullptr);
    EVP_CIPHER *cipher_ECB = EVP_CIPHER_fetch(nullptr, "AES-128-ECB", nullptr);
    int dec_len = 0;

    auto evp_cleanup = [&]() {
        EVP_CIPHER_CTX_free(cipher_ctx);
        EVP_CIPHER_free(cipher_CTR);
        EVP_CIPHER_free(cipher_ECB);
    };

    // get the main key
    EVP_EncryptInit_ex(cipher_ctx, cipher_ECB, nullptr, pkg_vita_key, nullptr);
    EVP_CIPHER_CTX_set_padding(cipher_ctx, 0);
    EVP_EncryptUpdate(cipher_ctx, main_key, &dec_len, pkg_header.pkg_data_iv, 0x10);
    EVP_EncryptFinal_ex(cipher_ctx, main_key + dec_len, &dec_len);

    const auto abandon = [&]() {
        evp_cleanup();
        fclose(infile);
        return false;
    };
    if (sfo_size == 0 || sfo_size > pkg_size || sfo_offset > pkg_size - sfo_size) {
        LOG_ERROR("The pkg's param.sfo ({} bytes at {}) lies outside the {} byte file", sfo_size, sfo_offset, pkg_size);
        abandon();
        return fail(fmt::format("{} is damaged (its param.sfo lies outside the file). Download it again.", pkg_name));
    }
    std::vector<uint8_t> sfo_buffer(sfo_size);
    fseek(infile, sfo_offset, SEEK_SET);
    fread(sfo_buffer.data(), sfo_buffer.size(), 1, infile);
    if (!sfo::get_param_info(emuenv.app_info, sfo_buffer, emuenv.cfg.sys_lang)) {
        LOG_ERROR("The pkg's param.sfo could not be parsed");
        abandon();
        return fail(fmt::format("{} is damaged (its param.sfo could not be read). Download it again.", pkg_name));
    }
    if (type != PkgType::PKG_TYPE_VITA_THEME && !sfo::is_safe_folder_name(emuenv.app_info.app_title_id)) {
        LOG_ERROR("The pkg has an unusable title id '{}'", emuenv.app_info.app_title_id);
        abandon();
        return fail(fmt::format("{}: its title ID '{}' cannot be used as a folder name.", pkg_name, emuenv.app_info.app_title_id));
    }

    if (type == PkgType::PKG_TYPE_VITA_DLC) {
        if (emuenv.app_info.app_content_id.size() <= 20) {
            LOG_ERROR("The pkg has an unusable DLC content id '{}'", emuenv.app_info.app_content_id);
            abandon();
            return fail(fmt::format("{}: its DLC content ID '{}' cannot be used as a folder name.", pkg_name, emuenv.app_info.app_content_id));
        }
        emuenv.app_info.app_content_id = emuenv.app_info.app_content_id.substr(20);
    }
    if ((type == PkgType::PKG_TYPE_VITA_DLC || type == PkgType::PKG_TYPE_VITA_THEME) && !sfo::is_safe_folder_name(emuenv.app_info.app_content_id)) {
        LOG_ERROR("The pkg has an unusable content id '{}'", emuenv.app_info.app_content_id);
        abandon();
        return fail(fmt::format("{}: its content ID '{}' cannot be used as a folder name.", pkg_name, emuenv.app_info.app_content_id));
    }

    if (type == PkgType::PKG_TYPE_VITA_APP && strcmp(emuenv.app_info.app_category.c_str(), "gp") == 0) {
        type = PkgType::PKG_TYPE_VITA_PATCH;
    }

    if (type == PkgType::PKG_TYPE_VITA_PATCH && !fs::exists(emuenv.vita_fs_path / "ux0/app" / emuenv.app_info.app_title_id / "sce_sys/param.sfo")) {
        LOG_ERROR("Install app before patch: {} is not installed", emuenv.app_info.app_title_id);
        abandon();
        return fail(fmt::format("{} is an update: install the game itself ({}) before it.", pkg_name, emuenv.app_info.app_title_id));
    }

    auto path{ emuenv.vita_fs_path / "ux0" };

    switch (type) {
    case PkgType::PKG_TYPE_VITA_APP:
        path /= fs::path("app") / emuenv.app_info.app_title_id;
        if (fs::exists(path))
            fs::remove_all(path);
        emuenv.app_info.app_title += " (App)";
        break;
    case PkgType::PKG_TYPE_VITA_DLC:
        path /= fs::path("addcont") / emuenv.app_info.app_title_id / emuenv.app_info.app_content_id;
        emuenv.app_info.app_title += " (DLC)";
        break;
    case PkgType::PKG_TYPE_VITA_PATCH:
        path /= fs::path("patch") / emuenv.app_info.app_title_id;
        emuenv.app_info.app_title += " (Update)";
        break;
    case PkgType::PKG_TYPE_VITA_THEME:
        path /= fs::path("theme") / emuenv.app_info.app_content_id;
        emuenv.app_info.app_category = "theme";
        emuenv.app_info.app_title += " (Theme)";
        break;
    }

    const InstallStorage storage{ emuenv.vita_fs_path, byte_swap(pkg_header.data_size), true, available_storage(path) };
    LOG_INFO("{} unpacks to about {}, then is decrypted into a second copy (about {} needed while installing); {} free in {}", emuenv.app_info.app_title,
        format_storage_size(storage.unpacked), format_storage_size(storage.unpacked * 2), storage.free_at_start ? format_storage_size(*storage.free_at_start) : std::string("unknown"),
        emuenv.vita_fs_path);
    cleanup.folders = { path, fs_utils::path_concat(path, "_dec") };

    auto decrypt_aes_ctr = [&](uint32_t offset, unsigned char *data, size_t size) {
        uint8_t counter[0x10];
        ctr_init(counter, pkg_header.pkg_data_iv, offset);
        EVP_DecryptInit_ex(cipher_ctx, cipher_CTR, nullptr, main_key, counter);
        EVP_CIPHER_CTX_set_padding(cipher_ctx, 0);
        EVP_DecryptUpdate(cipher_ctx, data, &dec_len, data, size);
        EVP_DecryptFinal_ex(cipher_ctx, data + dec_len, &dec_len);
    };

    std::vector<uint8_t> buffer(0x10000);
    for (uint32_t i = 0; i < byte_swap(pkg_header.file_count); i++) {
        PkgEntry entry;
        uint64_t file_offset = items_offset + i * 32;
        fseek(infile, byte_swap(pkg_header.data_offset) + file_offset, SEEK_SET);
        fread(&entry, sizeof(PkgEntry), 1, infile);

        decrypt_aes_ctr(file_offset / 16, reinterpret_cast<unsigned char *>(&entry), sizeof(PkgEntry));

        if (pkg_size < byte_swap(pkg_header.data_offset) + byte_swap(entry.name_offset) + byte_swap(entry.name_size) || pkg_size < byte_swap(pkg_header.data_offset) + byte_swap(entry.data_offset) + byte_swap(entry.data_size)) {
            LOG_ERROR("The pkg file size is too small, possibly corrupted");
            abandon();
            return fail(fmt::format("{} is damaged or incomplete (entry {} lies outside the file). Download it again.", pkg_name, i));
        }
        const auto file_count = (float)byte_swap(pkg_header.file_count);
        progress_callback(i / file_count * 100.f * 0.6f);
        std::vector<unsigned char> name(byte_swap(entry.name_size));
        fseek(infile, byte_swap(pkg_header.data_offset) + byte_swap(entry.name_offset), SEEK_SET);
        fread(name.data(), byte_swap(entry.name_size), 1, infile);

        decrypt_aes_ctr(byte_swap(entry.name_offset) / 16, name.data(), byte_swap(entry.name_size));

        auto string_name = std::string(name.begin(), name.end());
        LOG_INFO(string_name);
        if (!is_safe_entry_name(string_name)) {
            LOG_ERROR("The pkg entry '{}' would extract outside its folder", string_name);
            abandon();
            return fail(fmt::format("{} is damaged or unsafe: '{}' would be written outside the game's folder.", pkg_name, string_name));
        }

        if ((byte_swap(entry.type) & 0xFF) == 4 || (byte_swap(entry.type) & 0xFF) == 18) { // Directory
            boost::system::error_code dir_ec;
            fs::create_directories(path / string_name, dir_ec);
            if (dir_ec) {
                LOG_ERROR("Could not create {}: {}", path / string_name, dir_ec.message());
                abandon();
                return fail(storage_ran_out(storage_errno(dir_ec), path, 0) ? not_enough_storage_message(emuenv.app_info.app_title, storage)
                                                                            : fmt::format("{}: could not create the folder {} ({}).", emuenv.app_info.app_title, fs_utils::path_to_utf8(path / string_name), dir_ec.message()));
            }
        } else { // File
            const fs::path file_path = path / string_name;
            errno = 0;
            fs::ofstream outfile(file_path, std::ios::binary);
            int io_errno = outfile ? 0 : errno;
            bool read_failed = false;

            auto offset = byte_swap(entry.data_offset);
            auto data_size = byte_swap(entry.data_size);
            const uint64_t entry_bytes = data_size;

            uint8_t counter[0x10];
            ctr_init(counter, pkg_header.pkg_data_iv, offset / 16);
            EVP_DecryptInit_ex(cipher_ctx, cipher_CTR, nullptr, main_key, counter);
            EVP_CIPHER_CTX_set_padding(cipher_ctx, 0);

            fseek(infile, byte_swap(pkg_header.data_offset) + offset, SEEK_SET);
            while (outfile && data_size != 0) {
                size_t size = data_size < buffer.size() ? data_size : buffer.size();
                errno = 0;
                if (fread(buffer.data(), size, 1, infile) != 1) {
                    io_errno = errno;
                    read_failed = true;
                    break;
                }

                EVP_DecryptUpdate(cipher_ctx, buffer.data(), &dec_len, buffer.data(), size);

                errno = 0;
                outfile.write(reinterpret_cast<char *>(buffer.data()), dec_len);
                if (!outfile)
                    io_errno = errno;
                data_size -= size;
            }

            EVP_DecryptFinal_ex(cipher_ctx, buffer.data(), &dec_len);
            if (outfile && !read_failed) {
                outfile.write(reinterpret_cast<char *>(buffer.data()), dec_len);
                errno = 0;
                outfile.close();
                if (outfile.fail())
                    io_errno = errno;
            }
            if (read_failed) {
                LOG_ERROR("Reading {} failed at {} (errno {})", pkg_path, string_name, io_errno);
                abandon();
                return fail(fmt::format("Reading {} failed at {}{}. The package may be incomplete, or the storage it is on may have a problem.", pkg_name, string_name, errno_suffix(io_errno)));
            }
            if (!outfile) {
                boost::system::error_code size_ec;
                const uint64_t written = fs::exists(file_path, size_ec) ? fs::file_size(file_path, size_ec) : 0;
                const std::optional<uint64_t> free_now = available_storage(path);
                LOG_ERROR("Could not write {} (errno {}{}, {} of {} bytes written, {} free)", file_path, io_errno, errno_suffix(io_errno), written, entry_bytes,
                    free_now ? format_storage_size(*free_now) : std::string("unknown"));
                abandon();
                return fail(storage_ran_out(io_errno, path, entry_bytes > written ? entry_bytes - written : 0)
                        ? not_enough_storage_message(emuenv.app_info.app_title, storage)
                        : fmt::format("{}: could not write {}{}.", emuenv.app_info.app_title, fs_utils::path_to_utf8(file_path), errno_suffix(io_errno)));
            }
        }
    }
    fclose(infile);

    evp_cleanup();
    fs::path title_id_src = path;
    fs::path title_id_dst = fs_utils::path_concat(path, "_dec");
    std::string zRIF = p_zRIF;

    progress_callback(80);
    const bool is_theme = type == PkgType::PKG_TYPE_VITA_THEME;
    if (!decrypt_title_copy(emuenv, zRIF, title_id_src, title_id_dst, is_theme, failure))
        return false;
    boost::system::error_code ec;
    fs::remove_all(title_id_src, ec);
    if (!ec)
        fs::rename(title_id_dst, title_id_src, ec);
    if (ec)
        return fail(fmt::format("{}: the decrypted files could not be moved into place ({}).", emuenv.app_info.app_title, ec.message()));
    if (type == PkgType::PKG_TYPE_VITA_DLC || is_theme)
        return true;

    if (!copy_path(title_id_src, emuenv.vita_fs_path, emuenv.app_info.app_title_id, emuenv.app_info.app_category)) {
        const std::optional<uint64_t> free_now = available_storage(emuenv.vita_fs_path);
        const bool full = free_now && *free_now < INSTALL_STORAGE_FLOOR;
        return fail(fmt::format("{} The game may now be partly updated.", full ? not_enough_storage_message(emuenv.app_info.app_title, storage) : fmt::format("{}: copying the update into the game's folder failed: install the update again.", emuenv.app_info.app_title)));
    }

    create_license(emuenv, zRIF);

    progress_callback(100);
    return true;
}

bool install_pkg(const fs::path &pkg_path, EmuEnvState &emuenv, std::string &p_zRIF, const std::function<void(float)> &progress_callback, std::string *failure) {
    FailedInstallCleanup cleanup;
    try {
        cleanup.finished = install_pkg_impl(pkg_path, emuenv, p_zRIF, progress_callback, failure, cleanup);
    } catch (const std::exception &e) {
        // a file call that throws (a full storage, a refused folder) must not take the app down
        LOG_ERROR("Package install stopped: {}", e.what());
        if (failure) {
            const std::optional<uint64_t> free_now = available_storage(emuenv.vita_fs_path);
            *failure = free_now && *free_now < INSTALL_STORAGE_FLOOR ? not_enough_storage_message(emuenv.app_info.app_title, InstallStorage{ emuenv.vita_fs_path })
                                                                     : fmt::format("{}: the install stopped with an error ({}).", emuenv.app_info.app_title, e.what());
        }
    }
    return cleanup.finished;
}

std::string find_pkg_zrif(const fs::path &pkg_path, const fs::path &vita_fs_path) {
    FILE *infile = FOPEN(pkg_path.c_str(), "rb");
    if (!infile)
        return {};

    PkgHeader pkg_header{};
    fread(&pkg_header, sizeof(PkgHeader), 1, infile);
    fclose(infile);

    const std::string content_id(pkg_header.content_id);
    if (content_id.size() < 16)
        return {};

    const std::string title_id = content_id.substr(7, 9);
    const auto rif_path = vita_fs_path / "ux0/license" / title_id / (content_id + ".rif");

    if (!fs::exists(rif_path))
        return {};

    LOG_INFO("Found license file: {}", rif_path);
    fs::ifstream binfile(rif_path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!binfile)
        return {};

    return rif2zrif(binfile);
}
