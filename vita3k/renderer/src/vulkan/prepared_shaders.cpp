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

#include <renderer/vulkan/prepared_shaders.h>

#include <util/log.h>

#include <miniz.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace renderer::vulkan {

namespace {
struct Header {
    uint32_t magic = 0x32505256; // "VRP2"
    uint32_t vendor = 0;
    uint32_t device = 0;
    uint32_t driver = 0;
    std::array<uint8_t, VK_UUID_SIZE> cache_uuid{};
};

constexpr uint64_t keep_free = 512ull * 1024 * 1024;
} // namespace

PreparedShaders::Packed PreparedShaders::pack(const void *data, size_t size) {
    Packed packed{ .size = static_cast<uint32_t>(size) };
    mz_ulong packed_size = mz_compressBound(static_cast<mz_ulong>(size));
    packed.bytes.resize(packed_size);
    if (mz_compress2(packed.bytes.data(), &packed_size, static_cast<const unsigned char *>(data), static_cast<mz_ulong>(size), MZ_BEST_SPEED) != MZ_OK)
        return {};
    packed.bytes.resize(packed_size);
    packed.bytes.shrink_to_fit();
    return packed;
}

bool PreparedShaders::unpack(const std::vector<uint8_t> &bytes, void *data, size_t size) {
    mz_ulong unpacked_size = static_cast<mz_ulong>(size);
    return mz_uncompress(static_cast<unsigned char *>(data), &unpacked_size, bytes.data(), static_cast<mz_ulong>(bytes.size())) == MZ_OK && unpacked_size == size;
}

void PreparedShaders::open(const fs::path &path, const vk::PhysicalDeviceProperties &device, uint64_t code_limit) {
    const std::lock_guard<std::mutex> lock(mutex);
    opened = true;
    this->code_limit = code_limit;
    if (path.empty())
        return;
    folder = path.parent_path();
    Header header{ .vendor = device.vendorID, .device = device.deviceID, .driver = device.driverVersion };
    memcpy(header.cache_uuid.data(), device.pipelineCacheUUID.data(), header.cache_uuid.size());

    const fs::path index_path = fs_utils::path_concat(path, ".idx");
    const fs::path data_path = fs_utils::path_concat(path, ".dat");
    boost::system::error_code error;
    fs::create_directories(folder, error);
    const uint64_t index_size = fs::file_size(index_path, error);
    const bool have_index = !error;
    const uint64_t data_size = fs::file_size(data_path, error);
    bool known = false;
    if (have_index && !error && index_size >= sizeof(Header)) {
        index_file.open(index_path, std::ios::in | std::ios::out | std::ios::binary);
        Header found{};
        known = index_file.read(reinterpret_cast<char *>(&found), sizeof(found)) && memcmp(&found, &header, sizeof(header)) == 0;
        if (known) {
            std::vector<Record> records((index_size - sizeof(Header)) / sizeof(Record));
            index_file.read(reinterpret_cast<char *>(records.data()), records.size() * sizeof(Record));
            if (!index_file)
                records.clear();
            size_t valid = 0;
            for (; valid < records.size() && records[valid].offset == data_end && records[valid].packed_size <= data_size - data_end; valid++) {
                data_end += records[valid].packed_size;
                pairs.emplace(records[valid].pair, Pair{ .record = records[valid] });
            }
            // the next record goes behind the last complete one
            index_file.clear();
            index_file.seekp(sizeof(Header) + valid * sizeof(Record));
            data_file.open(data_path, std::ios::in | std::ios::out | std::ios::binary);
        } else {
            index_file.close();
        }
    }
    if (!known) {
        index_file.clear();
        index_file.open(index_path, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
        index_file.write(reinterpret_cast<const char *>(&header), sizeof(header));
        index_file.flush();
        data_file.open(data_path, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
    }
    if (!index_file || !data_file) {
        LOG_ERROR("Error opening the files for shaders built ahead in {}: they are built again the next time", fs_utils::path_to_utf8(folder));
        index_file.close();
        data_file.close();
        pairs.clear();
    }
}

void PreparedShaders::close() {
    const std::lock_guard<std::mutex> lock(mutex);
    opened = false;
    codes.clear();
    code_order.clear();
    code_bytes = 0;
    pairs.clear();
    index_file.close();
    data_file.close();
    index_file.clear();
    data_file.clear();
    data_end = 0;
}

bool PreparedShaders::is_open() {
    const std::lock_guard<std::mutex> lock(mutex);
    return opened;
}

uint64_t PreparedShaders::code_key(const Sha256Hash &shader_key, uint64_t signature) {
    return XXH3_64bits_withSeed(shader_key.data(), shader_key.size(), signature);
}

uint64_t PreparedShaders::hash(const Code &code) {
    return XXH3_64bits(code.data(), code.size() * sizeof(Code::value_type));
}

PreparedShaders::Code PreparedShaders::code(uint64_t key) {
    Packed packed;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto found = codes.find(key);
        if (found == codes.end())
            return {};
        packed = found->second;
    }
    Code code(packed.size / sizeof(Code::value_type));
    return unpack(packed.bytes, code.data(), packed.size) ? code : Code{};
}

void PreparedShaders::add_code(uint64_t key, const Code &code) {
    Packed packed = pack(code.data(), code.size() * sizeof(Code::value_type));
    if (packed.bytes.empty())
        return;
    const size_t packed_size = packed.bytes.size();
    const std::lock_guard<std::mutex> lock(mutex);
    if (!codes.try_emplace(key, std::move(packed)).second)
        return;
    code_order.push_back(key);
    code_bytes += packed_size;
    while (code_bytes > code_limit && code_order.size() > 1) {
        const auto oldest = codes.find(code_order.front());
        code_bytes -= oldest->second.bytes.size();
        codes.erase(oldest);
        code_order.pop_front();
    }
}

bool PreparedShaders::has_pair(uint64_t pair) {
    const std::lock_guard<std::mutex> lock(mutex);
    return pairs.contains(pair);
}

bool PreparedShaders::has_pair(uint64_t pair, uint64_t code_hash) {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto [begin, end] = pairs.equal_range(pair);
    return std::any_of(begin, end, [&](const auto &entry) { return entry.second.record.code_hash == code_hash; });
}

bool PreparedShaders::has_formats(uint64_t pair, uint64_t signature) {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto [begin, end] = pairs.equal_range(pair);
    return std::any_of(begin, end, [&](const auto &entry) { return entry.second.record.signature == signature; });
}

void PreparedShaders::add_pair(uint64_t pair, uint64_t code_hash, uint64_t signature, const std::vector<uint8_t> &data) {
    Packed packed = pack(data.data(), data.size());
    if (packed.bytes.empty())
        return;
    boost::system::error_code error;
    const fs::space_info space = fs::space(folder, error);

    const std::lock_guard<std::mutex> lock(mutex);
    Pair entry{ .record = {
                    .pair = pair,
                    .code_hash = code_hash,
                    .signature = signature,
                    .checksum = XXH3_64bits(packed.bytes.data(), packed.bytes.size()),
                    .offset = data_end,
                    .packed_size = static_cast<uint32_t>(packed.bytes.size()),
                    .size = packed.size,
                } };
    bool written = false;
    if (index_file.is_open()) {
        if (error || space.available > keep_free) {
            data_file.seekp(data_end);
            data_file.write(reinterpret_cast<const char *>(packed.bytes.data()), packed.bytes.size());
            data_file.flush();
            index_file.write(reinterpret_cast<const char *>(&entry.record), sizeof(Record));
            index_file.flush();
            written = data_file && index_file;
        }
        if (!written) {
            LOG_WARN("Error saving a shader built ahead ({} MB free, {}): the rest is built again the next time", space.available >> 20, error.message());
            index_file.close();
            data_file.clear();
        }
    }
    if (written)
        data_end += packed.bytes.size();
    else
        entry.bytes = std::move(packed.bytes);
    pairs.emplace(pair, std::move(entry));
}

std::vector<uint8_t> PreparedShaders::pair_data(uint64_t pair, uint64_t signature, bool same_formats) {
    std::unique_lock<std::mutex> lock(mutex);
    const auto [begin, end] = pairs.equal_range(pair);
    auto found = end;
    for (auto entry = begin; entry != end; ++entry) {
        const Record &record = entry->second.record;
        if (record.signature != signature && same_formats)
            continue;
        if (found == end || std::pair(record.signature == signature, record.offset) > std::pair(found->second.record.signature == signature, found->second.record.offset))
            found = entry;
    }
    if (found == end)
        return {};
    const Record record = found->second.record;
    std::vector<uint8_t> bytes = found->second.bytes;
    if (bytes.empty()) {
        bytes.resize(record.packed_size);
        data_file.clear();
        data_file.seekg(record.offset);
        data_file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
        if (!data_file || XXH3_64bits(bytes.data(), bytes.size()) != record.checksum) {
            data_file.clear();
            pairs.erase(found);
            return {};
        }
    }
    lock.unlock();
    std::vector<uint8_t> data(record.size);
    return unpack(bytes, data.data(), data.size()) ? data : std::vector<uint8_t>{};
}
} // namespace renderer::vulkan
