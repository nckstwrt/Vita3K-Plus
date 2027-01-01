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

#pragma once

#include <shader/spirv_recompiler.h>
#include <util/fs.h>
#include <util/hash.h>
#include <vkutil/vkutil.h>

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace renderer::vulkan {

// What is left of the shader pairs built before their first draw, compressed: the translated code in memory, and what the driver
// compiled in a file next to the pipeline cache.
class PreparedShaders {
public:
    using Code = shader::usse::SpirvCode;

    // path: without extension, empty to keep everything in memory
    void open(const fs::path &path, const vk::PhysicalDeviceProperties &device, uint64_t code_limit);
    void close();
    bool is_open();

    // signature: of the texture formats the code was translated for
    static uint64_t code_key(const Sha256Hash &shader_key, uint64_t signature);
    static uint64_t hash(const Code &code);
    Code code(uint64_t key);
    void add_code(uint64_t key, const Code &code);

    // pair: a shader pair and its draw state. code_hash: of both translations
    bool has_pair(uint64_t pair);
    bool has_pair(uint64_t pair, uint64_t code_hash);
    bool has_formats(uint64_t pair, uint64_t signature);
    void add_pair(uint64_t pair, uint64_t code_hash, uint64_t signature, const std::vector<uint8_t> &data);
    // the last one built for these texture formats, else one for other formats unless they have to match
    std::vector<uint8_t> pair_data(uint64_t pair, uint64_t signature, bool same_formats);

private:
    struct Packed {
        std::vector<uint8_t> bytes;
        uint32_t size = 0; // unpacked
    };
    // of the index file
    struct Record {
        uint64_t pair = 0;
        uint64_t code_hash = 0;
        uint64_t signature = 0;
        uint64_t checksum = 0;
        uint64_t offset = 0;
        uint32_t packed_size = 0;
        uint32_t size = 0;
    };
    struct Pair {
        Record record;
        std::vector<uint8_t> bytes; // when they are not in the file
    };

    std::mutex mutex;
    bool opened = false;
    std::unordered_map<uint64_t, Packed> codes;
    std::deque<uint64_t> code_order;
    uint64_t code_limit = 0;
    uint64_t code_bytes = 0;
    std::unordered_multimap<uint64_t, Pair> pairs;
    fs::path folder;
    fs::fstream index_file;
    fs::fstream data_file;
    uint64_t data_end = 0;

    static Packed pack(const void *data, size_t size);
    static bool unpack(const std::vector<uint8_t> &bytes, void *data, size_t size);
};
} // namespace renderer::vulkan
