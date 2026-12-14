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

#include <mem/ptr.h>
#include <util/hash.h>
#include <vkutil/objects.h>

#include <array>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace renderer::vulkan {

struct VKContext;
struct VKState;

struct TracedImage {
    vk::Image image;
    // which image of the surface cache it is
    const char *role = nullptr;
    Address address = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    vk::Format format = vk::Format::eUndefined;
};

// Keeps the latest work given to the GPU and marks it with VK_NV_device_diagnostic_checkpoints
// The report of a lost device can then tell what the GPU had finished and what it was stuck on
class GpuTrace {
public:
    struct Work {
        const char *what = nullptr;
        TracedImage source;
        TracedImage target;
        // x, y, width and height in the source then in the target, of the first region of a copy
        std::array<int32_t, 8> area{};
        // copy regions, compute groups or vertices
        uint32_t count = 0;

        // draws with one pipeline
        Sha256Hash vertex_program{};
        Sha256Hash fragment_program{};
        bool interlocked = false;
        uint32_t primitive = 0;
        uint32_t draws = 0;
        uint32_t largest_draw = 0;
        uint64_t scene = 0;

        uint64_t serial = 0;
        uint64_t recording = 0;
    };

    void start(VKState &state);
    uint64_t add(vk::CommandBuffer cmd, Work work);
    void add_pipeline(VKContext &context, uint32_t primitive);
    void count_draw(uint32_t vertices);
    void report(vk::Queue queue);

private:
    friend struct GpuTraceHooks;

    struct Recording {
        uint64_t id = 0;
        // position of the command buffer among all submitted ones and when that was
        uint64_t order = 0;
        int64_t time_us = 0;
    };

    static std::string describe(const Work &work);

    std::mutex mutex;
    std::thread::id render_thread;
    std::vector<Work> ring;
    std::vector<Recording> submitted;
    std::unordered_map<VkCommandBuffer, Recording> recordings;
    // what the bound compute pipeline does
    const char *compute = nullptr;
    uint64_t current_draws = 0;
    uint64_t serials = 0;
    uint64_t recording_ids = 0;
    uint64_t submissions = 0;
};

} // namespace renderer::vulkan
