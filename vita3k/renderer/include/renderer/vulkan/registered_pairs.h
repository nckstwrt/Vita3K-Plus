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

#include <gxm/types.h>
#include <util/hash.h>

#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace renderer::vulkan {

// While it loads a level a game mostly registers the two programs of a draw one after the other. This keeps these pairs and says
// which one to build next, and for which draw state and texture formats, from what was drawn so far.
class RegisteredPairs {
public:
    using Program = std::shared_ptr<const std::vector<uint8_t>>;
    using Formats = std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS>;

    struct State {
        SceGxmColorFormat color_format = SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR;
        bool color_gamma = false;
        bool color_data = true;
        bool near_clip_test = false;
        auto operator<=>(const State &) const = default;
    };

    struct Job {
        uint32_t pair = 0;
        Program vertex;
        Program fragment;
        Sha256Hash vertex_hash{};
        Sha256Hash fragment_hash{};
        State state;
        SceGxmOutputRegisterFormat output_format = SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED;
        Formats formats{};
    };

    enum class Result : uint8_t {
        BUILT,
        KNOWN, // from an earlier session, in which it was drawn
        LEFT_OUT,
    };

    // what a pair is built for as long as nothing better is known
    void set_default_state(const State &state);
    void add(const Program &vertex, const Program &fragment, const Sha256Hash &vertex_hash, const Sha256Hash &fragment_hash, int64_t now_ms);
    void load(const Sha256Hash &program);
    void unload(const Sha256Hash &program);
    void surface(SceGxmColorFormat format, uint32_t width, uint32_t height);
    // when a draw asks for a pair for the first time. state: null when it is not known yet
    void drawn(const Sha256Hash &vertex_hash, const Sha256Hash &fragment_hash, const State *state, const SceGxmTextureFormat *formats, SceGxmOutputRegisterFormat output_format);

    std::optional<Job> next();
    void finished(const Job &job, Result result);
    void clear();

    static bool can_be_pair(const SceGxmProgram &vertex, const SceGxmProgram &fragment);

private:
    enum class Status : uint8_t {
        WAITING,
        BUILDING,
        BUILT,
        LEFT_OUT,
        UNLOADED,
        DRAWN,
    };
    struct Sampler {
        uint8_t unit;
        bool one_channel; // as the program declares it
        uint64_t name; // with the declared channels
    };
    struct Pair {
        Program vertex;
        Program fragment;
        Sha256Hash vertex_hash{};
        Sha256Hash fragment_hash{};
        uint32_t group = 0;
        uint32_t batch = 0;
        uint32_t size = 0;
        std::vector<Sampler> samplers;
        Status status = Status::WAITING;
        bool tried = false;
        // what it was built for
        State state;
        SceGxmOutputRegisterFormat output_format = SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED;
        bool native_color = false;
    };
    // pairs whose programs have the same parameters
    struct Group {
        std::vector<uint32_t> pairs;
        uint32_t tried = 0;
        uint32_t drawn = 0;
        std::map<State, uint32_t> states;
    };
    // pairs registered in one go
    struct Batch {
        std::vector<uint32_t> pairs;
        uint32_t drawn = 0;
        std::map<State, uint32_t> states;
    };

    std::mutex mutex;
    std::vector<Pair> pairs;
    std::vector<Group> groups;
    std::vector<Batch> batches;
    std::vector<uint32_t> waiting;
    std::unordered_map<uint64_t, uint32_t> pair_index;
    std::unordered_map<uint64_t, uint32_t> group_index;
    std::map<Sha256Hash, uint32_t> programs; // how many times each one is registered
    std::unordered_map<uint64_t, std::array<uint32_t, 2>> name_channels;
    std::array<uint32_t, 128> sizes{};
    State default_state;
    std::map<State, uint32_t> states;
    std::map<SceGxmColorBaseFormat, SceGxmOutputRegisterFormat> output_formats;
    std::optional<SceGxmOutputRegisterFormat> last_output_format;
    std::optional<SceGxmColorFormat> f16_surface;
    std::unordered_set<uint64_t> strangers;
    uint32_t neighbours = 0;
    int64_t last_add_ms = 0;

    State likely_state(const Pair &pair) const;
    uint32_t likely_one_channel_units(const Pair &pair) const;
    SceGxmOutputRegisterFormat likely_output_format(const Pair &pair, const State &state) const;
    bool not_pairs() const;
    bool loaded(const Pair &pair) const;
    void wait_again(const std::vector<uint32_t> &candidates);
};
} // namespace renderer::vulkan
