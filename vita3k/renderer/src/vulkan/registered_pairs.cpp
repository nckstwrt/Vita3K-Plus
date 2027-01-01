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

#include <renderer/vulkan/registered_pairs.h>

#include <gxm/functions.h>
#include <shader/gxp_parser.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <cstring>
#include <string_view>

namespace renderer::vulkan {

namespace {
constexpr int64_t batch_gap_ms = 5000;
constexpr uint32_t size_step = 64;

uint64_t pair_id(const Sha256Hash &vertex, const Sha256Hash &fragment) {
    std::array<uint8_t, 64> data;
    memcpy(data.data(), vertex.data(), 32);
    memcpy(data.data() + 32, fragment.data(), 32);
    return XXH3_64bits(data.data(), data.size());
}

const SceGxmProgram &gxp_of(const RegisteredPairs::Program &program) {
    return *reinterpret_cast<const SceGxmProgram *>(program->data());
}

// the names and kinds of the parameters, in any order
uint64_t parameters_hash(const SceGxmProgram &program) {
    const SceGxmProgramParameter *parameters = program.program_parameters();
    std::vector<uint64_t> hashes(program.parameter_count);
    for (uint32_t i = 0; i < program.parameter_count; i++) {
        const std::string_view name(parameters[i].name());
        hashes[i] = XXH3_64bits_withSeed(name.data(), name.size(), parameters[i].category);
    }
    std::sort(hashes.begin(), hashes.end());
    return XXH3_64bits(hashes.data(), hashes.size() * sizeof(uint64_t));
}

bool is_one_channel(SceGxmTextureFormat format) {
    return shader::get_texture_component_count(format) == 1;
}

std::optional<RegisteredPairs::State> most_common(const std::map<RegisteredPairs::State, uint32_t> &states) {
    const auto found = std::max_element(states.begin(), states.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
    return found == states.end() ? std::nullopt : std::make_optional(found->first);
}
} // namespace

bool RegisteredPairs::can_be_pair(const SceGxmProgram &vertex, const SceGxmProgram &fragment) {
    if ((vertex.program_flags | fragment.program_flags) & SCE_GXM_PROGRAM_FLAG_BUFFER_STORE)
        return false;
    // every interpolated input needs an output
    const uint32_t outputs = static_cast<uint32_t>(gxp::get_vertex_outputs(vertex));
    const uint32_t inputs = static_cast<uint32_t>(gxp::get_fragment_inputs(fragment));
    static constexpr std::pair<uint32_t, uint32_t> links[] = {
        { SCE_GXM_FRAGMENT_PROGRAM_INPUT_FOG, SCE_GXM_VERTEX_PROGRAM_OUTPUT_FOG },
        { SCE_GXM_FRAGMENT_PROGRAM_INPUT_COLOR0, SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR0 },
        { SCE_GXM_FRAGMENT_PROGRAM_INPUT_COLOR1, SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR1 },
    };
    for (const auto &[input, output] : links)
        if ((inputs & input) && !(outputs & output))
            return false;
    for (uint32_t i = 0; i < 10; i++)
        if ((inputs & (SCE_GXM_FRAGMENT_PROGRAM_INPUT_TEXCOORD0 << i)) && !(outputs & (SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD0 << i)))
            return false;
    return true;
}

void RegisteredPairs::set_default_state(const State &state) {
    const std::lock_guard<std::mutex> lock(mutex);
    default_state = state;
}

void RegisteredPairs::add(const Program &vertex, const Program &fragment, const Sha256Hash &vertex_hash, const Sha256Hash &fragment_hash, int64_t now_ms) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (batches.empty() || now_ms - last_add_ms > batch_gap_ms) {
        batches.emplace_back();
        for (Pair &pair : pairs)
            if (!loaded(pair))
                pair.vertex = pair.fragment = nullptr;
    }
    last_add_ms = now_ms;
    const uint32_t batch = static_cast<uint32_t>(batches.size() - 1);
    const auto [known, is_new] = pair_index.insert({ pair_id(vertex_hash, fragment_hash), static_cast<uint32_t>(pairs.size()) });
    if (!is_new) {
        Pair &pair = pairs[known->second];
        if (pair.status != Status::DRAWN) {
            pair.vertex = vertex;
            pair.fragment = fragment;
        }
        if (pair.status == Status::UNLOADED) {
            pair.status = Status::WAITING;
            waiting.push_back(known->second);
        }
        if (pair.batch != batch) {
            pair.batch = batch;
            batches[batch].pairs.push_back(known->second);
        }
        return;
    }
    const SceGxmProgram &vertex_gxp = gxp_of(vertex);
    const SceGxmProgram &fragment_gxp = gxp_of(fragment);
    Pair pair{
        .vertex = vertex,
        .fragment = fragment,
        .vertex_hash = vertex_hash,
        .fragment_hash = fragment_hash,
        .batch = batch,
        .size = static_cast<uint32_t>(vertex->size() + fragment->size()),
        .native_color = fragment_gxp.is_native_color(),
    };
    const SceGxmProgramParameter *parameters = fragment_gxp.program_parameters();
    for (uint32_t i = 0; i < fragment_gxp.parameter_count; i++) {
        const SceGxmProgramParameter &parameter = parameters[i];
        if (parameter.category != SCE_GXM_PARAMETER_CATEGORY_SAMPLER || parameter.resource_index >= SCE_GXM_MAX_TEXTURE_UNITS)
            continue;
        std::string_view name(parameter.name());
        name = name.substr(name.rfind('.') + 1);
        pair.samplers.push_back({ static_cast<uint8_t>(parameter.resource_index), parameter.component_count == 1, XXH3_64bits_withSeed(name.data(), name.size(), parameter.component_count) });
    }
    const std::array<uint64_t, 2> group_id{ parameters_hash(vertex_gxp), parameters_hash(fragment_gxp) };
    const auto [group, new_group] = group_index.insert({ XXH3_64bits(group_id.data(), sizeof(group_id)), static_cast<uint32_t>(groups.size()) });
    if (new_group)
        groups.emplace_back();
    pair.group = group->second;
    const uint32_t index = static_cast<uint32_t>(pairs.size());
    groups[pair.group].pairs.push_back(index);
    batches[batch].pairs.push_back(index);
    sizes[std::min<size_t>(pair.size / size_step, sizes.size() - 1)]++;
    waiting.push_back(index);
    pairs.push_back(std::move(pair));
}

void RegisteredPairs::load(const Sha256Hash &program) {
    const std::lock_guard<std::mutex> lock(mutex);
    programs[program]++;
}

void RegisteredPairs::unload(const Sha256Hash &program) {
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = programs.find(program);
    if (found != programs.end() && found->second)
        found->second--;
}

void RegisteredPairs::surface(SceGxmColorFormat format, uint32_t width, uint32_t height) {
    if (gxm::get_base_format(format) != SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16 || width < 480 || height < 272)
        return;
    const std::lock_guard<std::mutex> lock(mutex);
    f16_surface = format;
}

// what its group was drawn with, else what was registered along with it, else the game's floating point picture if it has one
RegisteredPairs::State RegisteredPairs::likely_state(const Pair &pair) const {
    if (const auto state = most_common(groups[pair.group].states))
        return *state;
    const Batch &batch = batches[pair.batch];
    if (batch.drawn >= 4)
        if (const auto state = most_common(batch.states))
            return *state;
    State state = default_state;
    if (f16_surface)
        state.color_format = *f16_surface;
    else if (const auto drawn = most_common(states))
        state.color_format = drawn->color_format;
    return state;
}

uint32_t RegisteredPairs::likely_one_channel_units(const Pair &pair) const {
    uint32_t units = 0;
    for (const Sampler &sampler : pair.samplers) {
        bool one_channel = sampler.one_channel;
        const auto name = name_channels.find(sampler.name);
        if (name != name_channels.end())
            one_channel = name->second[1] > name->second[0];
        if (one_channel)
            units |= 1u << sampler.unit;
    }
    return units;
}

SceGxmOutputRegisterFormat RegisteredPairs::likely_output_format(const Pair &pair, const State &state) const {
    if (!pair.native_color)
        return SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED;
    const SceGxmColorBaseFormat base = gxm::get_base_format(state.color_format);
    const auto known = output_formats.find(base);
    if (known != output_formats.end())
        return known->second;
    if (last_output_format)
        return *last_output_format;
    return base == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16 ? SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4 : SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4;
}

bool RegisteredPairs::not_pairs() const {
    return strangers.size() >= 8 && strangers.size() > 3 * neighbours;
}

bool RegisteredPairs::loaded(const Pair &pair) const {
    const auto count = [&](const Sha256Hash &hash) {
        const auto found = programs.find(hash);
        return found == programs.end() ? 0 : found->second;
    };
    return count(pair.vertex_hash) && count(pair.fragment_hash);
}

// pairs built for a state that turned out to be another one
void RegisteredPairs::wait_again(const std::vector<uint32_t> &candidates) {
    for (const uint32_t index : candidates) {
        Pair &pair = pairs[index];
        if (pair.status != Status::BUILT)
            continue;
        const State state = likely_state(pair);
        if (pair.state == state && pair.output_format == likely_output_format(pair, state))
            continue;
        pair.status = Status::WAITING;
        waiting.push_back(index);
    }
}

void RegisteredPairs::drawn(const Sha256Hash &vertex_hash, const Sha256Hash &fragment_hash, const State *state, const SceGxmTextureFormat *formats, SceGxmOutputRegisterFormat output_format) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (output_format != SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED) {
        if (state)
            output_formats[gxm::get_base_format(state->color_format)] = output_format;
        last_output_format = output_format;
    }
    const uint64_t id = pair_id(vertex_hash, fragment_hash);
    const auto found = pair_index.find(id);
    if (found == pair_index.end()) {
        if (state)
            states[*state]++;
        if (programs.contains(vertex_hash) && programs.contains(fragment_hash))
            strangers.insert(id);
        return;
    }
    Pair &pair = pairs[found->second];
    if (pair.status == Status::DRAWN)
        return;
    pair.status = Status::DRAWN;
    pair.vertex = pair.fragment = nullptr;
    neighbours++;
    Group &group = groups[pair.group];
    Batch &batch = batches[pair.batch];
    group.drawn++;
    const std::optional<State> group_before = most_common(group.states);
    const std::optional<State> batch_before = batch.drawn >= 4 ? most_common(batch.states) : std::nullopt;
    batch.drawn++;
    if (state) {
        states[*state]++;
        group.states[*state]++;
        batch.states[*state]++;
    }
    for (const Sampler &sampler : pair.samplers)
        name_channels[sampler.name][is_one_channel(formats[sampler.unit])]++;
    if (most_common(group.states) != group_before)
        wait_again(group.pairs);
    if (batch.drawn >= 4 && most_common(batch.states) != batch_before)
        wait_again(batch.pairs);
}

std::optional<RegisteredPairs::Job> RegisteredPairs::next() {
    const std::lock_guard<std::mutex> lock(mutex);
    if (not_pairs())
        return std::nullopt;

    // the variants of a material are drawn or not together, and small programs more often than large ones
    std::array<double, std::tuple_size_v<decltype(sizes)>> likelihood;
    uint32_t smaller = 0;
    for (size_t i = 0; i < sizes.size(); i++) {
        const double larger = 1.0 - (smaller + 0.5 * sizes[i]) / std::max<size_t>(pairs.size(), 1);
        likelihood[i] = 0.5 * larger * larger;
        smaller += sizes[i];
    }
    const auto take = [&](size_t i) {
        waiting[i] = waiting.back();
        waiting.pop_back();
    };
    size_t place;
    uint32_t chosen;
    while (true) {
        double best = -1;
        place = 0;
        chosen = 0;
        for (size_t i = 0; i < waiting.size();) {
            const uint32_t index = waiting[i];
            const Pair &pair = pairs[index];
            if (pair.status != Status::WAITING) {
                take(i);
                continue;
            }
            const Group &group = groups[pair.group];
            // drawn pairs first, then the chance for a group nothing is known about
            const double score = (group.drawn + 2 * likelihood[std::min<size_t>(pair.size / size_step, sizes.size() - 1)]) / (group.tried + 2);
            if (score > best || (score == best && index < chosen)) {
                best = score;
                chosen = index;
                place = i;
            }
            i++;
        }
        if (best < 0)
            return std::nullopt;
        take(place);
        if (pairs[chosen].vertex && loaded(pairs[chosen]))
            break;
        pairs[chosen].status = Status::UNLOADED;
    }

    Pair &pair = pairs[chosen];
    pair.status = Status::BUILDING;
    pair.state = likely_state(pair);
    pair.output_format = likely_output_format(pair, pair.state);
    if (!pair.tried)
        groups[pair.group].tried++;
    pair.tried = true;
    Job job{
        .pair = chosen,
        .vertex = pair.vertex,
        .fragment = pair.fragment,
        .vertex_hash = pair.vertex_hash,
        .fragment_hash = pair.fragment_hash,
        .state = pair.state,
        .output_format = pair.output_format,
    };
    const uint32_t one_channel_units = likely_one_channel_units(pair);
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++)
        job.formats[unit] = (one_channel_units & (1u << unit)) ? SCE_GXM_TEXTURE_FORMAT_U8_R : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    return job;
}

void RegisteredPairs::finished(const Job &job, Result result) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (job.pair >= pairs.size() || pairs[job.pair].status != Status::BUILDING)
        return;
    Pair &pair = pairs[job.pair];
    switch (result) {
    case Result::BUILT:
        pair.status = Status::BUILT;
        wait_again({ job.pair });
        break;
    case Result::KNOWN:
        pair.status = Status::DRAWN;
        pair.vertex = pair.fragment = nullptr;
        neighbours++;
        groups[pair.group].drawn++;
        batches[pair.batch].drawn++;
        break;
    case Result::LEFT_OUT:
        pair.status = Status::LEFT_OUT;
        break;
    }
}

void RegisteredPairs::clear() {
    const std::lock_guard<std::mutex> lock(mutex);
    pairs.clear();
    groups.clear();
    batches.clear();
    waiting.clear();
    pair_index.clear();
    group_index.clear();
    programs.clear();
    name_channels.clear();
    sizes = {};
    states.clear();
    output_formats.clear();
    last_output_format.reset();
    f16_surface.reset();
    strangers.clear();
    neighbours = 0;
    last_add_ms = 0;
}
} // namespace renderer::vulkan
