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

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cpu/functions.h>
#include <renderer/vulkan/functions.h>

#include <renderer/vulkan/gxm_to_vulkan.h>

#include <vulkan/vulkan_format_traits.hpp>

#include <gxm/functions.h>
#include <gxm/types.h>
#include <mem/util.h>
#include <renderer/functions.h>
#include <util/align.h>
#include <util/mem_snapshot.h>
#include <vkutil/vkutil.h>

namespace renderer::vulkan {

// return if this format can be used to read a depth stencil buffer
// Only return the formats we support and make sense for now
// (U8U8U8U8 reads the packed words of an S8D24 buffer. Reading a D32 that way is not implemented)
static bool is_depth_stencil_compatible_format(SceGxmTextureBaseFormat format, bool &can_be_depth) {
    switch (format) {
        // D16 format
    case SCE_GXM_TEXTURE_BASE_FORMAT_U16:
        // D32 format
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32:
        // D32M format
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32M:
        // D24S8 format
    case SCE_GXM_TEXTURE_BASE_FORMAT_X8U24:
        can_be_depth = true;
        [[fallthrough]];
        // 8bit stencil
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8:
        return true;
        // S8D24 words as colour
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8:
        return true;
    default:
        return false;
    }
}

static constexpr uint64_t evict_min_age = MAX_FRAMES_RENDERING + 1;
static constexpr uint64_t evict_min_age_after_idle = 2;

VKTextureCache::VKTextureCache(VKState &state)
    : state(state) {}

uint64_t VKTextureCache::release_all_cached_textures() {
    uint64_t freed = 0;
    for (auto &item : texture_queue.items) {
        TextureCacheInfo &info = item.content;
        if (info.texture_size == 0)
            continue;

        forget_content(info);
        erase_key(info);
        info.texture_size = 0;
        info.dirty = false;
        info.use_hash = false;
        info.last_hash_scene = 0;
        info.watch = {};

        TextureCacheEntry &entry = textures[info.index];
        if (entry.texture.image) {
            freed += entry.memory_needed;
            entry.texture.destroy();
        }
        entry.memory_needed = 0;
        cached_bytes -= entry.image_bytes;
        entry.image_bytes = 0;
    }
    current_texture = nullptr;
    gxm_texture = nullptr;
    return freed;
}

void VKTextureCache::release_image(TextureCacheEntry &entry) {
    if (entry.texture.image)
        state.frame().destroy_queue.add_image(entry.texture);
    cached_bytes -= entry.image_bytes;
    entry.image_bytes = 0;
}

void VKTextureCache::create_image(const vk::ImageCreateInfo &image_info) {
    // a game can bind far more distinct textures than fit in memory (a P8 sheet is cached once for each palette, as RGBA8)
    // so make room by evicting the least recently used images
    if (cached_bytes + current_texture->memory_needed > memory_budget) {
        LOG_INFO_ONCE("Texture cache reached its {} MiB budget, evicting the least recently used textures", memory_budget / MiB(1));
        evict_to_budget(current_texture->memory_needed, evict_min_age);
    }

    vkutil::Image &image = current_texture->texture;
    vma::AllocationInfo allocation_info;
    vma::AllocationCreateInfo create_info = vkutil::vma_auto_alloc;
#ifdef __ANDROID__
    // the memory of a texture that shares a block only goes back once all the others in it are gone so the large ones get their own
    if (current_texture->memory_needed >= MiB(1))
        create_info.flags = vma::AllocationCreateFlagBits::eDedicatedMemory;
#endif
    try {
        std::tie(image.image, image.allocation) = state.allocator.createImage(image_info, create_info, allocation_info);
    } catch (const vk::SystemError &) {
        LOG_WARN("Could not allocate a {}x{} {} texture with {} MiB cached of a {} MiB budget: lowering the budget and retrying", image_info.extent.width,
            image_info.extent.height, vk::to_string(image_info.format), cached_bytes / MiB(1), memory_budget / MiB(1));
        recover_texture_memory();
        try {
            std::tie(image.image, image.allocation) = state.allocator.createImage(image_info, create_info, allocation_info);
        } catch (const vk::SystemError &) {
            LOG_ERROR("Could not allocate a {}x{} {} texture: cached textures hold {} MiB of a {} MiB budget", image_info.extent.width, image_info.extent.height, vk::to_string(image_info.format), cached_bytes / MiB(1), memory_budget / MiB(1));
            throw;
        }
    }
    current_texture->image_bytes = allocation_info.size;
    cached_bytes += allocation_info.size;
}

void VKTextureCache::evict_entry(TextureCacheInfo &info, TextureCacheEntry &entry, bool gpu_idle) {
    const bool deferred = !gpu_idle;
    {
        VKContext *const context = reinterpret_cast<VKContext *>(state.context);
        uint64_t waited = 0;
        const bool waited_known = context && state.features.enable_memory_mapping;
        if (waited_known) {
            const std::lock_guard<std::mutex> lock(state.new_frame_mutex);
            waited = state.last_frame_waited;
        }
        const uint64_t used = last_use_timestamp[info.index];
        const bool in_flight = waited_known && used > waited;
        DeviceLossTrace &trace = state.device_loss_trace;
        const std::lock_guard<std::mutex> lock(trace.mutex);
        if (!trace.evictions.empty())
            trace.evictions[trace.evictions_total % trace.evictions.size()] = { std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                std::bit_cast<uint64_t>(entry.texture.image), std::bit_cast<uint64_t>(entry.texture.view), entry.image_bytes, current_frame, info.last_use_frame, context ? state.frame_timestamp : 0,
                used, waited, entry.texture.width, entry.texture.height, static_cast<uint32_t>(entry.texture.format), deferred, waited_known, in_flight };
        trace.evictions_total++;
        if (in_flight) {
            batch_in_flight++;
            if (++trace.evictions_in_flight <= 32 || trace.evictions_in_flight % 1000 == 0)
                LOG_WARN("[EVICT] {}x{} texture last bound in frame {} evicted in frame {} while the GPU has only confirmed frame {} done ({}, #{})", entry.texture.width, entry.texture.height,
                    used, state.frame_timestamp, waited, deferred ? "queued for destruction" : "destroyed at once", trace.evictions_in_flight);
        }
    }
    forget_content(info);
    erase_key(info);
    info.texture_size = 0;
    info.dirty = false;
    info.use_hash = false;
    info.last_hash_scene = 0;
    info.watch = {};
    if (deferred) {
        release_image(entry);
    } else {
        entry.texture.destroy();
        cached_bytes -= entry.image_bytes;
        entry.image_bytes = 0;
    }
    entry.memory_needed = 0;
}

static void log_eviction_batch(VKTextureCache &cache, const char *why, uint32_t evicted, vk::DeviceSize freed, uint64_t youngest, uint64_t oldest, bool gpu_idle) {
    if (!evicted)
        return;
    ++cache.eviction_batches;
    if (cache.eviction_batches <= 64 || cache.eviction_batches % 64 == 0)
        LOG_INFO("[EVICT] batch #{} ({}): {} textures {} KiB, idle {}..{} frames, texture frame {}, {} in flight, {} MiB cached of {} MiB, {}", cache.eviction_batches, why, evicted,
            freed / 1024, youngest, oldest, cache.current_frame, cache.batch_in_flight, cache.cached_bytes / MiB(1), cache.memory_budget / MiB(1),
            !gpu_idle ? "queued for destruction" : "destroyed at once");
}

std::pair<uint32_t, vk::DeviceSize> VKTextureCache::evict_to_budget(const vk::DeviceSize incoming, const uint64_t min_age, const bool gpu_idle) {
    uint32_t evicted = 0;
    vk::DeviceSize freed = 0;
    uint64_t youngest = ~0ull;
    uint64_t oldest = 0;
    batch_in_flight = 0;
    for (auto *item = texture_queue.head->prev; cached_bytes + incoming > memory_budget && item != texture_queue.head; item = item->prev) {
        TextureCacheInfo &info = item->content;
        TextureCacheEntry &entry = textures[info.index];
        if (&entry == current_texture || !entry.texture.image)
            continue;
        if (current_frame - info.last_use_frame < min_age)
            break;

        youngest = std::min(youngest, current_frame - info.last_use_frame);
        oldest = std::max(oldest, current_frame - info.last_use_frame);
        freed += entry.image_bytes;
        evict_entry(info, entry, gpu_idle);
        evicted++;
    }
    log_eviction_batch(*this, gpu_idle ? "after an allocation failure" : "budget", evicted, freed, youngest, oldest, gpu_idle);
    return { evicted, freed };
}

uint64_t VKTextureCache::release_idle_textures() {
    return release_unused_textures(evict_min_age, std::numeric_limits<uint32_t>::max(), "memory trim");
}

uint64_t VKTextureCache::release_unused_textures(const uint64_t min_age, const uint32_t max_count, const char *why) {
    uint64_t freed = 0;
    uint32_t evicted = 0;
    uint64_t youngest = ~0ull;
    uint64_t oldest = 0;
    batch_in_flight = 0;
    for (auto *item = texture_queue.head->prev; item != texture_queue.head && evicted < max_count; item = item->prev) {
        TextureCacheInfo &info = item->content;
        TextureCacheEntry &entry = textures[info.index];
        if (&entry == current_texture || !entry.texture.image)
            continue;
        if (current_frame - info.last_use_frame < min_age)
            break;

        youngest = std::min(youngest, current_frame - info.last_use_frame);
        oldest = std::max(oldest, current_frame - info.last_use_frame);
        freed += entry.image_bytes;
        evict_entry(info, entry);
        evicted++;
    }
    log_eviction_batch(*this, why, evicted, freed, youngest, oldest, false);
    return freed;
}

// how many frames ago the last 10 seconds began
uint64_t VKTextureCache::unused_frames() const {
    if (seconds_seen < frame_of_second.size())
        return std::numeric_limits<uint64_t>::max();
    return std::max(current_frame - frame_of_second[seconds_seen % frame_of_second.size()], evict_min_age);
}

void VKTextureCache::recover_texture_memory() {
    memory_budget = std::max<vk::DeviceSize>(budget_floor, cached_bytes * 3 / 4);
    state.device.waitIdle();
    for (int i = 0; i < MAX_FRAMES_RENDERING; i++)
        if (i != state.current_frame_idx)
            state.frames[i].destroy_queue.destroy_objects();
    evict_to_budget(current_texture->memory_needed, evict_min_age_after_idle, true);
    LOG_WARN("Texture budget lowered to {} MiB ({} MiB cached)", memory_budget / MiB(1), cached_bytes / MiB(1));
}

void VKTextureCache::relieve_memory_pressure() {
    const auto now = std::chrono::steady_clock::now();
    // only a few for each picture, they take time to destroy
    if (now < swapping_until)
        release_unused_textures(unused_frames(), 32, "unused while the system swaps");
    if (now < next_memory_check)
        return;
    next_memory_check = now + std::chrono::seconds(1);
    uint64_t available_kib = 0;
    uint64_t total_kib = 0;
    uint64_t swap_kib = 0;
    if (!mem_diag::read_available_memory(available_kib, total_kib, &swap_kib))
        return;

    frame_of_second[seconds_seen++ % frame_of_second.size()] = current_frame;
#ifdef __ANDROID__
    if (seconds_seen > 1 && swap_kib > swap_used_kib + 16 * 1024)
        swapping_until = now + std::chrono::minutes(1);
    swap_used_kib = swap_kib;
#endif

    const vk::DeviceSize available = available_kib * 1024;
    const vk::DeviceSize low = std::clamp<vk::DeviceSize>(total_kib * 1024 / 8, MiB(384), MiB(1536));
    if (available < low) {
        const vk::DeviceSize previous = memory_budget;
        memory_budget = std::max<vk::DeviceSize>(budget_floor, std::min(memory_budget, cached_bytes) * 3 / 4);
        const auto [evicted, freed] = evict_to_budget(0, evict_min_age);
        if (memory_budget != previous)
            LOG_WARN("[TEXMEM] system memory available {} MiB, below {} MiB: texture budget {} -> {} MiB, evicted {} textures ({} MiB), {} MiB cached",
                available / MiB(1), low / MiB(1), previous / MiB(1), memory_budget / MiB(1), evicted, freed / MiB(1), cached_bytes / MiB(1));
    } else if (memory_budget < default_budget && available > low + MiB(768)) {
        memory_budget = std::min(default_budget, memory_budget + MiB(64));
        LOG_INFO("[TEXMEM] system memory available {} MiB: texture budget back up to {} MiB", available / MiB(1), memory_budget / MiB(1));
    }
}

void VKTextureCache::cleanup() {
    for (auto &entry : textures) {
        if (entry.texture.image)
            entry.texture.destroy();
        entry.image_bytes = 0;
    }
    cached_bytes = 0;

    for (auto &sampler : samplers)
        state.device.destroy(sampler);
    samplers.clear();

    for (auto &staging : staging_buffers) {
        staging.buffer.destroy();
        staging.waiting_fence = nullptr;
        staging.scene_timestamp = ~0;
        staging.frame_timestamp = ~0;
    }

    staging_idx = 0;
    last_waited_scene = 0;
    current_texture = nullptr;
    gxm_texture = nullptr;
    cmd_buffer = nullptr;
    is_texture_transfer_ready = false;
}

void sync_texture(VKContext &context, MemState &mem, std::size_t index, SceGxmTexture texture, const Config &config) {
    // why are we doing this here?
    // well textures are synced right before the draw
    // in particular, we know that the scissor is the correct one for the upcoming draw
    // and the texture copy needs to be in the correct prerender command for it to render fine
    // so start a new recording right now if the macroblock has changed
    context.check_for_macroblock_change(false);

    bool is_vertex = index >= SCE_GXM_MAX_TEXTURE_UNITS;
    if (index < context.texture_unit_ranges.size()) {
        const uint32_t address = texture.data_addr << 2;
        context.texture_unit_ranges[index] = { address, address + gxm::texture_size_first_mip(texture) };
    }

    const SceGxmTextureFormat format = gxm::get_format(texture);
    const SceGxmTextureBaseFormat base_format = gxm::get_base_format(format);
    if (gxm::is_paletted_format(base_format) && texture.palette_addr == 0) {
        LOG_WARN("Ignoring null palette texture");
        return;
    }

    if (index >= SCE_GXM_MAX_TEXTURE_UNITS) {
        // Vertex textures
        context.shader_hints.vertex_textures[index - SCE_GXM_MAX_TEXTURE_UNITS] = format;
    } else {
        context.shader_hints.fragment_textures[index] = format;
    }

    std::optional<TextureLookupResult> lookup_result = std::nullopt;

    SceGxmColorBaseFormat format_target_of_texture;

    TextureViewport texture_viewport{};

    // a 2D surface view cannot feed a cube sampler so a cube is looked up as the six face surfaces the game rendered into it
    const bool texture_is_cube = texture.texture_type() == SCE_GXM_TEXTURE_CUBE || texture.texture_type() == SCE_GXM_TEXTURE_CUBE_ARBITRARY;

    bool color_convertible = renderer::texture::convert_base_texture_format_to_base_color_format(base_format, format_target_of_texture);
    if (color_convertible && texture_is_cube) {
        lookup_result = context.state.surface_cache.retrieve_color_surfaces_as_cube(texture, format_target_of_texture);
    } else if (color_convertible) {
        // try to retrieve it from the color surface cache
        lookup_result = context.state.surface_cache.retrieve_color_surface_as_texture(texture, format_target_of_texture, &texture_viewport);
    }

    bool is_depth_surface = false;
    if (!lookup_result.has_value() && !texture_is_cube && is_depth_stencil_compatible_format(base_format, is_depth_surface)) {
        // Try to retrieve depth/stencil cache
        lookup_result = context.state.surface_cache.retrieve_depth_stencil_as_texture(texture, &texture_viewport);
    }

    if (lookup_result.has_value()) {
        if (!is_vertex)
            context.state.surface_cache.enlarge_layer(context, texture.data_addr << 2, *lookup_result);
        const bool needs_nearest = lookup_result->is_raw_bits || !context.state.texture_cache.format_supports_linear_filter(lookup_result->format);
        context.state.texture_cache.cache_and_bind_sampler(texture, needs_nearest);
    } else {
        context.state.texture_cache.current_scene = context.scene_timestamp;
        context.state.texture_cache.cache_and_bind_texture(texture, mem);
        auto &image = context.state.texture_cache.current_texture->texture;
        lookup_result = TextureLookupResult{
            image.view,
            image.layout,
            image.format
        };
    }

    const vk::ImageLayout layout = vkutil::get_underlying_layout(lookup_result->layout);
    const vk::Sampler sampler = context.state.texture_cache.get_retrieved_sampler();

    vk::DescriptorImageInfo &image_info = is_vertex
        ? context.vertex_textures[index - SCE_GXM_MAX_TEXTURE_UNITS]
        : context.fragment_textures[index];
    if (image_info.sampler != sampler || image_info.imageView != lookup_result->view) {
        image_info = vk::DescriptorImageInfo{
            .sampler = sampler,
            .imageView = lookup_result->view,
            .imageLayout = layout
        };
        // invalidate last descriptor set
        if (is_vertex)
            context.last_vert_texture_count = ~0;
        else
            context.last_frag_texture_count = ~0;
    }

    if (context.state.features.use_texture_viewport) {
        if (is_vertex) {
            context.curr_vert_ublock.set_viewport_ratio(index - SCE_GXM_MAX_TEXTURE_UNITS, texture_viewport.ratio);
            context.curr_vert_ublock.set_viewport_offset(index - SCE_GXM_MAX_TEXTURE_UNITS, texture_viewport.offset);
        } else {
            context.curr_frag_ublock.set_viewport_ratio(index, texture_viewport.ratio);
            context.curr_frag_ublock.set_viewport_offset(index, texture_viewport.offset);
        }
    }

    if (!is_vertex) {
        const uint32_t old_cast_units = context.curr_frag_ublock.cast_sampler_bits | context.curr_frag_ublock.cast_phase_bits | context.curr_frag_ublock.raw_cast_bits;
        context.curr_frag_ublock.set_cast_sampler_bit(index, lookup_result->is_typeless_cast, lookup_result->cast_phase_hi, lookup_result->is_cast_phase_view);
        context.curr_frag_ublock.set_raw_cast_bit(index, lookup_result->is_raw_bits);
        // pipelines are specialized on whether a sampled unit holds a cast
        if ((context.curr_frag_ublock.cast_sampler_bits | context.curr_frag_ublock.cast_phase_bits | context.curr_frag_ublock.raw_cast_bits) != old_cast_units)
            context.refresh_pipeline = true;
    }
}

void VKTextureCache::prepare_staging_buffer(bool is_configure) {
    assert(!is_texture_transfer_ready);
    VKContext *context = reinterpret_cast<VKContext *>(state.context);

    TextureStagingBuffer *staging_buffer = &staging_buffers[staging_idx];
    // some textures must be 16-bytes aligned, and staging_buffer->buffer.size is 16-bytes aligned
    staging_buffer->used_so_far = align(staging_buffer->used_so_far, 16);
    // we can keep using the same buffer as before if we are in the same scene and there is enough memory left
    bool use_previous_buffer = (current_scene_timestamp == staging_buffer->scene_timestamp) && (staging_buffer->buffer.size - staging_buffer->used_so_far) >= current_texture->memory_needed;

    if (!use_previous_buffer) {
        staging_idx = (staging_idx + 1) % NB_TEXTURE_STAGING_BUFFERS;
        staging_buffer = &staging_buffers[staging_idx];
    }

    // if we are not using the previous buffer, we wait if the buffer was used at least once,
    // less than MAX_FRAMES_RENDERING frames ago and we have not yet waited for its fence
    const bool need_wait = !use_previous_buffer
        && is_frame_timestamp_in_flight(staging_buffer->frame_timestamp, state.frame_timestamp)
        && staging_buffer->scene_timestamp > last_waited_scene;
    const vk::Fence current_fence = context->next_fence;

    if (need_wait) {
        if (staging_buffer->scene_timestamp == current_scene_timestamp) {
            assert(current_fence == staging_buffer->waiting_fence);
            // special case, all the staging buffer are occupied by the current scene
            // submit the command buffer and wait for it
            context->prerender_cmd.end();
            context->cmdbuffers_to_submit.push_back(context->prerender_cmd);

            vk::SubmitInfo submit_info{};
            submit_info.setCommandBuffers(context->cmdbuffers_to_submit);
            state.general_queue.submit(submit_info, current_fence);
            context->cmdbuffers_to_submit.clear();

            auto result = state.device.waitForFences(current_fence, VK_TRUE, std::numeric_limits<uint64_t>::max());
            if (result != vk::Result::eSuccess) {
                LOG_ERROR("Could not wait for fences.");
                assert(false);
                return;
            }
            state.device.resetFences(current_fence);

            // also call begin again on the prerender command
            vk::CommandBufferBeginInfo begin_info{
                .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit
            };
            context->prerender_cmd.begin(begin_info);

            // then set all buffers as unused
            for (auto &buffer : staging_buffers) {
                buffer.frame_timestamp = ~0;
                buffer.scene_timestamp = ~0;
            }
        } else {
            // wait for the fence, but don't reset it
            auto result = state.device.waitForFences(staging_buffer->waiting_fence, VK_TRUE, std::numeric_limits<uint64_t>::max());
            if (result != vk::Result::eSuccess) {
                LOG_ERROR("Could not wait for fences.");
                assert(false);
                return;
            }
            last_waited_scene = staging_buffer->scene_timestamp;
        }
    }

    // then we can use the buffer
    cmd_buffer = context->prerender_cmd;
    if (!use_previous_buffer) {
        staging_buffer->scene_timestamp = current_scene_timestamp;
        staging_buffer->frame_timestamp = state.frame_timestamp;
        staging_buffer->waiting_fence = current_fence;
        staging_buffer->used_so_far = 0;

        if (staging_buffer->buffer.size < current_texture->memory_needed) {
            // we need to create a bigger buffer
            // destroy the previous one if there is, no need to defer destroy it as we know it is no longer being used
            staging_buffer->buffer.destroy();

            staging_buffer->buffer.size = current_texture->memory_needed;
            staging_buffer->buffer.init_buffer(vk::BufferUsageFlagBits::eTransferSrc, vkutil::vma_mapped_alloc);
        }
    }

    // now the transition
    vk::ImageSubresourceRange range{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .baseMipLevel = 0,
        .levelCount = current_texture->mip_count,
        .baseArrayLayer = 0,
        .layerCount = current_texture->is_cube ? 6U : 1U
    };

    // if this is done during configure, layout is undefined, otherwise it is shader read only
    if (is_configure)
        vkutil::transition_image_layout(cmd_buffer, current_texture->texture.image, vkutil::ImageLayout::Undefined, vkutil::ImageLayout::TransferDst, range);
    else
        vkutil::transition_image_layout_discard(cmd_buffer, current_texture->texture.image, vkutil::ImageLayout::SampledImage, vkutil::ImageLayout::TransferDst, range);

    is_texture_transfer_ready = true;
}

bool VKTextureCache::init(const bool hashless_texture_cache, const fs::path &texture_folder, const std::string_view game_id) {
    // set a limit to the number of samplers which can be allocated at the same time
    const size_t max_sampler_used = std::min(state.physical_device_properties.limits.maxSamplerAllocationCount / 2, 512U);

    TextureCache::init(hashless_texture_cache, texture_folder, game_id, max_sampler_used);
    backend = Backend::Vulkan;

    samplers.resize(max_sampler_used);

    // check for linear filtering on depth support
    const vk::FormatProperties depth_linear = state.physical_device.getFormatProperties(state.deep_stencil_use);
    const vk::FormatProperties x8d24_support = state.physical_device.getFormatProperties(vk::Format::eX8D24UnormPack32);
    support_depth_linear_filtering = static_cast<bool>(depth_linear.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear);
    support_x8d24 = static_cast<bool>(x8d24_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eDepthStencilAttachment);

    // other format
    const vk::FormatProperties e5rgb9_support = state.physical_device.getFormatProperties(vk::Format::eE5B9G9R9UfloatPack32);
    const vk::FormatProperties a2rgb10_support = state.physical_device.getFormatProperties(vk::Format::eA2R10G10B10UnormPack32);
    support_e5rgb9 = static_cast<bool>(e5rgb9_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImage);
    support_a2rgb10 = static_cast<bool>(a2rgb10_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImage);

    // powerVR only
    const vk::FormatProperties pvrt_support = state.physical_device.getFormatProperties(vk::Format::ePvrtc12BppUnormBlockIMG);
    support_pvrt = static_cast<bool>(pvrt_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImage);

    // check for dxt support
    const vk::FormatProperties dxt_support = state.physical_device.getFormatProperties(vk::Format::eBc1RgbaSrgbBlock);
    // support_dxt might have already been set by the bcn patch on android
    support_dxt |= static_cast<bool>(dxt_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImage);

    // check for astc support
    const vk::FormatProperties astc_support = state.physical_device.getFormatProperties(vk::Format::eAstc4x4SrgbBlock);
    support_astc = static_cast<bool>(astc_support.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImage);

    bc1_as_astc = !support_dxt && format_supports_sampled_image(vk::Format::eAstc4x4UnormBlock) && format_supports_sampled_image(vk::Format::eAstc4x4SrgbBlock);

    // ETC1 is a subset of ETC2 the same check as configure_texture's
    support_etc = format_supports_sampled_image(vk::Format::eEtc2R8G8B8UnormBlock);

    // an integrated GPU can report only a small carve-out as device local while its images can also live in system memory
    vk::DeviceSize heap_size = 0;
    for (uint32_t i = 0; i < state.physical_device_memory.memoryHeapCount; i++)
        heap_size = std::max(heap_size, state.physical_device_memory.memoryHeaps[i].size);
    const bool low_memory = mem_diag::low_memory_device();
    budget_floor = low_memory ? MiB(128) : MiB(256);
    memory_budget = std::clamp<vk::DeviceSize>(heap_size / (low_memory ? 16 : 4), budget_floor, GiB(2));
    default_budget = memory_budget;
    LOG_INFO("Texture cache budget: {} MiB (largest memory heap {} MiB{})", memory_budget / MiB(1), heap_size / MiB(1), low_memory ? ", low-memory device" : "");

    return true;
}

void VKTextureCache::select(size_t index, const SceGxmTexture &texture) {
    current_texture = &textures[index];
    is_texture_transfer_ready = false;
    if (state.context)
        last_use_timestamp[index] = state.frame_timestamp;
}

static vk::Format linear_to_srgb(const vk::Format format) {
    switch (format) {
    case vk::Format::eR8Unorm:
        return vk::Format::eR8Srgb;
    case vk::Format::eR8G8Unorm:
        return vk::Format::eR8G8Srgb;
    case vk::Format::eR8G8B8A8Unorm:
        return vk::Format::eR8G8B8A8Srgb;
    case vk::Format::eBc1RgbaUnormBlock:
        return vk::Format::eBc1RgbaSrgbBlock;
    case vk::Format::eBc2UnormBlock:
        return vk::Format::eBc2SrgbBlock;
    case vk::Format::eBc3UnormBlock:
        return vk::Format::eBc3SrgbBlock;
    case vk::Format::eBc7UnormBlock:
        return vk::Format::eBc7SrgbBlock;
    case vk::Format::eEtc2R8G8B8UnormBlock:
        return vk::Format::eEtc2R8G8B8SrgbBlock;
    default: {
        LOG_WARN_ONCE("Trying to use gamma correction with non-compatible format {}", vk::to_string(format));
        return format;
    }
    }
}

static vk::Format bcn_to_rgba8(const vk::Format format) {
    switch (format) {
    case vk::Format::eBc4UnormBlock:
        return vk::Format::eR8Unorm;
    case vk::Format::eBc4SnormBlock:
        return vk::Format::eR8Snorm;
    case vk::Format::eBc5UnormBlock:
        return vk::Format::eR8G8Unorm;
    case vk::Format::eBc5SnormBlock:
        return vk::Format::eR8G8Snorm;
    default:
        // BC1/2/3
        return vk::Format::eR8G8B8A8Unorm;
    }
}

// get an upper bound on the amount of memory needed to upload this texture
// the bound is only for one face and the base mip
static uint32_t get_image_memory_upper_bound(const SceGxmTexture &gxm_texture, const vk::Format vk_format, const SceGxmTextureBaseFormat base_format) {
    // we only want an upper bound, it doesn't matter if because of some conversions we later get the width instead of the stride
    // aligning to 8 takes care of the default stride values
    uint32_t stride = std::max(next_power_of_two(gxm::get_width(gxm_texture)), 8U);
    uint32_t height = std::max(next_power_of_two(gxm::get_height(gxm_texture)), 8U);

    if (gxm_texture.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED) {
        const uint32_t bpp = (gxm::bits_per_pixel(base_format) + 7) / 8;
        // the max is to handle the case of P4 textures
        stride = std::max<uint32_t>(stride, gxm::get_stride_in_bytes(gxm_texture) / bpp);
    }

    return ((stride * height) / vk::texelsPerBlock(vk_format)) * vk::blockSize(vk_format);
}

void VKTextureCache::configure_texture(const SceGxmTexture &gxm_texture) {
    const SceGxmTextureFormat format = gxm::get_format(gxm_texture);
    const SceGxmTextureBaseFormat base_format = gxm::get_base_format(format);

    const vk::ComponentMapping swizzle = texture::translate_swizzle(format);

    const bool is_cube = (gxm_texture.texture_type() == SCE_GXM_TEXTURE_CUBE || gxm_texture.texture_type() == SCE_GXM_TEXTURE_CUBE_ARBITRARY);

    uint32_t width = gxm::get_width(gxm_texture);
    uint32_t height = gxm::get_height(gxm_texture);

    uint16_t mip_count = renderer::texture::get_upload_mip(gxm_texture.true_mip_count(), width, height);

    vk::Format vk_format = texture::translate_format(base_format);
    if (gxm::is_bcn_format(base_format) && !support_dxt)
        // texture will be decompressed
        vk_format = bcn_to_rgba8(vk_format);
    if (gxm::is_etc_format(base_format) && !support_etc)
        // texture will be decompressed
        vk_format = vk::Format::eR8G8B8A8Unorm;
    if (gxm_texture.gamma_mode)
        vk_format = linear_to_srgb(vk_format);
    if (current_info->as_astc)
        vk_format = gxm_texture.gamma_mode ? vk::Format::eAstc4x4SrgbBlock : vk::Format::eAstc4x4UnormBlock;

    if (vk_format != vk::Format::eUndefined && !format_supports_sampled_image(vk_format)) {
        vk::Format fallback = texture::translate_format(base_format);
        if (gxm::is_bcn_format(base_format) && !support_dxt)
            fallback = bcn_to_rgba8(fallback);
        if (fallback != vk_format && format_supports_sampled_image(fallback)) {
            LOG_WARN_ONCE("Texture format {} is not sampleable on this GPU - using {} instead (sRGB decode dropped)", vk::to_string(vk_format), vk::to_string(fallback));
            vk_format = fallback;
        } else {
            const auto raw = std::bit_cast<std::array<uint32_t, 4>>(gxm_texture);
            LOG_ERROR("Texture format {} (base 0x{:X}) is not sampleable on this GPU and has no direct fallback - substituting RGBA8; raw words {:08X} {:08X} {:08X} {:08X}", vk::to_string(vk_format), fmt::underlying(base_format), raw[0], raw[1], raw[2], raw[3]);
            vk_format = gxm_texture.gamma_mode ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm;
        }
    }

    // Refuse to hand the gfx driver anything out of range and instead substitute safe values
    {
        const uint32_t max_dim = 16384; // conservative floor of maxImageDimension2D across our GPUs
        const bool format_invalid = (vk_format == vk::Format::eUndefined);
        const bool dims_invalid = (width == 0) || (height == 0) || (width > max_dim) || (height > max_dim);
        const uint32_t max_mips_allowed = static_cast<uint32_t>(std::bit_width(std::max(std::max(width, 1u), std::max(height, 1u))));
        const bool mips_invalid = (mip_count == 0) || (mip_count > max_mips_allowed);
        if (format_invalid || dims_invalid || mips_invalid) {
            const auto raw = std::bit_cast<std::array<uint32_t, 4>>(gxm_texture);
            LOG_ERROR("Refusing degenerate texture image: {}x{} mips {} format {} (base 0x{:X} type 0x{:X} cube {}) raw words {:08X} {:08X} {:08X} {:08X} - substituting a safe placeholder",
                width, height, mip_count, vk::to_string(vk_format), fmt::underlying(base_format),
                fmt::underlying(gxm_texture.texture_type()), is_cube, raw[0], raw[1], raw[2], raw[3]);
            if (format_invalid)
                vk_format = vk::Format::eR8G8B8A8Unorm;
            width = std::clamp(width, 1u, max_dim);
            height = std::clamp(height, 1u, max_dim);
            const uint32_t max_mips_fixed = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
            mip_count = static_cast<uint16_t>(std::clamp<uint32_t>(mip_count, 1u, max_mips_fixed));
        }
    }

    current_texture->mip_count = mip_count;
    current_texture->is_cube = is_cube;
    uint32_t memory_needed = get_image_memory_upper_bound(gxm_texture, vk_format, base_format);
    if (mip_count > 1)
        // using mips, the overall memory needed will be 4/3 of the base memory
        // round up to 3/2
        memory_needed += memory_needed / 2;
    if (mip_count > 1 && vk::texelsPerBlock(vk_format) > 1)
        memory_needed += 2 * vk::blockSize(vk_format);
    if (is_cube)
        memory_needed *= 6;
    current_texture->memory_needed = align(memory_needed, 16);
    vkutil::Image &image = current_texture->texture;

    // In case the cache is full, no need to put the previous image in the destroy queue
    // because of texture importation, we must be careful when destroying an image
    release_image(*current_texture);

    // manually initialize the image
    image.width = width;
    image.height = height;
    image.format = vk_format;

    // create image
    vk::ImageCreateInfo image_info{
        .flags = is_cube ? vk::ImageCreateFlagBits::eCubeCompatible : vk::ImageCreateFlags(),
        .imageType = vk::ImageType::e2D,
        .format = vk_format,
        .extent = vk::Extent3D{
            .width = width,
            .height = height,
            .depth = 1 },
        .mipLevels = mip_count,
        .arrayLayers = is_cube ? 6U : 1U,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
        .sharingMode = vk::SharingMode::eExclusive,
        .initialLayout = vk::ImageLayout::eUndefined,
    };

    create_image(image_info);

    // create image view
    vk::ImageSubresourceRange range{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .baseMipLevel = 0,
        .levelCount = mip_count,
        .baseArrayLayer = 0,
        .layerCount = is_cube ? 6U : 1U
    };

    vk::ImageViewCreateInfo view_info{
        .image = image.image,
        .viewType = is_cube ? vk::ImageViewType::eCube : vk::ImageViewType::e2D,
        .format = vk_format,
        .components = swizzle,
        .subresourceRange = range
    };
    image.view = state.device.createImageView(view_info);

    if (!gxm_texture.normalize_mode)
        LOG_ERROR("Unhandled unnormalized texture, please report it to the developers");

    prepare_staging_buffer(true);
}

// add an alpha channel to u8u8u8 textures
static void *add_alpha_channel(const void *pixels, const uint32_t width, const uint32_t height, std::vector<uint8_t> &data) {
    data.resize(width * height * 4);

    const uint8_t *src = static_cast<const uint8_t *>(pixels);
    uint8_t *dst = data.data();
    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            // set 1.0 as the alpha channel
            dst[3] = 255;

            src += 3;
            dst += 4;
        }
    }

    return data.data();
}

void VKTextureCache::upload_texture_impl(SceGxmTextureBaseFormat base_format, uint32_t width, uint32_t height,
    uint32_t mip_index, const void *pixels, int face, uint32_t pixels_per_stride) {
    if (!is_texture_transfer_ready)
        prepare_staging_buffer();

    vkutil::Image &image = current_texture->texture;
    TextureStagingBuffer &staging_buffer = staging_buffers[staging_idx];

    if (face > 0)
        face--;

    if (pixels_per_stride == 0)
        pixels_per_stride = width;

    const void *text_data = pixels;
    std::vector<uint8_t> temp_data;
    if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8 || base_format == SCE_GXM_TEXTURE_BASE_FORMAT_S8S8S8) {
        text_data = add_alpha_channel(pixels, pixels_per_stride, height, temp_data);
        base_format = (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8) ? SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8 : SCE_GXM_TEXTURE_BASE_FORMAT_S8S8S8S8;
    }

    vk::DeviceSize upload_size;
    uint32_t buffer_height = height;
    if (gxm::is_bcn_format(base_format) || (gxm::is_etc_format(base_format) && support_etc)) {
        upload_size = renderer::texture::get_compressed_size(base_format, pixels_per_stride, height);
        pixels_per_stride = align(pixels_per_stride, 4);
        buffer_height = align(buffer_height, 4);
    } else if (renderer::texture::is_astc_format(base_format)) {
        upload_size = renderer::texture::get_compressed_size(base_format, pixels_per_stride, height);
        const uint32_t block_height = gxm::get_block_size(base_format).second;
        // align can only be used with powers of 2 (not necessarily the case here)
        buffer_height = (buffer_height + block_height - 1) / block_height * block_height;
    } else {
        size_t bpp = gxm::bits_per_pixel(base_format);
        size_t bytes_per_pixel = (bpp + 7) >> 3;
        upload_size = pixels_per_stride * height * bytes_per_pixel;
    }

    if (staging_buffer.used_so_far + upload_size > staging_buffer.buffer.size) {
        LOG_ERROR("Staging buffer size left ({}) is too small for texture size {}!", staging_buffer.buffer.size - staging_buffer.used_so_far, upload_size);
        return;
    }

    memcpy(static_cast<uint8_t *>(staging_buffer.buffer.mapped_data) + staging_buffer.used_so_far, text_data, upload_size);

    vk::ImageSubresourceLayers layer{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = mip_index,
        .baseArrayLayer = static_cast<uint32_t>(face),
        .layerCount = 1
    };
    vk::BufferImageCopy region{
        .bufferOffset = staging_buffer.used_so_far,
        .bufferRowLength = pixels_per_stride,
        .bufferImageHeight = buffer_height,
        .imageSubresource = layer,
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { width, height, 1 }
    };
    cmd_buffer.copyBufferToImage(staging_buffer.buffer.buffer, image.image, vk::ImageLayout::eTransferDstOptimal, region);
    staging_buffer.used_so_far += upload_size;
}

void VKTextureCache::upload_done() {
    if (!is_texture_transfer_ready) {
        LOG_ERROR_ONCE("Texture upload produced no data (see preceding texture errors) - skipping layout transition");
        return;
    }

    // transition the texture back to read only
    vk::ImageSubresourceRange range{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .baseMipLevel = 0,
        .levelCount = current_texture->mip_count,
        .baseArrayLayer = 0,
        .layerCount = current_texture->is_cube ? 6U : 1U
    };
    vkutil::transition_image_layout(cmd_buffer, current_texture->texture.image, vkutil::ImageLayout::TransferDst, vkutil::ImageLayout::SampledImage, range);
    current_texture->texture.layout = vkutil::ImageLayout::SampledImage;
    // this should not be necessary
    cmd_buffer = nullptr;
    is_texture_transfer_ready = false;
}

bool VKTextureCache::format_supports_sampled_image(vk::Format format) {
    auto it = sampled_image_support_cache.find(static_cast<VkFormat>(format));
    if (it != sampled_image_support_cache.end())
        return it->second;
    const vk::FormatProperties props = state.physical_device.getFormatProperties(format);
    constexpr vk::FormatFeatureFlags needed = vk::FormatFeatureFlagBits::eSampledImage | vk::FormatFeatureFlagBits::eTransferDst;
    const bool supported = (props.optimalTilingFeatures & needed) == needed;
    sampled_image_support_cache[static_cast<VkFormat>(format)] = supported;
    return supported;
}

bool VKTextureCache::format_supports_linear_filter(vk::Format format) {
    auto it = linear_filter_support_cache.find(static_cast<VkFormat>(format));
    if (it != linear_filter_support_cache.end())
        return it->second;
    const vk::FormatProperties props = state.physical_device.getFormatProperties(format);
    const bool supported = static_cast<bool>(props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear);
    linear_filter_support_cache[static_cast<VkFormat>(format)] = supported;
    if (!supported)
        LOG_INFO("format {} lacks linear-filter support: samplers for it will use nearest", vk::to_string(format));
    return supported;
}

bool VKTextureCache::texture_supports_linear_filter() {
    return format_supports_linear_filter(current_texture->texture.format);
}

void VKTextureCache::configure_sampler(size_t index, const SceGxmTexture &texture, bool no_linear) {
    vk::Sampler &sampler = samplers[index];
    if (sampler) {
        // the previous one has not been used for a while, we can destroy it
        state.device.destroy(sampler);
    }

    // linear strided textures use the mag filter as the min filter too
    const bool is_linear_strided = texture.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED;

    const SceGxmTextureAddrMode uaddr = static_cast<SceGxmTextureAddrMode>(texture.uaddr_mode);
    const SceGxmTextureAddrMode vaddr = static_cast<SceGxmTextureAddrMode>(texture.vaddr_mode);
    // Note: I don't know what to do with the MIPMAP version of SceGxmTextureFilter
    SceGxmTextureFilter mag_filter = static_cast<SceGxmTextureFilter>(texture.mag_filter);
    SceGxmTextureFilter min_filter = is_linear_strided ? mag_filter : static_cast<SceGxmTextureFilter>(texture.min_filter);

    if (no_linear) {
        min_filter = SCE_GXM_TEXTURE_FILTER_POINT;
        mag_filter = SCE_GXM_TEXTURE_FILTER_POINT;
    }

    // create sampler
    vk::SamplerCreateInfo sampler_info{
        .magFilter = texture::translate_filter(mag_filter),
        .minFilter = texture::translate_filter(min_filter),
        .mipmapMode = texture.mip_filter && !no_linear ? vk::SamplerMipmapMode::eLinear : vk::SamplerMipmapMode::eNearest,
        .addressModeU = texture::translate_address_mode(uaddr),
        .addressModeV = texture::translate_address_mode(vaddr),
        .addressModeW = vk::SamplerAddressMode::eRepeat,
        .mipLodBias = (static_cast<float>(texture.lod_bias) - 31.f) / 8.f,
        .maxAnisotropy = static_cast<float>(anisotropic_filtering),
        .compareEnable = VK_FALSE,
        .minLod = static_cast<float>(texture.true_lod_min()),
        .maxLod = VK_LOD_CLAMP_NONE,
        .unnormalizedCoordinates = VK_FALSE,
    };

    // when using nearest filter, disable anisotropy as the pixels can contain data other than color
    // a single-level texture is often data too and anisotropy only helps mipmapped textures
    sampler_info.anisotropyEnable = (anisotropic_filtering > 1) && texture.true_mip_count() > 1
        && (sampler_info.magFilter != vk::Filter::eNearest || sampler_info.minFilter != vk::Filter::eNearest);

    sampler = state.device.createSampler(sampler_info);
}

void VKTextureCache::import_configure_impl(SceGxmTextureBaseFormat base_format, uint32_t width, uint32_t height, bool is_srgb, uint16_t nb_components, uint16_t mipcount, bool swap_rb) {
    uint32_t texture_size;
    if (renderer::texture::is_astc_format(base_format)) {
        texture_size = renderer::texture::get_compressed_size(base_format, width, height);
    } else {
        const size_t bpp = gxm::bits_per_pixel(base_format);
        texture_size = static_cast<uint32_t>((align(width, 4) * align(height, 4) * bpp) / 8);
    }
    current_texture->memory_needed = align(texture_size, 16);

    current_texture->mip_count = mipcount;
    if (mipcount > 1)
        current_texture->memory_needed += current_texture->memory_needed / 2;

    const bool is_cube = current_info->texture.texture_type() == SCE_GXM_TEXTURE_CUBE || current_info->texture.texture_type() == SCE_GXM_TEXTURE_CUBE_ARBITRARY;
    current_texture->is_cube = is_cube;
    if (is_cube)
        current_texture->memory_needed *= 6;

    vkutil::Image &image = current_texture->texture;
    // In case the cache is full, no need to put the previous image in the destroy queue
    // because of texture importation, we must be careful when destroying an image
    release_image(*current_texture);

    vk::Format vk_format = texture::translate_format(base_format);
    if (is_srgb)
        vk_format = linear_to_srgb(vk_format);

    // manually initialize the image
    image.width = width;
    image.height = height;
    image.format = vk_format;

    // create image
    vk::ImageCreateInfo image_info{
        .flags = is_cube ? vk::ImageCreateFlagBits::eCubeCompatible : vk::ImageCreateFlags(),
        .imageType = vk::ImageType::e2D,
        .format = vk_format,
        .extent = vk::Extent3D{
            .width = width,
            .height = height,
            .depth = 1 },
        .mipLevels = mipcount,
        .arrayLayers = is_cube ? 6U : 1U,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
        .sharingMode = vk::SharingMode::eExclusive,
        .initialLayout = vk::ImageLayout::eUndefined,
    };

    create_image(image_info);

    // create image view
    vk::ImageSubresourceRange range{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .baseMipLevel = 0,
        .levelCount = mipcount,
        .baseArrayLayer = 0,
        .layerCount = is_cube ? 6U : 1U
    };

    vk::ComponentMapping swizzle{ vk::ComponentSwizzle::eR, vk::ComponentSwizzle::eG, vk::ComponentSwizzle::eB, vk::ComponentSwizzle::eA };
    if (nb_components == 3) {
        swizzle.a = vk::ComponentSwizzle::eOne;
    } else if (nb_components <= 2) {
        // use the real swizzle
        swizzle = texture::translate_swizzle(gxm::get_format(current_info->texture));
    }

    // u5u6u5 is stored as bgr in vulkan
    if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_U5U6U5) {
        swap_rb = !swap_rb;
    }

    // this format is stored as abgr in vulkan
    if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_U4U4U4U4) {
        std::swap(swizzle.r, swizzle.a);
        std::swap(swizzle.g, swizzle.b);
    }

    if (swap_rb)
        std::swap(swizzle.r, swizzle.b);

    vk::ImageViewCreateInfo view_info{
        .image = image.image,
        .viewType = is_cube ? vk::ImageViewType::eCube : vk::ImageViewType::e2D,
        .format = vk_format,
        .components = swizzle,
        .subresourceRange = range
    };
    image.view = state.device.createImageView(view_info);

    prepare_staging_buffer(true);
}

} // namespace renderer::vulkan
