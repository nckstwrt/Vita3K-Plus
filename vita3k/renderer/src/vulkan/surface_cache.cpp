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

#include <renderer/vulkan/surface_cache.h>

#include <gxm/functions.h>
#include <renderer/vulkan/functions.h>
#include <renderer/vulkan/gxm_to_vulkan.h>
#include <renderer/vulkan/state.h>
#include <renderer/vulkan/types.h>
#include <vkutil/vkutil.h>

#include <vulkan/vulkan_format_traits.hpp>

#include <atomic>
#include <cmath>
#include <cstring>
#include <mem/functions.h>
#include <util/align.h>
#include <util/log.h>
#include <util/vector_utils.h>

static constexpr bool sync_fully_rendered_small_linear = true;
static constexpr uint32_t SMALL_LINEAR_SURFACE_LIMIT = 512;
// Double Buffer keeps a GPU-side mirror of guest memory (i.e. a write-back made for a CPU reader must also copy the mirror back)
static constexpr bool DOUBLE_BUFFER_IMMEDIATE_COPY_BACK = true;

extern "C" {
#include <libswscale/swscale.h>
}

namespace renderer::vulkan {
thread_local bool surface_sync_internal_write = false;
std::atomic<uint32_t> f10_sync_count{ 0 };
std::atomic<uint32_t> f10_skip_count{ 0 };
std::atomic<uint64_t> f10_repack_us{ 0 };
} // namespace renderer::vulkan

static bool format_support_surface_sync(SceGxmColorBaseFormat format) {
    // U2F10F10F10 (emulated with RGBA16F) is converted back by pack_rgba16f_to_u2f10f10f10;
    // games CPU-read such surfaces (e.g. Sonic Transformed's 4x4 auto-exposure measurement)
    return true;
}

static bool format_support_swizzle(SceGxmColorBaseFormat format) {
    // do we support something more than the identity swizzle
    // for now we do not support any texture whose component size
    // are all not the same or not a multiple of a byte
    return format != SCE_GXM_COLOR_BASE_FORMAT_U2F10F10F10
        && format != SCE_GXM_COLOR_BASE_FORMAT_U2U10U10U10
        && format != SCE_GXM_COLOR_BASE_FORMAT_U4U4U4U4
        && format != SCE_GXM_COLOR_BASE_FORMAT_U1U5U5U5
        && format != SCE_GXM_COLOR_BASE_FORMAT_SE5M9M9M9
        && format != SCE_GXM_COLOR_BASE_FORMAT_F11F11F10
        && format != SCE_GXM_COLOR_BASE_FORMAT_U5U6U5;
}

static bool format_need_additional_memory(SceGxmColorBaseFormat format) {
    // we are using 4-component surfaces to emulate them
    // so we can't simply use the allocated memory for them
    return format == SCE_GXM_COLOR_BASE_FORMAT_U8U8U8;
}

namespace renderer::vulkan {

static bool is_small_writeback_surface(const SurfaceTiling tiling, const uint32_t width, const uint32_t height) {
    return sync_fully_rendered_small_linear && (tiling == SurfaceTiling::Linear || tiling == SurfaceTiling::Tiled)
        && width <= SMALL_LINEAR_SURFACE_LIMIT && height <= SMALL_LINEAR_SURFACE_LIMIT;
}

static bool surface_sync_needs_u4u4u4u4_repack(const ColorSurfaceCacheInfo &surface) {
    return surface.format == SCE_GXM_COLOR_BASE_FORMAT_U4U4U4U4
        && (surface.texture.format == vk::Format::eR8G8B8A8Unorm
            || surface.texture.format == vk::Format::eR8G8B8A8Srgb);
}

static uint8_t unorm8_to_unorm4(uint8_t value) {
    return static_cast<uint8_t>((static_cast<uint32_t>(value) * 15 + 127) / 255);
}

// R4G4B4A4_UNORM_PACK16 stores R in bits 12..15 and A in bits 0..3.
static uint32_t r4g4b4a4_shift(vk::ComponentSwizzle component) {
    switch (component) {
    case vk::ComponentSwizzle::eR:
        return 12;
    case vk::ComponentSwizzle::eG:
        return 8;
    case vk::ComponentSwizzle::eB:
        return 4;
    default:
        return 0;
    }
}

static void pack_rgba8_to_r4g4b4a4(uint8_t *dst, const uint8_t *src, uint32_t pixel_stride, uint32_t width, uint32_t height, const vk::ComponentMapping &swizzle) {
    const uint32_t shift_r = r4g4b4a4_shift(swizzle.r);
    const uint32_t shift_g = r4g4b4a4_shift(swizzle.g);
    const uint32_t shift_b = r4g4b4a4_shift(swizzle.b);
    const uint32_t shift_a = r4g4b4a4_shift(swizzle.a);

    for (uint32_t y = 0; y < height; y++) {
        uint16_t *dst_row = reinterpret_cast<uint16_t *>(dst + y * pixel_stride * sizeof(uint16_t));
        const uint8_t *src_row = src + y * pixel_stride * 4;

        for (uint32_t x = 0; x < width; x++) {
            const uint32_t r = unorm8_to_unorm4(src_row[x * 4 + 0]);
            const uint32_t g = unorm8_to_unorm4(src_row[x * 4 + 1]);
            const uint32_t b = unorm8_to_unorm4(src_row[x * 4 + 2]);
            const uint32_t a = unorm8_to_unorm4(src_row[x * 4 + 3]);

            dst_row[x] = static_cast<uint16_t>((r << shift_r) | (g << shift_g) | (b << shift_b) | (a << shift_a));
        }
    }
}

static bool surface_sync_needs_f10_repack(const ColorSurfaceCacheInfo &surface) {
    return surface.format == SCE_GXM_COLOR_BASE_FORMAT_U2F10F10F10 && surface.texture.format == vk::Format::eR16G16B16A16Sfloat;
}

static bool surface_sync_needs_se5_repack(const ColorSurfaceCacheInfo &surface) {
    return surface.format == SCE_GXM_COLOR_BASE_FORMAT_SE5M9M9M9 && surface.texture.format == vk::Format::eR16G16B16A16Sfloat;
}

// F16 (s1e5m10) -> unsigned F10 (e5m5)
static inline uint32_t half_to_f10(uint32_t h) {
    // branchless: subtracting the sign bit yields an all-ones mask for positives, 0 for negatives
    return ((h >> 5) & 0x3FF) & (((h >> 15) & 1) - 1);
}

// F16 alpha -> 2-bit unorm, rounding to the nearest of {0, 1/3, 2/3, 1}.
static inline uint32_t half_to_unorm2(uint32_t h) {
    if (h & 0x8000)
        return 0;
    return (h >= 0x3AAB) ? 3 : (h >= 0x3800) ? 2
        : (h >= 0x3155)                      ? 1
                                             : 0;
}

static inline float half_to_float_unsigned(uint32_t h) {
    if (h & 0x8000)
        return 0.0f;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    if (exp == 31)
        return man ? 0.0f : 65504.0f;
    if (exp == 0)
        return static_cast<float>(man) * (1.0f / (1 << 24));
    const uint32_t f32 = ((exp + 112) << 23) | (man << 13);
    float result;
    memcpy(&result, &f32, sizeof(result));
    return result;
}

static inline uint32_t pack_rgb9e5(float r, float g, float b) {
    constexpr float max_rgb9e5 = 65408.0f;
    r = std::min(r, max_rgb9e5);
    g = std::min(g, max_rgb9e5);
    b = std::min(b, max_rgb9e5);
    const float maxc = std::max(r, std::max(g, b));
    if (maxc <= 0.0f)
        return 0;
    uint32_t max_bits;
    memcpy(&max_bits, &maxc, sizeof(max_bits));
    int exp_shared = std::max(-16, static_cast<int>(max_bits >> 23) - 127) + 1 + 15;
    // scale = 2^(exp_shared - 15 - 9), always a normal float here (exp_shared is in [0, 31])
    uint32_t scale_bits = static_cast<uint32_t>(exp_shared - 24 + 127) << 23;
    float scale;
    memcpy(&scale, &scale_bits, sizeof(scale));
    if (static_cast<uint32_t>(maxc / scale + 0.5f) == 512) {
        exp_shared += 1;
        scale *= 2.0f;
    }
    const uint32_t rs = std::min(511u, static_cast<uint32_t>(r / scale + 0.5f));
    const uint32_t gs = std::min(511u, static_cast<uint32_t>(g / scale + 0.5f));
    const uint32_t bs = std::min(511u, static_cast<uint32_t>(b / scale + 0.5f));
    return rs | (gs << 9) | (bs << 18) | (static_cast<uint32_t>(exp_shared) << 27);
}

static void pack_rgba16f_to_se5m9m9m9(uint8_t *dst, const uint8_t *src, uint32_t pixel_stride, uint32_t height) {
    const uint32_t count = pixel_stride * height;
    uint32_t *dst_px = reinterpret_cast<uint32_t *>(dst);
    const uint64_t *src_px = reinterpret_cast<const uint64_t *>(src);

    for (uint32_t i = 0; i < count; i++) {
        const uint64_t v = src_px[i];
        const float r = half_to_float_unsigned(static_cast<uint32_t>(v) & 0xFFFF);
        const float g = half_to_float_unsigned(static_cast<uint32_t>(v >> 16) & 0xFFFF);
        const float b = half_to_float_unsigned(static_cast<uint32_t>(v >> 32) & 0xFFFF);
        dst_px[i] = pack_rgb9e5(r, g, b);
    }
}

static void pack_rgba16f_to_u2f10f10f10(uint8_t *dst, const uint8_t *src, uint32_t pixel_stride, uint32_t height) {
    const uint32_t count = pixel_stride * height;
    uint32_t *dst_px = reinterpret_cast<uint32_t *>(dst);
    const uint64_t *src_px = reinterpret_cast<const uint64_t *>(src);

    for (uint32_t i = 0; i < count; i++) {
        const uint64_t v = src_px[i];
        const uint32_t r = half_to_f10(static_cast<uint32_t>(v) & 0xFFFF);
        const uint32_t g = half_to_f10(static_cast<uint32_t>(v >> 16) & 0xFFFF);
        const uint32_t b = half_to_f10(static_cast<uint32_t>(v >> 32) & 0xFFFF);
        const uint32_t a = half_to_unorm2(static_cast<uint32_t>(v >> 48));

        dst_px[i] = r | (g << 10) | (b << 20) | (a << 30);
    }
}

static void protect_surface(MemState &mem, ColorSurfaceCacheInfo &info) {
    const bool trap_reads = (info.tiling == SurfaceTiling::Linear
        && format_support_surface_sync(info.format));

    uint32_t addr_start = align(info.data.address(), KiB(4));
    uint32_t addr_end = align_down(info.data.address() + info.total_bytes, KiB(4));
    bool small_surface = addr_start >= addr_end;
    if (small_surface) {
        // we still need to protect something, even if it's not completely accurate
        addr_start = align_down(info.data.address(), KiB(4));
        addr_end = align(info.data.address() + info.total_bytes, KiB(4));
    }

    // Use MemPerm::None to trap both reads and writes for surfaces that support sync,
    // MemPerm::ReadOnly to trap only writes for other surfaces
    MemPerm perm = trap_reads ? MemPerm::None : MemPerm::ReadOnly;
    std::shared_ptr<bool> need_sync = trap_reads ? info.need_surface_sync : nullptr;
    // Don't track dirty for small surfaces to avoid false positives from unrelated writes
    std::shared_ptr<bool> dirty = small_surface ? nullptr : info.dirty;

    add_protect(mem, addr_start, addr_end - addr_start, perm,
        [dirty, need_sync](Address, bool write) {
            // ignore our own guest write-backs
            if (write && surface_sync_internal_write)
                return true;
            if (write && dirty) {
                *dirty = true;
                return true;
            }
            if (need_sync)
                *need_sync = true;
            return true;
        });
}

ColorSurfaceCacheInfo::~ColorSurfaceCacheInfo() {
    sws_freeContext(sws_context);
}

void VKSurfaceCache::destroy_framebuffers(vk::ImageView view) {
    vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;
    for (auto it = framebuffer_array.begin(); it != framebuffer_array.end();) {
        // if the color of depth-stencil match the one of the render_target, this won't be used anymore
        if (it->first.first == view || it->first.second == view) {
            destroy_queue.add(it->second.standard);
            destroy_queue.add(it->second.shader_interlock);
            it = framebuffer_array.erase(it);
        } else {
            it = std::next(it);
        }
    }
}

static constexpr bool record_other_surface_casts_before_scene = true;

void VKSurfaceCache::record_pending_cast(PendingCast &cast, VKContext &context) {
    const bool pre_scene = cast.info->last_scene_rendered == context.scene_timestamp && context.scene_has_drawn
        && !context.scene_macroblock_flushed;
    CastedTexture *const casted = cast.casted_index < cast.info->casted_textures.size() ? &cast.info->casted_textures[cast.casted_index] : nullptr;
    const bool own_target = last_written_surface && cast.info == last_written_surface;
    const bool other_surface = casted && last_written_surface && !own_target && context.is_recording && context.prerender_cmd;
    const bool copied_in_this_recording = casted && casted->copy_recording == context.recording_serial;
    const bool other_before_scene = record_other_surface_casts_before_scene && !pre_scene && other_surface && !copied_in_this_recording;
    if (casted)
        casted->copy_recording = context.recording_serial;
    if (pre_scene) {
        cast.record(context.prerender_cmd);
        return;
    }

    if (other_before_scene) {
        std::array<vk::ImageMemoryBarrier, 2> source_visible{};
        uint32_t barrier_count = 0;
        for (const vkutil::Image *image : { &cast.info->texture, cast.info->raw_image.get() }) {
            if (!image || !image->image)
                continue;
            source_visible[barrier_count++] = vk::ImageMemoryBarrier{
                .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eShaderRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = image->image,
                .subresourceRange = vkutil::color_subresource_range
            };
        }
        context.prerender_cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader,
            vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader, {}, {}, {},
            vk::ArrayProxy<const vk::ImageMemoryBarrier>(barrier_count, source_visible.data()));
        cast.record(context.prerender_cmd);
        return;
    }

    if (context.in_renderpass)
        context.stop_render_pass();

    vk::ImageMemoryBarrier store_visible{
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eShaderRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = cast.info->texture.image,
        .subresourceRange = vkutil::color_subresource_range
    };
    context.render_cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader,
        vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, store_visible);

    cast.record(context.render_cmd);
}

void VKSurfaceCache::refresh_casts_drawn_over(const uint64_t scene_timestamp, const int32_t x0, const int32_t y0, const int32_t x1, const int32_t y1, const bool exact_coordinates) {
    if (!last_written_surface)
        return;
    const uint32_t store_bytes = static_cast<uint32_t>(gxm::bits_per_pixel(last_written_surface->format) / 8);
    for (CastedTexture &casted : last_written_surface->casted_textures) {
        if (casted.scene_timestamp != scene_timestamp)
            continue;
        // the crop's x is counted in texels of the format read, the draw's in pixels of the surface
        const uint32_t read_bytes = static_cast<uint32_t>(gxm::bits_per_pixel(casted.format) / 8);
        bool covered = !exact_coordinates || !store_bytes || !read_bytes;
        if (!covered) {
            const int64_t cx0 = static_cast<int64_t>(casted.cropped_x) * read_bytes / store_bytes;
            const int64_t cx1 = (static_cast<int64_t>(casted.cropped_x + casted.cropped_width) * read_bytes + store_bytes - 1) / store_bytes;
            const int64_t cy0 = casted.cropped_y;
            const int64_t cy1 = static_cast<int64_t>(casted.cropped_y) + casted.cropped_height;
            covered = x0 < cx1 && cx0 < x1 && y0 < cy1 && cy0 < y1;
        }
        if (covered)
            casted.scene_timestamp = 0;
    }
}

// the parts of a rectangle of the scene's picture that were drawn since block_clock was at this value
static std::vector<vk::Rect2D> blocks_drawn_since(const VKContext &context, const uint64_t clock, const vk::Rect2D &rect, uint32_t &blocks_in_rect) {
    const VKContext::MacrotileReplay &replay = context.macrotile_replay;
    const int32_t block_width = context.render_target->macroblock_width;
    const int32_t block_height = context.render_target->macroblock_height;
    std::vector<vk::Rect2D> drawn;
    blocks_in_rect = 0;
    for (int32_t index = 0; index < replay.grid_x * replay.grid_y; index++) {
        const int32_t block_x = index / replay.grid_y * block_width;
        const int32_t block_y = index % replay.grid_y * block_height;
        const int32_t x0 = std::max(block_x, rect.offset.x);
        const int32_t y0 = std::max(block_y, rect.offset.y);
        const int32_t x1 = std::min(block_x + block_width, rect.offset.x + static_cast<int32_t>(rect.extent.width));
        const int32_t y1 = std::min(block_y + block_height, rect.offset.y + static_cast<int32_t>(rect.extent.height));
        if (x1 <= x0 || y1 <= y0)
            continue;
        blocks_in_rect++;
        if (replay.block_drawn[index] > clock)
            drawn.push_back({ { x0, y0 }, { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0) } });
    }
    return drawn;
}

void VKSurfaceCache::reset_current_target_casts() {
    if (!last_written_surface)
        return;
    for (CastedTexture &casted : last_written_surface->casted_textures)
        casted.scene_timestamp = 0;
}

void VKSurfaceCache::perform_pending_casts(VKContext &context, uint16_t vert_texture_count, uint16_t frag_texture_count) {
    if (pending_casts.empty())
        return;

    for (size_t i = 0; i < pending_casts.size();) {
        bool used = false;
        for (uint16_t unit = 0; unit < frag_texture_count && !used; unit++) {
            const vk::ImageView bound = context.fragment_textures[unit].imageView;
            used = pending_casts[i].view == bound || (pending_casts[i].alt_view && pending_casts[i].alt_view == bound);
        }
        for (uint16_t unit = 0; unit < vert_texture_count && !used; unit++) {
            const vk::ImageView bound = context.vertex_textures[unit].imageView;
            used = pending_casts[i].view == bound || (pending_casts[i].alt_view && pending_casts[i].alt_view == bound);
        }

        if (used) {
            // move it out first: the recording can itself queue new casts
            PendingCast cast = std::move(pending_casts[i]);
            pending_casts.erase(pending_casts.begin() + i);
            record_pending_cast(cast, context);
            // start over, the vector may have changed
            i = 0;
        } else {
            i++;
        }
    }
}

void VKSurfaceCache::flush_all_pending_casts() {
    if (pending_casts.empty())
        return;
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    // the vector is swapped out first: a copy can itself trigger surface operations
    std::vector<PendingCast> casts;
    casts.swap(pending_casts);
    for (auto &cast : casts)
        record_pending_cast(cast, *context);
}

void VKSurfaceCache::destroy_surface(ColorSurfaceCacheInfo &info) {
    {
        const std::lock_guard<std::mutex> lock(post_sync_mutex);
        info.generation++;
    }

    // queued casted copies may reference this surface: record them while everything is alive
    flush_all_pending_casts();

    vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;

    // don't forget to destroy in the right order
    for (auto &casted : info.casted_textures) {
        destroy_queue.add_buffer(casted.transition_buffer);
        destroy_queue.add(casted.reinterpret_view);
        destroy_queue.add(casted.alt_gamma_view);
        destroy_queue.add_image(casted.texture);
    }
    info.casted_textures.clear();

    if (info.alternate_view)
        destroy_framebuffers(info.alternate_view);
    destroy_queue.add(info.alternate_view);
    destroy_queue.add(info.reinterpret_store_view);
    destroy_queue.add(info.linear_storage_view);

    if (info.raw_image) {
        destroy_queue.add_image(*info.raw_image);
        info.raw_image.reset();
    }

    destroy_framebuffers(info.texture.view);
    destroy_queue.add_image(info.texture);

    if (info.blit_image) {
        destroy_queue.add_image(*info.blit_image);
        info.blit_image.reset();
    }
    if (info.copy_buffer) {
        destroy_queue.add_buffer(*info.copy_buffer);
        info.copy_buffer.reset();
    }
    if (info.cached_copy) {
        destroy_queue.add_buffer(*info.cached_copy);
        info.cached_copy.reset();
    }
    info.cached_copy_ready = false;
    // sized for this surface so a surface reusing the slot must not scale with it
    if (info.sws_context) {
        sws_freeContext(info.sws_context);
        info.sws_context = nullptr;
    }
    if (info.upload_buffer) {
        destroy_queue.add_buffer(*info.upload_buffer);
        info.upload_buffer.reset();
    }
    if (info.upscaled_copy) {
        destroy_queue.add_buffer(*info.upscaled_copy);
        info.upscaled_copy.reset();
    }
    info.upscaled_copy_scene = 0;
    info.drawn_viewport = vk::Extent2D();
    if (info.enlarged) {
        destroy_queue.add_image(*info.enlarged);
        info.enlarged.reset();
    }
    info.layer_depth = 0;
    info.layer_scene = 0;
    info.enlarged_scene = 0;
}

void VKSurfaceCache::destroy_surface(DepthStencilSurfaceCacheInfo &info) {
    vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;

    for (auto &read_only : info.read_surfaces) {
        destroy_queue.add_image(read_only.stencil_view);
        destroy_queue.add_image(read_only.depth_view);
    }
    info.read_surfaces.clear();
    for (auto &copy : info.stencil_copies) {
        destroy_queue.add_image(copy.image);
        destroy_queue.add_buffer(copy.staging);
    }
    info.stencil_copies.clear();
    destroy_queue.add_buffer(info.alias_staging);
    destroy_queue.add_buffer(info.upscaled_store);
    info.upscaled_store_written = false;
    if (info.pixel_depths) {
        destroy_queue.add_buffer(info.pixel_depths->buffer);
        if (info.pixel_depths->image.image)
            destroy_queue.add_image(info.pixel_depths->image);
        info.pixel_depths.reset();
    }

    destroy_queue.add(info.depth_view);
    destroy_queue.add(info.stencil_view);

    destroy_framebuffers(info.texture.view);
    destroy_queue.add_image(info.texture);

    if (info.sample_rate_copy) {
        destroy_framebuffers(info.sample_rate_copy->view);
        destroy_queue.add_image(*info.sample_rate_copy);
        info.sample_rate_copy.reset();
    }

    if (info.stored_copy) {
        destroy_queue.add(info.stored_depth_view);
        destroy_queue.add(info.stored_stencil_view);
        destroy_queue.add_image(*info.stored_copy);
        info.stored_copy.reset();
    }
    info.stored_depth_view = nullptr;
    info.stored_stencil_view = nullptr;
    info.stored_copy_current = false;
    info.texture_reads = 0;
}

VKSurfaceCache::VKSurfaceCache(VKState &state)
    : state(state) {
    color_surface_queue.init(max_surfaces_allowed);
    ds_surface_queue.init(max_surfaces_allowed);
}

void VKSurfaceCache::cleanup() {
    for (auto &[key, fb] : framebuffer_array) {
        state.device.destroy(fb.standard);
        state.device.destroy(fb.shader_interlock);
    }
    framebuffer_array.clear();

    for (auto &item : color_surface_queue.items) {
        auto &info = item.content;
        {
            const std::lock_guard<std::mutex> lock(post_sync_mutex);
            info.generation++;
        }
        for (auto &casted : info.casted_textures) {
            casted.transition_buffer.destroy();
            if (casted.reinterpret_view) {
                state.device.destroy(casted.reinterpret_view);
                casted.reinterpret_view = nullptr;
            }
            if (casted.alt_gamma_view) {
                state.device.destroy(casted.alt_gamma_view);
                casted.alt_gamma_view = nullptr;
            }
            casted.texture.destroy();
        }
        info.casted_textures.clear();

        if (info.alternate_view) {
            state.device.destroy(info.alternate_view);
            info.alternate_view = nullptr;
        }

        if (info.reinterpret_store_view) {
            state.device.destroy(info.reinterpret_store_view);
            info.reinterpret_store_view = nullptr;
        }

        if (info.blit_image)
            info.blit_image->destroy();
        if (info.copy_buffer)
            info.copy_buffer->destroy();
        if (info.cached_copy)
            info.cached_copy->destroy();
        if (info.upload_buffer)
            info.upload_buffer->destroy();
        if (info.upscaled_copy)
            info.upscaled_copy->destroy();
        if (info.enlarged)
            info.enlarged->destroy();

        info.texture.destroy();
    }

    for (auto &item : ds_surface_queue.items) {
        auto &info = item.content;
        for (auto &read_surface : info.read_surfaces) {
            read_surface.depth_view.destroy();
            read_surface.stencil_view.destroy();
        }
        info.read_surfaces.clear();
        for (auto &copy : info.stencil_copies) {
            copy.image.destroy();
            copy.staging.destroy();
        }
        info.stencil_copies.clear();

        if (info.depth_view) {
            state.device.destroy(info.depth_view);
            info.depth_view = nullptr;
        }
        if (info.stencil_view) {
            state.device.destroy(info.stencil_view);
            info.stencil_view = nullptr;
        }
        if (info.stored_copy) {
            if (info.stored_depth_view)
                state.device.destroy(info.stored_depth_view);
            if (info.stored_stencil_view)
                state.device.destroy(info.stored_stencil_view);
            info.stored_copy->destroy();
            info.stored_copy.reset();
        }
        info.upscaled_store.destroy();
        if (info.pixel_depths) {
            info.pixel_depths->buffer.destroy();
            info.pixel_depths->image.destroy();
            info.pixel_depths.reset();
        }

        info.texture.destroy();
    }

    if (reinterpret_pipeline) {
        state.device.destroy(reinterpret_pipeline);
        state.device.destroy(reinterpret_pipeline_layout);
        state.device.destroy(reinterpret_desc_layout);
        state.device.destroy(reinterpret_desc_pool);
        state.device.destroy(reinterpret_shader);
        if (reinterpret_sampler) {
            state.device.destroy(reinterpret_sampler);
            reinterpret_sampler = nullptr;
        }
        reinterpret_pipeline = nullptr;
        reinterpret_desc_sets.clear();
    }

    if (depth_alias_shader) {
        state.device.destroy(depth_alias_pipeline);
        state.device.destroy(depth_alias_pipeline_layout);
        state.device.destroy(depth_alias_desc_layout);
        state.device.destroy(depth_alias_desc_pool);
        state.device.destroy(depth_alias_shader);
        depth_alias_pipeline = nullptr;
        depth_alias_pipeline_layout = nullptr;
        depth_alias_desc_layout = nullptr;
        depth_alias_desc_pool = nullptr;
        depth_alias_desc_set = nullptr;
        depth_alias_shader = nullptr;
        depth_alias_scratch.destroy();
    }

    if (stencil_upload_shader) {
        state.device.destroy(stencil_upload_pipeline);
        state.device.destroy(stencil_upload_pipeline_layout);
        state.device.destroy(stencil_upload_desc_layout);
        state.device.destroy(stencil_upload_desc_pool);
        state.device.destroy(stencil_upload_shader);
        stencil_upload_pipeline = nullptr;
        stencil_upload_pipeline_layout = nullptr;
        stencil_upload_desc_layout = nullptr;
        stencil_upload_desc_pool = nullptr;
        stencil_upload_desc_set = nullptr;
        stencil_upload_shader = nullptr;
        stencil_upload_scratch.destroy();
    }

    if (enlarge_shader) {
        state.device.destroy(enlarge_pipeline);
        state.device.destroy(enlarge_pipeline_layout);
        state.device.destroy(enlarge_desc_layout);
        state.device.destroy(enlarge_desc_pool);
        state.device.destroy(enlarge_sampler);
        state.device.destroy(enlarge_shader);
        enlarge_pipeline = nullptr;
        enlarge_pipeline_layout = nullptr;
        enlarge_desc_layout = nullptr;
        enlarge_desc_pool = nullptr;
        enlarge_desc_sets.clear();
        enlarge_sampler = nullptr;
        enlarge_shader = nullptr;
    }
    has_pixel_depths = false;
    shader_written_memory.clear();
    gpu_written_stencils.clear();

    for (auto &[cube_address, cube] : cube_textures)
        cube.texture.destroy();
    cube_textures.clear();

    color_address_lookup.clear();
    depth_address_lookup.clear();
    stencil_address_lookup.clear();
    cpu_surfaces_changed.clear();
    target = nullptr;
    last_written_surface = nullptr;
}

// On real hardware the surface IS its memory: a game may freely mix CPU writes and GPU
// rendering into the same buffer. Returns whether the upload was recorded.
bool VKSurfaceCache::try_upload_guest_content(ColorSurfaceCacheInfo &info, MemState &mem) {
    const bool upload_supported = state.features.enable_memory_mapping
        && info.tiling == SurfaceTiling::Linear
        && format_support_surface_sync(info.format)
        // guest U2F10F10F10/SE5M9M9M9 -> RGBA16F upload conversion is not implemented (sync is one-way)
        && info.format != SCE_GXM_COLOR_BASE_FORMAT_U2F10F10F10
        && info.format != SCE_GXM_COLOR_BASE_FORMAT_SE5M9M9M9
        && info.swizzle.r == vk::ComponentSwizzle::eR
        && !info.raw_image
        && vk::blockSize(info.texture.format) > 0
        && gxm::bits_per_pixel(info.format) == static_cast<size_t>(vk::blockSize(info.texture.format)) * 8
        && (info.stride_bytes % vk::blockSize(info.texture.format)) == 0;
    if (!upload_supported) {
        return false;
    }

    // never read past the end of valid guest memory (surface descriptors can cover
    // more than the underlying allocation)
    if (!is_valid_addr_range(mem, info.data.address(), info.data.address() + static_cast<uint32_t>(info.stride_bytes) * info.original_height)) {
        return false;
    }

    VKContext *context = reinterpret_cast<VKContext *>(state.context);

    const uint32_t bytes_pp = static_cast<uint32_t>(vk::blockSize(info.texture.format));
    const uint32_t pixel_stride = info.stride_bytes / bytes_pp;
    const vk::DeviceSize upload_size = static_cast<vk::DeviceSize>(info.stride_bytes) * info.original_height;

    if (info.upload_buffer && info.upload_buffer->size < upload_size) {
        state.frame().destroy_queue.add_buffer(*info.upload_buffer);
        info.upload_buffer.reset();
    }
    if (!info.upload_buffer)
        info.upload_buffer = std::make_unique<vkutil::Buffer>();
    if (!info.upload_buffer->buffer) {
        info.upload_buffer->size = upload_size;
        info.upload_buffer->init_buffer(vk::BufferUsageFlagBits::eTransferSrc, vkutil::vma_mapped_alloc);
    }
    memcpy(info.upload_buffer->mapped_data, info.data.get(mem), upload_size);

    vk::CommandBuffer pre_cmd = context->prerender_cmd;
    const vk::BufferImageCopy upload_copy{
        .bufferOffset = 0,
        .bufferRowLength = pixel_stride,
        .bufferImageHeight = info.original_height,
        .imageSubresource = vkutil::color_subresource_layer,
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { info.original_width, info.original_height, 1 }
    };
    if (state.res_multiplier == 1.0f) {
        info.texture.transition_to(pre_cmd, vkutil::ImageLayout::TransferDst);
        pre_cmd.copyBufferToImage(info.upload_buffer->buffer, info.texture.image, vk::ImageLayout::eTransferDstOptimal, upload_copy);
        info.texture.transition_to(pre_cmd, vkutil::ImageLayout::ColorAttachmentReadWrite);
    } else {
        // upscaled surface: stage at original size then blit up
        if (info.blit_image && info.blit_image->image && info.blit_image->format != info.texture.format) {
            state.frame().destroy_queue.add_image(*info.blit_image);
            *info.blit_image = vkutil::Image();
        }
        if (!info.blit_image)
            info.blit_image = std::make_unique<vkutil::Image>();
        if (!info.blit_image->image) {
            info.blit_image->format = info.texture.format;
            info.blit_image->width = info.original_width;
            info.blit_image->height = info.original_height;
            info.blit_image->init_image(vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst);
            info.blit_image->transition_to(pre_cmd, vkutil::ImageLayout::TransferDst);
        } else {
            info.blit_image->transition_to_discard(pre_cmd, vkutil::ImageLayout::TransferDst);
        }
        pre_cmd.copyBufferToImage(info.upload_buffer->buffer, info.blit_image->image, vk::ImageLayout::eTransferDstOptimal, upload_copy);
        info.blit_image->transition_to(pre_cmd, vkutil::ImageLayout::TransferSrc);
        info.texture.transition_to(pre_cmd, vkutil::ImageLayout::TransferDst);
        const vk::ImageBlit upload_blit{
            .srcSubresource = vkutil::color_subresource_layer,
            .srcOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(info.original_width), static_cast<int32_t>(info.original_height), 1 } },
            .dstSubresource = vkutil::color_subresource_layer,
            .dstOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(info.width), static_cast<int32_t>(info.height), 1 } }
        };
        pre_cmd.blitImage(info.blit_image->image, vk::ImageLayout::eTransferSrcOptimal, info.texture.image, vk::ImageLayout::eTransferDstOptimal, upload_blit, vk::Filter::eNearest);
        info.texture.transition_to(pre_cmd, vkutil::ImageLayout::ColorAttachmentReadWrite);
    }
    return true;
}

void VKSurfaceCache::name_image(TracedImage &named) const {
    const auto is = [&](const vkutil::Image *image, const char *role, const Address address) {
        if (!image || image->image != named.image)
            return false;
        named.role = role;
        named.address = address;
        named.width = image->width;
        named.height = image->height;
        named.format = image->format;
        return true;
    };
    for (const auto &[address, info] : color_address_lookup) {
        if (is(&info->texture, "colour surface", address) || is(info->raw_image.get(), "raw words of colour surface", address)
            || is(info->blit_image.get(), "resized colour surface", address) || is(info->enlarged.get(), "enlarged colour surface", address))
            return;
        for (const CastedTexture &cast : info->casted_textures) {
            if (is(&cast.texture, "copy of colour surface", address))
                return;
        }
    }
    for (const auto &[address, cube] : cube_textures) {
        if (is(&cube.texture, "cube of colour surfaces", address))
            return;
    }
    for (const auto &[address, info] : depth_address_lookup) {
        if (is(&info->texture, "depth surface", address) || is(info->sample_rate_copy.get(), "resampled depth surface", address) || is(info->stored_copy.get(), "stored depth surface", address))
            return;
        for (const DepthSurfaceView &view : info->read_surfaces) {
            if (is(&view.depth_view, "copy of depth surface", address))
                return;
        }
    }
}

const char *VKSurfaceCache::name_compute_pipeline(const vk::Pipeline pipeline) const {
    if (pipeline == reinterpret_pipeline)
        return "compute: typeless copy";
    if (pipeline == depth_alias_pipeline)
        return "compute: depth words";
    if (pipeline == stencil_upload_pipeline)
        return "compute: depth or stencil upload";
    if (pipeline == enlarge_pipeline)
        return "compute: layer enlarging";
    return "compute: screen filter";
}

void VKSurfaceCache::note_scene_draw_rect(int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    if (!last_written_surface)
        return;
    ColorSurfaceCacheInfo &info = *last_written_surface;
    info.scene_x0 = info.scene_x1 = 0;
    info.scene_y0 = info.scene_y1 = 0;
    if (x1 <= x0 || y1 <= y0)
        return;
    info.drawn_viewport = reinterpret_cast<VKContext *>(state.context)->main_viewport;
    const float inv = 1.0f / state.res_multiplier;
    info.scene_x0 = std::clamp<int32_t>(static_cast<int32_t>(std::floor(x0 * inv)), 0, info.original_width);
    info.scene_y0 = std::clamp<int32_t>(static_cast<int32_t>(std::floor(y0 * inv)), 0, info.original_height);
    info.scene_x1 = std::clamp<int32_t>(static_cast<int32_t>(std::ceil(x1 * inv)), 0, info.original_width);
    info.scene_y1 = std::clamp<int32_t>(static_cast<int32_t>(std::ceil(y1 * inv)), 0, info.original_height);
    // scaled -> unscaled, rounded outward to the 32px tile the hardware writes back as a whole
    int32_t ux0 = static_cast<int32_t>(std::floor(x0 * inv / 32.0f)) * 32;
    int32_t uy0 = static_cast<int32_t>(std::floor(y0 * inv / 32.0f)) * 32;
    int32_t ux1 = static_cast<int32_t>(std::ceil(x1 * inv / 32.0f)) * 32;
    int32_t uy1 = static_cast<int32_t>(std::ceil(y1 * inv / 32.0f)) * 32;
    ux0 = std::clamp<int32_t>(ux0, 0, info.original_width);
    uy0 = std::clamp<int32_t>(uy0, 0, info.original_height);
    ux1 = std::clamp<int32_t>(ux1, 0, info.original_width);
    uy1 = std::clamp<int32_t>(uy1, 0, info.original_height);
    if (ux1 <= ux0 || uy1 <= uy0)
        return;
    info.written_x0 = std::min(info.written_x0, ux0);
    info.written_y0 = std::min(info.written_y0, uy0);
    info.written_x1 = std::max(info.written_x1, ux1);
    info.written_y1 = std::max(info.written_y1, uy1);
}

SurfaceRetrieveResult VKSurfaceCache::retrieve_color_surface_for_framebuffer(MemState &mem, SceGxmColorSurface *color) {
    // Create the key to access the cache struct
    const uint32_t address = color->data.address();

    const uint32_t original_width = color->width;
    const uint32_t original_height = color->height;

    uint32_t width = scaled_size(original_width, state.res_multiplier, "colour surface width");
    uint32_t height = scaled_size(original_height, state.res_multiplier, "colour surface height");

    bool overlap = true;

    // Of course, this works under the assumption that range must be unique :D
    auto ite = color_address_lookup.upper_bound(address);
    if (ite == color_address_lookup.begin())
        // no match
        overlap = false;
    else
        --ite;
    // ite is now the first item with an address lower or equal to key

    overlap = (overlap && (ite->first + ite->second->total_bytes) > address);

    if (!overlap && ite != color_address_lookup.begin()) {
        --ite;
        overlap = (ite->first + ite->second->total_bytes) > address;
    }

    const SceGxmColorBaseFormat base_format = gxm::get_base_format(color->colorFormat);
    vk::Format vk_format = color::translate_surface_format(base_format);

    SurfaceTiling tiling;
    if (color->surfaceType == SCE_GXM_COLOR_SURFACE_LINEAR)
        tiling = SurfaceTiling::Linear;
    else if (color->surfaceType == SCE_GXM_COLOR_SURFACE_SWIZZLED)
        tiling = SurfaceTiling::Swizzled;
    else
        tiling = SurfaceTiling::Tiled;

    const bool is_srgb = color->gamma != 0;
    if (is_srgb) {
        if (vk_format == vk::Format::eR8G8B8A8Unorm) {
            vk_format = vk::Format::eR8G8B8A8Srgb;
        } else {
            LOG_WARN_ONCE("Trying to use gamma correction with non-compatible format {}", vk::to_string(vk_format));
        }
    }

    uint32_t bytes_per_stride = color->strideInPixels * gxm::bits_per_pixel(base_format) / 8;
    uint32_t total_surface_size = bytes_per_stride * original_height;

    VKContext *context = reinterpret_cast<VKContext *>(state.context);

    if (overlap) {
        ColorSurfaceCacheInfo &info = *ite->second;

        // There are four situations I think of:
        // 1. Different base address, lookup for write, in this case, if the cached surface range contains the given address, then
        // probably this cached surface has already been freed GPU-wise. So erase.
        // 2. Same base address, but width and height change to be larger, or format change if write. Remake a new one for both read and write situation.
        // 3. Out of cache range. In write case, create a new one, in read case, lul
        // 4. Read situation with smaller width and height, probably need to extract the needed region out.
        // 5. the surface is a gbuffer and we are currently trying to read the 2nd component, in this case key == ite->first + 4
        const bool addr_in_range_of_cache = ((address + total_surface_size) <= (ite->first + info.total_bytes + 4));
        const bool cache_probably_freed = (ite->first != address) && addr_in_range_of_cache;
        const bool surface_extent_changed = info.height < height || bytes_per_stride != info.stride_bytes || tiling != info.tiling;
        bool surface_stat_changed = false;

        if (ite->first == address)
            surface_stat_changed = surface_extent_changed || info.width < width || base_format != info.format;

        const bool invalidated = cache_probably_freed || surface_stat_changed || !addr_in_range_of_cache;
        if (invalidated) {
            destroy_surface(info);
            color_address_lookup.erase(ite);
            color_surface_queue.set_as_lru(&info);
        } else {
            color_surface_queue.set_as_mru(&info);
            info.bound_width = static_cast<uint16_t>(std::min<uint32_t>(original_width, info.original_width));
            info.bound_height = static_cast<uint16_t>(std::min<uint32_t>(original_height, info.original_height));
            if (context->render_target) {
                const uint32_t rt_w = static_cast<uint32_t>(std::lround(context->render_target->width / state.res_multiplier));
                const uint32_t rt_h = static_cast<uint32_t>(std::lround(context->render_target->height / state.res_multiplier));
                info.rendered_w = static_cast<uint16_t>(std::max<uint32_t>(info.rendered_w, std::min<uint32_t>(info.original_width, rt_w)));
                info.rendered_h = static_cast<uint16_t>(std::max<uint32_t>(info.rendered_h, std::min<uint32_t>(info.original_height, rt_h)));
            }

            if (info.data && *info.dirty) {
                try_upload_guest_content(info, mem);
                protect_surface(mem, info);
            }
            *info.dirty = false;

            last_written_surface = &info;

            // if this surface has not been rendered to for the last 60 frames, consider it is not safe not to render all shaders to it
            constexpr uint64_t big_delay_between_frames = 60;
            state.pipeline_cache.can_use_deferred_compilation = state.frame_timestamp - info.last_frame_rendered < big_delay_between_frames;
            info.last_frame_rendered = state.frame_timestamp;
            info.last_scene_rendered = context->scene_timestamp;

            if (vk_format == info.texture.format) {
                return { info.texture.view, &info.texture, info.raw_image.get(), color_storage_view(info) };
            } else {
                // using both srgb/linear
                if (!info.alternate_view) {
                    vk::ImageViewCreateInfo view_info{
                        .image = info.texture.image,
                        .viewType = vk::ImageViewType::e2D,
                        .format = vk_format,
                        .components = vkutil::default_comp_mapping,
                        .subresourceRange = vkutil::color_subresource_range
                    };
                    info.alternate_view = state.device.createImageView(view_info);
                }

                return { info.alternate_view, &info.texture, info.raw_image.get(), color_storage_view(info) };
            }
        }
    }

    // get the least recently used (probably unused) color surface
    ColorSurfaceCacheInfo &info_added = *color_surface_queue.get_lru();

    if (info_added.texture.image) {
        // deferred destruction of the existing surface
        destroy_surface(info_added);
    }
    const bool reused_for_other_store = info_added.data && info_added.data.address() != address;
    if (info_added.data)
        color_address_lookup.erase(info_added.data.address());
    if (reused_for_other_store)
        info_added.has_phase_view = false;

    color_surface_queue.set_as_mru(&info_added);
    info_added.last_frame_rendered = state.frame_timestamp;
    info_added.last_scene_rendered = context->scene_timestamp;
    info_added.rendered_w = 0;
    info_added.rendered_h = 0;
    info_added.bound_width = static_cast<uint16_t>(original_width);
    info_added.bound_height = static_cast<uint16_t>(original_height);
    info_added.written_x0 = INT32_MAX;
    info_added.written_y0 = INT32_MAX;
    info_added.written_x1 = 0;
    info_added.written_y1 = 0;
    if (context->render_target) {
        const uint32_t rt_w = static_cast<uint32_t>(std::lround(context->render_target->width / state.res_multiplier));
        const uint32_t rt_h = static_cast<uint32_t>(std::lround(context->render_target->height / state.res_multiplier));
        info_added.rendered_w = static_cast<uint16_t>(std::min<uint32_t>(original_width, rt_w));
        info_added.rendered_h = static_cast<uint16_t>(std::min<uint32_t>(original_height, rt_h));
    }

    color_address_lookup[address] = &info_added;

    info_added.width = width;
    info_added.height = height;
    info_added.original_width = original_width;
    info_added.original_height = original_height;
    info_added.stride_bytes = bytes_per_stride;
    info_added.data = color->data;
    info_added.total_bytes = total_surface_size;
    info_added.format = base_format;
    info_added.tiling = tiling;
    // only remember the swizzle here, it will be useful if we get to present or sample from this image with a different swizzle
    info_added.swizzle = color::translate_swizzle(color->colorFormat);

    vkutil::Image &image = info_added.texture;
    image.width = width;
    image.height = height;
    image.format = vk_format;
    image.layout = vkutil::ImageLayout::Undefined;

    // we might have to create a non-srgb/linear view later if this surface is used for presentation
    const bool need_mutable_rgba8 = (vk_format == vk::Format::eR8G8B8A8Unorm || vk_format == vk::Format::eR8G8B8A8Srgb);
    // 64-bit surfaces may be read back through an R32G32_UINT view by the typeless
    // reinterpret compute pass (any 64-bit format is in the same compatibility class),
    // which also needs a mutable format.
    const bool need_mutable_64bit = (vk::blockSize(vk_format) == 8);
    const bool need_mutable = need_mutable_rgba8 || need_mutable_64bit;
    const vk::ImageCreateFlags image_create_flags = need_mutable ? vk::ImageCreateFlagBits::eMutableFormat : vk::ImageCreateFlags();
    const void *image_info_pNext = nullptr;
    if (support_image_format_specifier && need_mutable_rgba8) {
        static const vk::Format view_formats[] = { vk::Format::eR8G8B8A8Unorm, vk::Format::eR8G8B8A8Srgb };
        static const vk::ImageFormatListCreateInfoKHR image_info_formats{
            .viewFormatCount = 2,
            .pViewFormats = view_formats
        };
        image_info_pNext = &image_info_formats;
    }

    vk::ImageUsageFlags surface_usages = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eInputAttachment;
    if (state.features.support_shader_interlock)
        surface_usages |= vk::ImageUsageFlagBits::eStorage;
    image.init_image(surface_usages, vkutil::default_comp_mapping, image_create_flags, image_info_pNext);

    // do it in the prerender if we read from this texture in the same scene (although this would be useless)
    vk::CommandBuffer cmd_buffer = context->prerender_cmd;
    // must do a first transition to draw the placeholder color
    image.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst);

    vk::ClearColorValue clear_color{ std::array<float, 4>({ 0.0f, 0.0f, 0.0f, 0.0f }) };
    cmd_buffer.clearColorImage(image.image, vk::ImageLayout::eTransferDstOptimal, clear_color, vkutil::color_subresource_range);
    image.transition_to(cmd_buffer, vkutil::ImageLayout::ColorAttachmentReadWrite);

    // on real hardware the new surface already "contains" whatever the game put in its
    // memory — load it so CPU-prepared content isn't lost. Restricted to atlas-class
    // surfaces (the streamed-tile pattern this addresses); ordinary scene targets keep
    // the clear-to-black behavior.
    if (info_added.data && original_width >= 1024 && original_height >= 1024) {
        try_upload_guest_content(info_added, mem);
    }

    if (state.features.preserve_f16_nan_as_u16 && base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16) {
        info_added.raw_image = std::make_unique<vkutil::Image>(width, height, vk::Format::eR16G16B16A16Uint);
        vkutil::Image &raw = *info_added.raw_image;
        raw.layout = vkutil::ImageLayout::Undefined;
        raw.init_image(vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eColorAttachment
                | vk::ImageUsageFlagBits::eInputAttachment | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc,
            vkutil::default_comp_mapping, vk::ImageCreateFlagBits::eMutableFormat);
        raw.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst);
        vk::ClearColorValue clear_zero{};
        clear_zero.setUint32({ 0, 0, 0, 0 });
        cmd_buffer.clearColorImage(raw.image, vk::ImageLayout::eTransferDstOptimal, clear_zero, vkutil::color_subresource_range);
        raw.transition_to(cmd_buffer, vkutil::ImageLayout::StorageImage);
    }

    last_written_surface = &info_added;
    info_added.need_surface_sync.reset();
    info_added.need_surface_sync = std::make_shared<bool>(false);
    info_added.written_back_scene = 0;
    info_added.dirty = std::make_shared<bool>(false);
    info_added.gpu_read_sync_only = false;
    info_added.content_is_blended = false;
    info_added.reinterpret_view_is_raw = false;

    // linear surfaces and small tiled ones sync
    if (!can_mprotect_mapped_memory) {
        // perform surface sync on everything
        // it is slow but well... we can't mprotect the buffer
        *info_added.need_surface_sync = color->surfaceType == SCE_GXM_COLOR_SURFACE_LINEAR || is_small_writeback_surface(tiling, original_width, original_height);
    } else {
        protect_surface(mem, info_added);
        if (is_small_writeback_surface(tiling, original_width, original_height)) {
            *info_added.need_surface_sync = true;
        }
    }

    // it's not impossible that this surface will be rendered once and only used after, so do not skip any shader on it
    state.pipeline_cache.can_use_deferred_compilation = false;

    return { info_added.texture.view, &info_added.texture, info_added.raw_image.get(), color_storage_view(info_added) };
}

std::optional<TextureLookupResult> VKSurfaceCache::retrieve_color_surface_as_texture(const SceGxmTexture &texture, const SceGxmColorBaseFormat base_format, TextureViewport *texture_viewport) {
    // Create the key to access the cache struct
    const uint32_t address = (texture.data_addr << 2);

    const uint32_t original_width = gxm::get_width(texture);
    const uint32_t original_height = gxm::get_height(texture);

    const uint32_t width = scaled_size(original_width, state.res_multiplier, "colour surface read as a texture, width");
    const uint32_t height = scaled_size(original_height, state.res_multiplier, "colour surface read as a texture, height");

    uint32_t stride_bytes = 0;
    SurfaceTiling tiling = SurfaceTiling::Swizzled;
    if (texture.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED) {
        stride_bytes = gxm::get_stride_in_bytes(texture);
        tiling = SurfaceTiling::Linear;
    } else {
        uint32_t pixel_stride = original_width;
        switch (texture.texture_type()) {
        case SCE_GXM_TEXTURE_LINEAR:
            tiling = SurfaceTiling::Linear;
            pixel_stride = align(pixel_stride, 8);
            break;
        case SCE_GXM_TEXTURE_TILED:
            tiling = SurfaceTiling::Tiled;
            pixel_stride = align(pixel_stride, 32);
            break;
        case SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY:
            pixel_stride = next_power_of_two(pixel_stride);
            break;
        default:
            break;
        }
        stride_bytes = pixel_stride * gxm::bits_per_pixel(base_format) / 8;
    }
    uint32_t total_surface_size = stride_bytes * original_height;
    if (tiling == SurfaceTiling::Linear && original_height > 0) {
        // A linear region ends with its last row, not a whole stride later. Measured in full rows a
        // region that starts part way along one looks like it runs off the end of its surface.
        total_surface_size = stride_bytes * (original_height - 1) + original_width * gxm::bits_per_pixel(base_format) / 8;
    }

    // Walk backward through surfaces to find one that overlaps AND matches stride/tiling.
    // Multiple surfaces can overlap the same address; pick the one with the right layout.
    auto ite = color_address_lookup.upper_bound(address);
    bool found = false;
    while (ite != color_address_lookup.begin()) {
        --ite;
        if ((ite->first + ite->second->total_bytes) > address
            && ite->second->tiling == tiling
            && ite->second->stride_bytes == stride_bytes) {
            found = true;
            break;
        }
    }

    if (!found)
        return std::nullopt;

    if (*ite->second->dirty && ite->second->last_frame_rendered + 2 <= state.frame_timestamp) {
        return std::nullopt;
    }

    const vk::ComponentMapping swizzle = texture::translate_swizzle(gxm::get_format(texture));
    vk::Format vk_format = color::translate_surface_format(base_format);

    const bool is_srgb = texture.gamma_mode != 0;
    if (is_srgb) {
        if (vk_format == vk::Format::eR8G8B8A8Unorm) {
            vk_format = vk::Format::eR8G8B8A8Srgb;
        } else {
            LOG_WARN_ONCE("Trying to use gamma correction with non-compatible format {}", vk::to_string(vk_format));
        }
    }

    ColorSurfaceCacheInfo &info = *ite->second;

    if ((base_format == SCE_GXM_COLOR_BASE_FORMAT_U8U8U8 || info.format == SCE_GXM_COLOR_BASE_FORMAT_U8U8U8)
        && base_format != info.format) {
        return std::nullopt;
    }

    // Check if we can use this surface
    bool addr_in_range_of_cache = ((address + total_surface_size) <= (ite->first + info.total_bytes + 4));

    if (ite->first != address && !addr_in_range_of_cache) {
        return std::nullopt;
    }

    uint32_t bytes_per_pixel_requested = gxm::bits_per_pixel(base_format) / 8;
    uint32_t bytes_per_pixel_in_store = gxm::bits_per_pixel(info.format) / 8;

    if (std::max(bytes_per_pixel_requested, bytes_per_pixel_in_store) % std::min(bytes_per_pixel_requested, bytes_per_pixel_in_store) != 0) {
        return std::nullopt;
    }

    const bool is_typeless_cast = bytes_per_pixel_requested != bytes_per_pixel_in_store;

    // A same-size cast to a different format is a reinterpretation - the game wants the store's bytes.
    // Those bytes cannot survive a float image: any 32-bit word whose exponent field is 0xFF is a NaN and
    // the sampler canonicalises it. For a 64-bit F16 store we therefore hand the shader the bytes in a
    // R16G16B16A16_UNORM image (no NaN encodings, and k/65535 round-trips exactly through float32) and let
    // do_fetch_texture rebuild the words. See [raw cast] in shader/src/translator/texture.cpp.
    const bool store_is_f16_format = info.format == SCE_GXM_COLOR_BASE_FORMAT_F16
        || info.format == SCE_GXM_COLOR_BASE_FORMAT_F16F16
        || info.format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
    // An F32F32 store loses NaN words the same way even on a same-format read
    const bool store_is_f32f32 = info.format == SCE_GXM_COLOR_BASE_FORMAT_F32F32;
    constexpr bool carry_raw_cast_in_unorm = true;
    const bool raw_bits_cast = carry_raw_cast_in_unorm && !is_typeless_cast
        && bytes_per_pixel_in_store == 8 && (store_is_f16_format || store_is_f32f32)
        && (vk_format != info.texture.format || store_is_f32f32);

    // TODO: this is true only for linear textures (and also kind of for tiled textures) (and in this case start_x = 0),
    // for swizzled textures this is different
    const uint32_t data_delta = address - ite->first;
    uint32_t start_sourced_line = static_cast<uint32_t>((data_delta / stride_bytes) * state.res_multiplier);
    uint32_t start_x = static_cast<uint32_t>((data_delta % stride_bytes) / bytes_per_pixel_requested * state.res_multiplier);

    const bool cast_phase_hi = is_typeless_cast && bytes_per_pixel_in_store != 0 && bytes_per_pixel_requested != 0
        && (((data_delta % stride_bytes) % bytes_per_pixel_in_store) / bytes_per_pixel_requested) != 0;
    if (cast_phase_hi && !info.has_phase_view) {
        info.has_phase_view = true;
        for (CastedTexture &casted_texture : info.casted_textures)
            casted_texture.scene_timestamp = 0;
    }

    if (static_cast<uint16_t>(start_sourced_line + height) > info.height)
        LOG_WARN_ONCE("Trying to use texture partially in the surface cache");

    // The compute de-interleave below rewrites the cast's byte layout, so it must only engage for the exact pattern it is correct for
    const uint32_t guard_native_byte_offset = data_delta % stride_bytes;
    const uint32_t guard_sub_texel_byte = bytes_per_pixel_in_store ? (guard_native_byte_offset % bytes_per_pixel_in_store) : 0u;
    const uint32_t guard_native_store_col = bytes_per_pixel_in_store ? (guard_native_byte_offset / bytes_per_pixel_in_store) : 0u;
    const uint32_t guard_ratio = bytes_per_pixel_requested ? (bytes_per_pixel_in_store / bytes_per_pixel_requested) : 0u;

    const bool use_compute_deinterleave = state.res_multiplier != 1.0f
        && bytes_per_pixel_in_store == 8 && bytes_per_pixel_requested == 4 && guard_ratio == 2
        && guard_native_store_col == 0 && start_sourced_line == 0
        && (guard_sub_texel_byte % bytes_per_pixel_requested) == 0
        && info.original_width > 0 && info.original_height > 0;
    // ----------------------------------------------------------------------------

    // We should be able to use this texture, so set it as mru
    color_surface_queue.set_as_mru(&info);

    VKContext *const replay_context = reinterpret_cast<VKContext *>(state.context);
    const vk::ImageView color_handle_view = replay_context->current_color_view;
    const bool is_same_image = (color_handle_view == info.texture.view) || (color_handle_view == info.alternate_view);
    bool replay_pre_scene = is_same_image
        && replay_context->macrotile_replay_reads_pre_scene(start_x * bytes_per_pixel_requested / bytes_per_pixel_in_store, start_sourced_line,
            (width * bytes_per_pixel_requested + bytes_per_pixel_in_store - 1) / bytes_per_pixel_in_store, height);

    if (state.features.use_texture_viewport && base_format == info.format && !raw_bits_cast) {
        // use a texture viewport
        *texture_viewport = {
            .ratio = {
                original_width / static_cast<float>(info.original_width),
                original_height / static_cast<float>(info.original_height) },
            .offset = { start_x / static_cast<float>(info.width), start_sourced_line / static_cast<float>(info.height) }
        };

        // if everything matches
        if (vk_format == info.texture.format && swizzle == info.swizzle)
            return TextureLookupResult{
                replay_pre_scene ? replay_context->macrotile_replay.pre_scene.view : info.texture.view,
                info.texture.layout,
                info.texture.format
            };

        if (replay_pre_scene)
            return TextureLookupResult{
                replay_context->macrotile_pre_scene_view(vk_format, vkutil::color_to_texture_swizzle(info.swizzle, swizzle)),
                info.texture.layout,
                info.texture.format
            };

        // use the other view with the correct swizzle / gamma correction
        if (!info.alternate_view) {
            vk::ComponentMapping resulting_mapping = vkutil::color_to_texture_swizzle(info.swizzle, swizzle);

            vk::ImageViewCreateInfo view_info{
                .image = info.texture.image,
                .viewType = vk::ImageViewType::e2D,
                .format = vk_format,
                .components = resulting_mapping,
                .subresourceRange = vkutil::color_subresource_range
            };
            info.alternate_view = state.device.createImageView(view_info);
        }

        return TextureLookupResult{
            info.alternate_view,
            info.texture.layout,
            info.texture.format
        };
    }

    // At non-integer resolution multipliers, upscaled surfaces have different texel
    // boundaries than native.  Bilinear filtering at the same UV produces different blend
    // weights, corrupting data textures with discrete values (e.g. tile-index maps in LBP).
    // Force the cast path to downsample back to native resolution so filtering matches hardware.
    // A texture read with gamma decoding or a float texture holds continuous values and stays upscaled.
    constexpr bool keep_srgb_point_textures_upscaled = true;
    constexpr bool keep_float_point_textures_upscaled = true;
    const bool is_float_format = base_format == SCE_GXM_COLOR_BASE_FORMAT_F16
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_F32
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_F32F32
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_F11F11F10
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_SE5M9M9M9
        || base_format == SCE_GXM_COLOR_BASE_FORMAT_U2F10F10F10;
    const bool small_point_texture = state.res_multiplier != 1.0f
        && state.res_multiplier != std::floor(state.res_multiplier)
        && original_width <= 256 && original_height <= 256
        && texture.min_filter == SCE_GXM_TEXTURE_FILTER_POINT
        && texture.mag_filter == SCE_GXM_TEXTURE_FILTER_POINT;
    const bool non_integer_downsample = small_point_texture && !(keep_srgb_point_textures_upscaled && is_srgb) && !(keep_float_point_textures_upscaled && is_float_format);

    if (is_same_image || (start_sourced_line != 0) || (start_x != 0) || (info.width != width) || (info.height != height) || (info.format != base_format) || non_integer_downsample || raw_bits_cast) {
        const uint64_t scene_timestamp = reinterpret_cast<VKContext *>(state.context)->scene_timestamp;

        std::vector<CastedTexture> &casted_vec = info.casted_textures;

        CastedTexture *casted = nullptr;

        // Look in cast cache and grab one. The cache really does not store immediate grab on now, but rather to reduce the synchronization in the pipeline (use different texture)
        for (size_t i = 0; i < casted_vec.size();) {
            if ((casted_vec[i].cropped_height == height) && (casted_vec[i].cropped_width == width) && (casted_vec[i].cropped_y == start_sourced_line) && (casted_vec[i].cropped_x == start_x) && (casted_vec[i].format == base_format)) {
                casted = &casted_vec[i];

                if (casted->scene_timestamp == scene_timestamp) {
                    // already copied (or copy pending) for this scene, don't do it again
                    const bool base_is_srgb = casted->texture.format == vk::Format::eR8G8B8A8Srgb;
                    const bool use_alt_view = casted->alt_gamma_view && (is_srgb != base_is_srgb);
                    return TextureLookupResult{
                        use_alt_view ? casted->alt_gamma_view : casted->texture.view,
                        vkutil::ImageLayout::SampledImage,
                        use_alt_view ? (base_is_srgb ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR8G8B8A8Srgb) : casted->texture.format,
                        is_typeless_cast && !info.has_phase_view,
                        cast_phase_hi,
                        raw_bits_cast,
                        is_typeless_cast && info.has_phase_view
                    };
                }

                break;
            } else {
                i++;
            }
        }

        const bool casted_is_new = casted == nullptr;

        if (casted == nullptr) {
            // Try to crop + cast
            casted_vec.resize(casted_vec.size() + 1);
            casted = &casted_vec[casted_vec.size() - 1];
            *casted = CastedTexture{
                .cropped_x = start_x,
                .cropped_y = start_sourced_line,
                .cropped_width = width,
                .cropped_height = height,
                .format = base_format
            };
            if (bytes_per_pixel_requested == bytes_per_pixel_in_store) {
                const bool full_width_read = (start_x == 0) && (width == info.width);
                if ((full_width_read && !non_integer_downsample) || raw_bits_cast) {
                    casted->texture.width = width;
                    casted->texture.height = height;
                } else {
                    casted->texture.width = original_width;
                    casted->texture.height = original_height;
                }
            } else {
                casted->texture.width = width;
                casted->texture.height = height;
            }
            auto store_is_f16 = [](SceGxmColorBaseFormat f) {
                return f == SCE_GXM_COLOR_BASE_FORMAT_F16
                    || f == SCE_GXM_COLOR_BASE_FORMAT_F16F16
                    || f == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
            };

            auto force_unsigned_reinterpret_format = [](vk::Format fmt) {
                switch (fmt) {
                case vk::Format::eR8Snorm: return vk::Format::eR8Unorm;
                case vk::Format::eR8G8Snorm: return vk::Format::eR8G8Unorm;
                case vk::Format::eR8G8B8A8Snorm: return vk::Format::eR8G8B8A8Unorm;
                case vk::Format::eR16Snorm: return vk::Format::eR16Unorm;
                case vk::Format::eR16G16Snorm: return vk::Format::eR16G16Unorm;
                case vk::Format::eR16G16B16A16Snorm: return vk::Format::eR16G16B16A16Unorm;
                case vk::Format::eR8Sint: return vk::Format::eR8Uint;
                case vk::Format::eR8G8Sint: return vk::Format::eR8G8Uint;
                case vk::Format::eR8G8B8A8Sint: return vk::Format::eR8G8B8A8Uint;
                default: return fmt;
                }
            };

            casted->texture.format = (bytes_per_pixel_requested != bytes_per_pixel_in_store && store_is_f16(info.format)) ? force_unsigned_reinterpret_format(vk_format) : vk_format;

            if (raw_bits_cast) {
                // carry the bytes in a NaN-free format; the shader rebuilds the words after sampling
                casted->texture.format = vk::Format::eR16G16B16A16Unorm;
                LOG_INFO_ONCE("[RAWCAST] 64-bit {} store read for its bytes: carried through a UNORM image so NaN words survive", store_is_f32f32 ? "F32F32" : "F16");
            }

            const bool casted_is_rgba8 = casted->texture.format == vk::Format::eR8G8B8A8Srgb
                || casted->texture.format == vk::Format::eR8G8B8A8Unorm;
            if (casted_is_rgba8)
                casted->texture.format = (bytes_per_pixel_requested == bytes_per_pixel_in_store && info.texture.format == vk::Format::eR8G8B8A8Srgb)
                    ? vk::Format::eR8G8B8A8Srgb
                    : vk::Format::eR8G8B8A8Unorm;

            // find the swizzle we need to apply
            const std::uint8_t components_in_store = vk::componentCount(info.texture.format);
            const std::uint8_t components_requested = vk::componentCount(vk_format);
            vk::ComponentMapping resulting_swizzle;
            // Only take into consideration the current swizzle when it makes sense
            // (Not perfect but better than doing this all the time)
            if (bytes_per_pixel_requested == bytes_per_pixel_in_store && components_in_store == components_requested)
                resulting_swizzle = vkutil::color_to_texture_swizzle(info.swizzle, swizzle);
            else
                resulting_swizzle = swizzle;

            if (raw_bits_cast) {
                // The carrier holds the store's four 16-bit halves, not colour channels. The guest
                // texture's swizzle describes the REINTERPRETED result (an R32G32 texture asks for
                // b = 0, a = 1), so applying it to the carrier destroys halves 2 and 3 - which is how
                // word1 came back as 0xFFFF0000 and painted a flat blue over Ragnarok Odyssey ACE.
                // The halves must arrive untouched; do_fetch_texture rebuilds the words from them.
                resulting_swizzle = vk::ComponentMapping{};
            }

            if (use_compute_deinterleave) {
                // The compute pass writes this image through an R32_UINT storage view (created lazily at dispatch)
                // the consumer still samples it through its real format view
                casted->texture.init_image(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eStorage, resulting_swizzle, vk::ImageCreateFlagBits::eMutableFormat);
            } else {
                casted->texture.init_image(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst, resulting_swizzle, casted_is_rgba8 ? vk::ImageCreateFlagBits::eMutableFormat : vk::ImageCreateFlags());
            }

            if (casted_is_rgba8) {
                vk::ImageViewCreateInfo alt_view_info{
                    .image = casted->texture.image,
                    .viewType = vk::ImageViewType::e2D,
                    .format = (casted->texture.format == vk::Format::eR8G8B8A8Srgb) ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR8G8B8A8Srgb,
                    .components = resulting_swizzle,
                    .subresourceRange = vkutil::color_subresource_range
                };
                casted->alt_gamma_view = state.device.createImageView(alt_view_info);
            }
        }

        casted->scene_timestamp = scene_timestamp;

        const size_t casted_index = static_cast<size_t>(casted - casted_vec.data());
        ColorSurfaceCacheInfo *info_ptr = &info;

        if (replay_pre_scene && use_compute_deinterleave)
            replay_pre_scene = false;
        if (replay_pre_scene && info.raw_image && !replay_context->macrotile_replay.pre_scene_raw_valid)
            replay_pre_scene = false;
        const vk::Image pre_scene_image = replay_pre_scene ? replay_context->macrotile_replay.pre_scene.image : vk::Image();
        const vk::Image pre_scene_raw_image = (replay_pre_scene && info.raw_image) ? replay_context->macrotile_replay.pre_scene_raw.image : vk::Image();

        auto record_cast = [this, info_ptr, casted_index, casted_is_new, use_compute_deinterleave,
                               bytes_per_pixel_requested, bytes_per_pixel_in_store, width, height,
                               start_x, start_sourced_line, data_delta, stride_bytes, pre_scene_image, pre_scene_raw_image](vk::CommandBuffer cmd_buffer) {
            ColorSurfaceCacheInfo &info = *info_ptr;
            const vk::Image store_image = pre_scene_image ? pre_scene_image : info.texture.image;
            const vk::Image store_raw_image = pre_scene_raw_image ? pre_scene_raw_image : (info.raw_image ? info.raw_image->image : vk::Image());
            CastedTexture *casted = &info.casted_textures[casted_index];
            const uint64_t copied_at = std::exchange(casted->copied_at, 0);
            const auto prepare = [&](const bool keep_content) {
                const vkutil::ImageLayout layout = use_compute_deinterleave ? vkutil::ImageLayout::StorageImage : vkutil::ImageLayout::TransferDst;
                if (casted_is_new || keep_content)
                    casted->texture.transition_to(cmd_buffer, layout);
                else
                    casted->texture.transition_to_discard(cmd_buffer, layout);
            };

            if (bytes_per_pixel_requested == bytes_per_pixel_in_store) {
                const int32_t src_w = static_cast<int32_t>(std::min<uint32_t>(width, info.width - start_x));
                const int32_t src_h = static_cast<int32_t>(std::min<uint32_t>(height, info.height - start_sourced_line));
                constexpr bool clamp_casted_dst_to_source = true;
                const int32_t dst_w = clamp_casted_dst_to_source
                    ? std::max<int32_t>(1, static_cast<int32_t>(casted->texture.width * static_cast<uint32_t>(src_w) / width))
                    : static_cast<int32_t>(casted->texture.width);
                const int32_t dst_h = clamp_casted_dst_to_source
                    ? std::max<int32_t>(1, static_cast<int32_t>(casted->texture.height * static_cast<uint32_t>(src_h) / height))
                    : static_cast<int32_t>(casted->texture.height);
                if (dst_w != static_cast<int32_t>(casted->texture.width) || dst_h != static_cast<int32_t>(casted->texture.height))
                    LOG_INFO_ONCE("Casted texture sourced from a smaller surface: {}x{} of a requested {}x{} "
                                  "written to the first {}x{} of a {}x{} image",
                        src_w, src_h, width, height, dst_w, dst_h, casted->texture.width, casted->texture.height);

                vk::ImageBlit blit{
                    .srcSubresource = vkutil::color_subresource_layer,
                    .srcOffsets = std::array<vk::Offset3D, 2>{
                        vk::Offset3D{ static_cast<int32_t>(start_x), static_cast<int32_t>(start_sourced_line), 0 },
                        vk::Offset3D{ static_cast<int32_t>(start_x) + src_w, static_cast<int32_t>(start_sourced_line) + src_h, 1 } },
                    .dstSubresource = vkutil::color_subresource_layer,
                    .dstOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ dst_w, dst_h, 1 } }
                };
                // A cast to a DIFFERENT format of the same texel size is a reinterpretation: the game wants
                // the bytes, not the values. vkCmdBlitImage converts between formats, so it silently
                // rewrites them. Ragnarok Odyssey ACE renders packed integers (its shaders read them back
                // with unpack2xU16 / unpack4xU8) into what we allocate as R16G16B16A16_FLOAT and then reads
                // the surface through an R32G32_FLOAT view.
                //
                // The bytes must also come from the right image. An F16 store cannot hold every bit pattern
                // through the float attachment - NaN payloads get canonicalised and out-of-range values
                // clamp - which is exactly why `raw_image`, the parallel R16G16B16A16_UINT attachment the
                // fragment shaders write alongside it, exists. The two typeless paths below already prefer
                // it on the same condition (`raw_image && !content_is_blended`; blending can only be done
                // on the float attachment, so a blended surface has no trustworthy raw copy).
                constexpr bool preserve_bits_on_equal_size_cast = true;
                const bool is_reinterpretation = info.texture.format != casted->texture.format;
                const bool size_compatible = vk::blockSize(info.texture.format) == vk::blockSize(casted->texture.format);
                const bool extents_match = (src_w == dst_w) && (src_h == dst_h);
                const bool bit_copy = preserve_bits_on_equal_size_cast && is_reinterpretation && size_compatible && extents_match;

                const bool cast_use_raw = bit_copy && info.raw_image && !info.content_is_blended
                    && vk::blockSize(info.raw_image->format) == vk::blockSize(casted->texture.format);
                const vk::Image cast_src_image = cast_use_raw ? store_raw_image : store_image;

                // of a picture drawn block by block only the blocks drawn since the last copy are copied again
                std::vector<vk::Rect2D> blocks;
                const VKContext &context = *static_cast<const VKContext *>(state.context);
                const VKContext::MacrotileReplay &replay = context.macrotile_replay;
                if (replay.active && extents_match && &info == last_written_surface) {
                    const bool is_current = !casted_is_new && copied_at >= replay.begin_clock && casted->copied_from_raw == cast_use_raw;
                    casted->copied_at = pre_scene_image ? replay.begin_clock : block_clock;
                    casted->copied_from_raw = cast_use_raw;
                    uint32_t blocks_read = 0;
                    if (is_current && !pre_scene_image)
                        blocks = blocks_drawn_since(context, copied_at, { { static_cast<int32_t>(start_x), static_cast<int32_t>(start_sourced_line) }, { static_cast<uint32_t>(src_w), static_cast<uint32_t>(src_h) } }, blocks_read);
                    if (is_current && blocks.empty() && (!pre_scene_image || copied_at == replay.begin_clock))
                        return;
                    // one large copy is faster than many small ones
                    if (blocks.size() * 2 > blocks_read)
                        blocks.clear();
                }
                prepare(!blocks.empty());
                const vk::Offset2D crop_start{ static_cast<int32_t>(start_x), static_cast<int32_t>(start_sourced_line) };

                vk::ImageMemoryBarrier src_barrier{
                    .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
                    .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                    .oldLayout = vk::ImageLayout::eGeneral,
                    .newLayout = vk::ImageLayout::eGeneral,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = cast_src_image,
                    .subresourceRange = vkutil::color_subresource_range
                };
                cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, src_barrier);

                if (bit_copy) {
                    if (blocks.empty())
                        blocks.push_back({ crop_start, { static_cast<uint32_t>(src_w), static_cast<uint32_t>(src_h) } });
                    std::vector<vk::ImageCopy> copies;
                    for (const vk::Rect2D &block : blocks) {
                        copies.push_back(vk::ImageCopy{
                            .srcSubresource = vkutil::color_subresource_layer,
                            .srcOffset = vk::Offset3D{ block.offset.x, block.offset.y, 0 },
                            .dstSubresource = vkutil::color_subresource_layer,
                            .dstOffset = vk::Offset3D{ block.offset.x - crop_start.x, block.offset.y - crop_start.y, 0 },
                            .extent = vk::Extent3D{ block.extent.width, block.extent.height, 1 } });
                    }
                    cmd_buffer.copyImage(cast_src_image, vk::ImageLayout::eGeneral, casted->texture.image, vk::ImageLayout::eTransferDstOptimal, copies);
                    LOG_INFO_ONCE("Reinterpreting a surface as a different format of the same size: copying the "
                                  "raw bytes from the {} image (raw_image={}, content_is_blended={})",
                        cast_use_raw ? "RAW" : "float", static_cast<bool>(info.raw_image), info.content_is_blended);
                } else {
                    // Filtering between texels of packed data blends unrelated bit patterns, so a cast that
                    // has to rescale at least picks whole texels.
                    const vk::Filter filter = is_reinterpretation ? vk::Filter::eNearest : vk::Filter::eLinear;
                    if (is_reinterpretation)
                        LOG_WARN_ONCE("Reinterpreting a surface as a different format while rescaling it "
                                      "({}x{} -> {}x{}); the bytes cannot be preserved through the resize",
                            src_w, src_h, dst_w, dst_h);
                    std::vector<vk::ImageBlit> blits;
                    for (const vk::Rect2D &block : blocks) {
                        const int32_t x1 = block.offset.x + static_cast<int32_t>(block.extent.width);
                        const int32_t y1 = block.offset.y + static_cast<int32_t>(block.extent.height);
                        blits.push_back(vk::ImageBlit{
                            .srcSubresource = vkutil::color_subresource_layer,
                            .srcOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ block.offset.x, block.offset.y, 0 }, vk::Offset3D{ x1, y1, 1 } },
                            .dstSubresource = vkutil::color_subresource_layer,
                            .dstOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ block.offset.x - crop_start.x, block.offset.y - crop_start.y, 0 }, vk::Offset3D{ x1 - crop_start.x, y1 - crop_start.y, 1 } } });
                    }
                    if (blits.empty())
                        blits.push_back(blit);
                    cmd_buffer.blitImage(store_image, vk::ImageLayout::eGeneral, casted->texture.image, vk::ImageLayout::eTransferDstOptimal, blits, filter);
                }
            } else {
                LOG_INFO_ONCE("Game is doing typeless copies");
                prepare(false);

                const uint32_t ratio = bytes_per_pixel_in_store / bytes_per_pixel_requested;

                const uint32_t native_byte_offset = data_delta % stride_bytes;
                const uint32_t sub_texel_byte = native_byte_offset % bytes_per_pixel_in_store;

                if (use_compute_deinterleave) {
                    ensure_reinterpret_pipeline();

                    const uint32_t half_index = sub_texel_byte / bytes_per_pixel_requested;

                    if (!casted->reinterpret_view) {
                        vk::ImageViewCreateInfo reinterpret_view_info{
                            .image = casted->texture.image,
                            .viewType = vk::ImageViewType::e2D,
                            .format = vk::Format::eR32Uint,
                            .components = {},
                            .subresourceRange = vkutil::color_subresource_range
                        };
                        casted->reinterpret_view = state.device.createImageView(reinterpret_view_info);
                    }

                    // Read the 64-bit store as raw 32-bit word pairs through an R32G32_UINT
                    const bool want_raw_src = info.raw_image && !info.content_is_blended;
                    const vk::Image reinterpret_src = want_raw_src ? info.raw_image->image : info.texture.image;
                    if (info.reinterpret_store_view && info.reinterpret_view_is_raw != want_raw_src) {
                        state.frame().destroy_queue.add(info.reinterpret_store_view);
                        info.reinterpret_store_view = nullptr;
                    }
                    if (!info.reinterpret_store_view) {
                        vk::ImageViewCreateInfo store_view_info{
                            .image = reinterpret_src,
                            .viewType = vk::ImageViewType::e2D,
                            .format = vk::Format::eR32G32Uint,
                            .components = {},
                            .subresourceRange = vkutil::color_subresource_range
                        };
                        info.reinterpret_store_view = state.device.createImageView(store_view_info);
                        info.reinterpret_view_is_raw = want_raw_src;
                    }

                    // Make the freshly-rendered store visible to the compute read.
                    vk::ImageMemoryBarrier store_to_compute{
                        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
                        .dstAccessMask = vk::AccessFlagBits::eShaderRead,
                        .oldLayout = vk::ImageLayout::eGeneral,
                        .newLayout = vk::ImageLayout::eGeneral,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = reinterpret_src,
                        .subresourceRange = vkutil::color_subresource_range
                    };
                    cmd_buffer.pipelineBarrier(
                        vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader,
                        vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, store_to_compute);

                    vk::DescriptorSet dset = reinterpret_desc_sets[reinterpret_desc_idx];
                    reinterpret_desc_idx = (reinterpret_desc_idx + 1) % static_cast<uint32_t>(reinterpret_desc_sets.size());

                    vk::DescriptorImageInfo store_ii{ reinterpret_sampler, info.reinterpret_store_view, vk::ImageLayout::eGeneral };
                    vk::DescriptorImageInfo cast_ii{ nullptr, casted->reinterpret_view, vk::ImageLayout::eGeneral };
                    std::array<vk::WriteDescriptorSet, 2> writes;
                    writes[0] = vk::WriteDescriptorSet{ .dstSet = dset, .dstBinding = 0, .dstArrayElement = 0, .descriptorType = vk::DescriptorType::eCombinedImageSampler };
                    writes[0].setImageInfo(store_ii);
                    writes[1] = vk::WriteDescriptorSet{ .dstSet = dset, .dstBinding = 1, .dstArrayElement = 0, .descriptorType = vk::DescriptorType::eStorageImage };
                    writes[1].setImageInfo(cast_ii);
                    state.device.updateDescriptorSets(writes, {});

                    ReinterpretPushConstants pc{
                        .out_width = width,
                        .out_height = height,
                        .scaled_store_w = info.texture.width,
                        .scaled_store_h = info.texture.height,
                        .ratio = ratio,
                        .half_index = half_index,
                        .interleave = (!info.has_phase_view && width == ratio * info.texture.width) ? 1u : 0u
                    };
                    cmd_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, reinterpret_pipeline);
                    cmd_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, reinterpret_pipeline_layout, 0, dset, {});
                    cmd_buffer.pushConstants(reinterpret_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    // 2D dispatch keeps the per-axis workgroup count well under the limit at high multipliers.
                    cmd_buffer.dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1);
                } else {
                    // Direct byte reinterpret (cropped / partial reads)
                    const uint32_t src_pixel_stride = static_cast<uint32_t>((info.stride_bytes / bytes_per_pixel_in_store) * state.res_multiplier);
                    const uint32_t scaled_store_col = static_cast<uint32_t>((native_byte_offset / bytes_per_pixel_in_store) * state.res_multiplier);
                    const uint32_t src_byte_offset = scaled_store_col * bytes_per_pixel_in_store + sub_texel_byte;
                    const uint32_t dst_pixel_stride = src_pixel_stride * ratio;

                    const vk::DeviceSize buffer_size = static_cast<vk::DeviceSize>(src_pixel_stride) * bytes_per_pixel_in_store * align(height, 4) + src_byte_offset + bytes_per_pixel_in_store;

                    if (!casted->transition_buffer.buffer || casted->transition_buffer.size < buffer_size) {
                        state.frame().destroy_queue.add_buffer(casted->transition_buffer);
                        casted->transition_buffer = vkutil::Buffer(buffer_size);
                        casted->transition_buffer.init_buffer(vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc);
                    }

                    vk::BufferImageCopy copy_image_buffer{
                        .bufferOffset = 0,
                        .bufferRowLength = src_pixel_stride,
                        .bufferImageHeight = height,
                        .imageSubresource = vkutil::color_subresource_layer,
                        .imageOffset = { 0, static_cast<int32_t>(start_sourced_line), 0 },
                        .imageExtent = { info.width, height, 1 }
                    };
                    const bool byte_use_raw = info.raw_image && !info.content_is_blended;
                    const vk::Image byte_src = byte_use_raw ? store_raw_image : store_image;
                    vk::ImageMemoryBarrier img_barrier{
                        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
                        .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                        .oldLayout = vk::ImageLayout::eGeneral,
                        .newLayout = vk::ImageLayout::eGeneral,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = byte_src,
                        .subresourceRange = vkutil::color_subresource_range
                    };
                    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, img_barrier);
                    cmd_buffer.copyImageToBuffer(byte_src, vk::ImageLayout::eGeneral, casted->transition_buffer.buffer, copy_image_buffer);

                    vk::BufferMemoryBarrier buf_barrier{
                        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                        .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .buffer = casted->transition_buffer.buffer,
                        .offset = 0,
                        .size = VK_WHOLE_SIZE
                    };
                    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, buf_barrier, {});

                    copy_image_buffer
                        .setBufferOffset(src_byte_offset)
                        .setBufferRowLength(dst_pixel_stride)
                        .setImageOffset({ 0, 0, 0 })
                        .setImageExtent({ width, height, 1 });
                    cmd_buffer.copyBufferToImage(casted->transition_buffer.buffer, casted->texture.image, vk::ImageLayout::eTransferDstOptimal, copy_image_buffer);
                }
            }
            casted->texture.transition_to(cmd_buffer, vkutil::ImageLayout::SampledImage);
        };

        pending_casts.push_back({ casted->texture.view, casted->alt_gamma_view, &info, std::move(record_cast), static_cast<uint32_t>(casted_index) });

        const bool base_is_srgb = casted->texture.format == vk::Format::eR8G8B8A8Srgb;
        const bool use_alt_view = casted->alt_gamma_view && (is_srgb != base_is_srgb);
        return TextureLookupResult{
            use_alt_view ? casted->alt_gamma_view : casted->texture.view,
            vkutil::ImageLayout::SampledImage,
            use_alt_view ? (base_is_srgb ? vk::Format::eR8G8B8A8Unorm : vk::Format::eR8G8B8A8Srgb) : casted->texture.format,
            is_typeless_cast && !info.has_phase_view,
            cast_phase_hi,
            raw_bits_cast,
            is_typeless_cast && info.has_phase_view
        };
    } else {
        // the renderpass external dependencies should take care of the barrier
        if (swizzle == info.swizzle && vk_format == info.texture.format)
            // we can use the same texture view
            return TextureLookupResult{
                info.texture.view,
                info.texture.layout,
                info.texture.format
            };

        if (!info.alternate_view) {
            vk::ComponentMapping resulting_mapping = vkutil::color_to_texture_swizzle(info.swizzle, swizzle);

            vk::ImageViewCreateInfo view_info{
                .image = info.texture.image,
                .viewType = vk::ImageViewType::e2D,
                .format = vk_format,
                .components = resulting_mapping,
                .subresourceRange = vkutil::color_subresource_range
            };
            info.alternate_view = state.device.createImageView(view_info);
        }

        return TextureLookupResult{
            info.alternate_view,
            vkutil::ImageLayout::ColorAttachmentReadWrite,
            vk_format
        };
    }
}

// every layer of a cube assembled from face surfaces
static constexpr vk::ImageSubresourceRange cube_subresource_range = {
    .aspectMask = vk::ImageAspectFlagBits::eColor,
    .baseMipLevel = 0,
    .levelCount = 1,
    .baseArrayLayer = 0,
    .layerCount = 6
};

std::optional<TextureLookupResult> VKSurfaceCache::retrieve_color_surfaces_as_cube(const SceGxmTexture &texture, const SceGxmColorBaseFormat base_format) {
    const Address address = texture.data_addr << 2;
    if (color_address_lookup.find(address) == color_address_lookup.end())
        return std::nullopt;

    const uint32_t original_width = gxm::get_width(texture);
    const uint32_t original_height = gxm::get_height(texture);
    const uint32_t bits_per_pixel = gxm::bits_per_pixel(base_format);
    const uint32_t layout_width = next_power_of_two(original_width);
    const uint32_t layout_height = next_power_of_two(original_height);

    uint32_t chain_bytes = 0;
    for (uint32_t w = layout_width, h = layout_height; w > 0 && h > 0; w >>= 1, h >>= 1)
        chain_bytes += w * h * bits_per_pixel / 8;
    const bool face_align_2048 = (original_width >= 32 && original_height >= 32 && bits_per_pixel <= 8)
        || (original_width >= 16 && original_height >= 16 && (bits_per_pixel == 16 || bits_per_pixel == 32))
        || (original_width >= 8 && original_height >= 8 && bits_per_pixel == 64);
    const std::array<uint32_t, 2> face_steps = { align(layout_width * layout_height * bits_per_pixel / 8, 4u), align(chain_bytes, face_align_2048 ? 2048u : 4u) };

    std::array<ColorSurfaceCacheInfo *, 6> faces{};
    uint32_t face_step = 0;
    for (const uint32_t step : face_steps) {
        size_t found = 0;
        for (; found < faces.size(); found++) {
            const auto it = color_address_lookup.find(address + static_cast<Address>(found * step));
            if (it == color_address_lookup.end() || it->second->original_width != original_width || it->second->original_height != original_height || it->second->format != base_format)
                break;
            faces[found] = it->second;
        }
        if (found == faces.size()) {
            face_step = step;
            break;
        }
    }
    if (face_step == 0)
        return std::nullopt;

    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    for (const ColorSurfaceCacheInfo *face : faces) {
        // the game wrote this face with the CPU after rendering it
        if (*face->dirty && face->last_frame_rendered + 2 <= state.frame_timestamp)
            return std::nullopt;
        if (face->texture.format != faces[0]->texture.format || face->texture.width != faces[0]->texture.width || face->texture.height != faces[0]->texture.height || face->swizzle != faces[0]->swizzle)
            return std::nullopt;
    }

    const vk::Format store_format = faces[0]->texture.format;
    vk::Format vk_format = color::translate_surface_format(base_format);
    if (texture.gamma_mode != 0 && vk_format == vk::Format::eR8G8B8A8Unorm)
        vk_format = vk::Format::eR8G8B8A8Srgb;
    const auto is_rgba8 = [](vk::Format format) {
        return format == vk::Format::eR8G8B8A8Unorm || format == vk::Format::eR8G8B8A8Srgb;
    };
    if (vk_format != store_format && !(is_rgba8(vk_format) && is_rgba8(store_format)))
        return std::nullopt;
    const vk::ComponentMapping mapping = vkutil::color_to_texture_swizzle(faces[0]->swizzle, texture::translate_swizzle(gxm::get_format(texture)));

    CubeSurfaceTexture &cube = cube_textures[address];
    const uint32_t face_width = faces[0]->texture.width;
    const uint32_t face_height = faces[0]->texture.height;
    const bool remake = !cube.texture.image || cube.texture.width != face_width || cube.texture.height != face_height
        || cube.texture.format != store_format || cube.view_format != vk_format || cube.swizzle != mapping;
    if (remake) {
        // a queued copy may still write the old image
        flush_all_pending_casts();
        if (cube.texture.image)
            state.frame().destroy_queue.add_image(cube.texture);

        cube.texture.width = face_width;
        cube.texture.height = face_height;
        cube.texture.format = store_format;
        cube.texture.layout = vkutil::ImageLayout::Undefined;
        const vk::ImageCreateInfo image_info{
            .flags = vk::ImageCreateFlagBits::eCubeCompatible | (is_rgba8(store_format) ? vk::ImageCreateFlagBits::eMutableFormat : vk::ImageCreateFlags()),
            .imageType = vk::ImageType::e2D,
            .format = store_format,
            .extent = vk::Extent3D{
                .width = face_width,
                .height = face_height,
                .depth = 1 },
            .mipLevels = 1,
            .arrayLayers = 6,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
            .sharingMode = vk::SharingMode::eExclusive,
            .initialLayout = vk::ImageLayout::eUndefined
        };
        std::tie(cube.texture.image, cube.texture.allocation) = state.allocator.createImage(image_info, vkutil::vma_auto_alloc);
        const vk::ImageViewCreateInfo view_info{
            .image = cube.texture.image,
            .viewType = vk::ImageViewType::eCube,
            .format = vk_format,
            .components = mapping,
            .subresourceRange = cube_subresource_range
        };
        cube.texture.view = state.device.createImageView(view_info);
        cube.view_format = vk_format;
        cube.swizzle = mapping;
        cube.copied_scene = 0;
    }

    const uint64_t scene_timestamp = context->scene_timestamp;
    if (cube.copied_scene != scene_timestamp) {
        // copy again only when a face was rendered since the last copy
        bool stale = remake;
        for (size_t face = 0; face < faces.size(); face++) {
            stale |= cube.faces[face] != faces[face] || faces[face]->last_scene_rendered >= cube.copied_scene;
            cube.faces[face] = faces[face];
        }
        if (stale) {
            cube.copied_scene = scene_timestamp;
            std::array<vk::Image, 6> face_images;
            for (size_t face = 0; face < faces.size(); face++)
                face_images[face] = faces[face]->texture.image;
            CubeSurfaceTexture *cube_ptr = &cube;
            auto record_cube = [cube_ptr, face_images](vk::CommandBuffer cmd_buffer) {
                vkutil::Image &image = cube_ptr->texture;
                image.transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst, cube_subresource_range);
                for (uint32_t layer = 0; layer < 6; layer++) {
                    const vk::ImageMemoryBarrier face_barrier{
                        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
                        .dstAccessMask = vk::AccessFlagBits::eTransferRead,
                        .oldLayout = vk::ImageLayout::eGeneral,
                        .newLayout = vk::ImageLayout::eGeneral,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = face_images[layer],
                        .subresourceRange = vkutil::color_subresource_range
                    };
                    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, face_barrier);
                    const vk::ImageCopy copy{
                        .srcSubresource = vkutil::color_subresource_layer,
                        .srcOffset = vk::Offset3D{ 0, 0, 0 },
                        .dstSubresource = vk::ImageSubresourceLayers{
                            .aspectMask = vk::ImageAspectFlagBits::eColor,
                            .mipLevel = 0,
                            .baseArrayLayer = layer,
                            .layerCount = 1 },
                        .dstOffset = vk::Offset3D{ 0, 0, 0 },
                        .extent = vk::Extent3D{ image.width, image.height, 1 }
                    };
                    cmd_buffer.copyImage(face_images[layer], vk::ImageLayout::eGeneral, image.image, vk::ImageLayout::eTransferDstOptimal, copy);
                }
                image.transition_to(cmd_buffer, vkutil::ImageLayout::SampledImage, cube_subresource_range);
            };
            pending_casts.push_back({ cube.texture.view, nullptr, faces[0], std::move(record_cube) });
        }
    }

    return TextureLookupResult{
        cube.texture.view,
        vkutil::ImageLayout::SampledImage,
        vk_format
    };
}

static constexpr bool depth_texture_reads_stored_content = true;

bool VKSurfaceCache::serves_stored_depth(const DepthStencilSurfaceCacheInfo &info) const {
    return depth_texture_reads_stored_content && info.stored_copy_current && !info.depth_content_stored && info.stored_copy
        && info.stored_copy->width == info.texture.width && info.stored_copy->height == info.texture.height;
}

void VKSurfaceCache::snapshot_stored_depth(DepthStencilSurfaceCacheInfo &info) {
    vkutil::Image &live = info.texture;
    if (!info.stored_copy || info.stored_copy->width != live.width || info.stored_copy->height != live.height || info.stored_copy->format != live.format) {
        vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;
        if (info.stored_copy) {
            destroy_queue.add(info.stored_depth_view);
            destroy_queue.add(info.stored_stencil_view);
            destroy_queue.add_image(*info.stored_copy);
        }
        info.stored_depth_view = nullptr;
        info.stored_stencil_view = nullptr;
        info.stored_copy = std::make_unique<vkutil::Image>(live.width, live.height, live.format);
        info.stored_copy->init_image(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eSampled);
    }

    vk::CommandBuffer cmd_buffer = reinterpret_cast<VKContext *>(state.context)->prerender_cmd;
    live.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
    info.stored_copy->transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
    vk::ImageSubresourceLayers layers = vkutil::color_subresource_layer;
    layers.aspectMask = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
    const vk::ImageCopy image_copy{
        .srcSubresource = layers,
        .srcOffset = { 0, 0, 0 },
        .dstSubresource = layers,
        .dstOffset = { 0, 0, 0 },
        .extent = { live.width, live.height, 1U }
    };
    cmd_buffer.copyImage(live.image, vk::ImageLayout::eTransferSrcOptimal, info.stored_copy->image, vk::ImageLayout::eTransferDstOptimal, image_copy);
    live.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
    info.stored_copy->transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
    info.stored_copy_current = true;
}

bool VKSurfaceCache::begin_ds_scene_depth_check(const SceGxmDepthStencilSurface &depth_stencil, bool this_scene_stores, Address scene_color_addr) {
    if (this_scene_stores && depth_stencil.stencil_data)
        gpu_written_stencils.insert(depth_stencil.stencil_data.address());

    DepthStencilSurfaceCacheInfo *cached_info = nullptr;
    if (depth_stencil.depth_data) {
        auto it = depth_address_lookup.find(depth_stencil.depth_data.address());
        if (it != depth_address_lookup.end())
            cached_info = it->second;
    } else if (depth_stencil.stencil_data) {
        auto it = stencil_address_lookup.find(depth_stencil.stencil_data.address());
        if (it != stencil_address_lookup.end())
            cached_info = it->second;
    }

    pending_ds_scene = cached_info;
    pending_ds_scene_stores = this_scene_stores;

    if (cached_info == nullptr)
        // surface not created yet: it will be created cleared, loading that is fine
        return true;

    if (depth_texture_reads_stored_content && !this_scene_stores && cached_info->depth_content_stored && cached_info->texture_reads > 0 && cached_info->texture.image)
        snapshot_stored_depth(*cached_info);

    const bool is_continuation = cached_info->last_scene_color_addr == scene_color_addr;
    cached_info->last_scene_color_addr = scene_color_addr;

    return cached_info->depth_content_stored || is_continuation;
}

bool VKSurfaceCache::try_transfer_depth_gpu(Address src_address, Address dst_address, uint32_t width, uint32_t height) {
    if (src_address == dst_address)
        return false;

    auto src_it = depth_address_lookup.find(src_address);
    auto dst_it = depth_address_lookup.find(dst_address);
    if (src_it == depth_address_lookup.end() || dst_it == depth_address_lookup.end())
        return false;
    if (color_address_lookup.contains(src_address) || color_address_lookup.contains(dst_address))
        return false;

    DepthStencilSurfaceCacheInfo *src_info = src_it->second;
    DepthStencilSurfaceCacheInfo *dst_info = dst_it->second;
    if (src_info == nullptr || dst_info == nullptr || src_info == dst_info)
        return false;
    if (!src_info->texture.image || !dst_info->texture.image)
        return false;

    const uint32_t scaled_width = static_cast<uint32_t>(width * state.res_multiplier);
    const uint32_t scaled_height = static_cast<uint32_t>(height * state.res_multiplier);
    const uint32_t copy_width = std::min({ scaled_width, src_info->texture.width, dst_info->texture.width });
    const uint32_t copy_height = std::min({ scaled_height, src_info->texture.height, dst_info->texture.height });
    if (copy_width == 0 || copy_height == 0)
        return false;

    vk::CommandBuffer transfer_cmd = nullptr;
    vk::Fence fence = state.device.createFence({});
    {
        std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
        transfer_cmd = vkutil::create_single_time_command(state.device, state.multithread_command_pool);

        src_info->texture.transition_to(transfer_cmd, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
        dst_info->texture.transition_to_discard(transfer_cmd, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);

        vk::ImageSubresourceLayers layers = vkutil::color_subresource_layer;
        layers.aspectMask = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
        vk::ImageCopy image_copy{
            .srcSubresource = layers,
            .srcOffset = { 0, 0, 0 },
            .dstSubresource = layers,
            .dstOffset = { 0, 0, 0 },
            .extent = { copy_width, copy_height, 1U }
        };
        transfer_cmd.copyImage(src_info->texture.image, vk::ImageLayout::eTransferSrcOptimal, dst_info->texture.image, vk::ImageLayout::eTransferDstOptimal, image_copy);

        src_info->texture.transition_to(transfer_cmd, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
        dst_info->texture.transition_to(transfer_cmd, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);

        transfer_cmd.end();
    }

    vk::SubmitInfo submit_info{};
    submit_info.setCommandBuffers(transfer_cmd);
    state.general_queue.submit(submit_info, fence);

    dst_info->depth_content_stored = true;
    dst_info->stored_copy_current = false;

    CallbackRequestFunction vk_callback = [&state = this->state, fence, transfer_cmd]() {
        const auto result = state.device.waitForFences(fence, vk::True, std::numeric_limits<uint64_t>::max());
        if (result != vk::Result::eSuccess)
            LOG_ERROR("Could not wait for the depth transfer fence.");

        state.device.destroyFence(fence);

        std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
        state.device.freeCommandBuffers(state.multithread_command_pool, transfer_cmd);
    };
    state.request_queue.push(CallbackRequest{ new CallbackRequestFunction(std::move(vk_callback)) });

    LOG_INFO_ONCE("Depth transfer done on the GPU: 0x{:08X} -> 0x{:08X} {}x{} (scaled {}x{})", src_address, dst_address, width, height, copy_width, copy_height);

    return true;
}

void VKSurfaceCache::resolve_ds_scene_end(bool scene_wrote_depth) {
    if (pending_ds_scene != nullptr && scene_wrote_depth)
        pending_ds_scene->depth_content_stored = pending_ds_scene_stores;
    if (pending_ds_scene != nullptr && scene_wrote_depth && pending_ds_scene_stores)
        pending_ds_scene->stored_copy_current = false;
    pending_ds_scene = nullptr;
}

static uint32_t ds_bytes_per_sample(const SceGxmDepthStencilFormat format) {
    switch (format) {
    case SCE_GXM_DEPTH_STENCIL_FORMAT_S8:
        return 1;
    case SCE_GXM_DEPTH_STENCIL_FORMAT_D16:
        return 2;
    default:
        return 4;
    }
}

SurfaceRetrieveResult VKSurfaceCache::retrieve_depth_stencil_for_framebuffer(SceGxmDepthStencilSurface *depth_stencil, const uint32_t width, const uint32_t height) {
    // when writing we use the render target size which is already upscaled
    int32_t memory_width = static_cast<int32_t>(width / state.res_multiplier);
    int32_t memory_height = static_cast<int32_t>(height / state.res_multiplier);

    const SurfaceTiling tiling = (depth_stencil->get_type() == SCE_GXM_DEPTH_STENCIL_SURFACE_LINEAR) ? SurfaceTiling::Linear : SurfaceTiling::Tiled;

    // the depth buffer is never downscaled, but scene start has already grown the render target to the sample grid unless the colour surface downscales, so only make up the difference here
    VKContext *scene_context = reinterpret_cast<VKContext *>(state.context);
    uint32_t samples_per_texel_x = 1;
    uint32_t samples_per_texel_y = 1;
    if (!scene_context || scene_context->record.color_surface.downscale) {
        if (target->multisample_mode != SCE_GXM_MULTISAMPLE_NONE)
            samples_per_texel_y = 2;
        if (target->multisample_mode == SCE_GXM_MULTISAMPLE_4X)
            samples_per_texel_x = 2;
    }
    memory_width *= static_cast<int32_t>(samples_per_texel_x);
    memory_height *= static_cast<int32_t>(samples_per_texel_y);

    const bool is_stencil_only = depth_stencil->depth_data.address() == 0;
    DepthStencilSurfaceCacheInfo *cached_info = nullptr;

    if (!is_stencil_only) {
        auto it = depth_address_lookup.find(depth_stencil->depth_data.address());
        if (it != depth_address_lookup.end())
            cached_info = it->second;
    } else {
        auto it = stencil_address_lookup.find(depth_stencil->stencil_data.address());
        if (it != stencil_address_lookup.end())
            cached_info = it->second;
    }

    const uint64_t attach_scene = scene_context ? scene_context->scene_timestamp : 0;

    if (cached_info != nullptr) {
        // this the most recently used depth-stencil surface
        ds_surface_queue.set_as_mru(cached_info);
        if (scene_context)
            cached_info->last_attached_frame = state.frame_timestamp;
        cached_info->prev_attach_scene = cached_info->last_attach_scene;
        cached_info->last_attach_scene = attach_scene;

        const bool need_remake = cached_info->texture.width < width
            || cached_info->texture.height < height
            || cached_info->stride_samples != depth_stencil->get_stride()
            || cached_info->tiling != tiling;

        if (!need_remake) {
            if (depth_stencil->force_store && cached_info->texture.width == width && cached_info->texture.height == height
                && (cached_info->samples_per_texel_x != samples_per_texel_x || cached_info->samples_per_texel_y != samples_per_texel_y)) {
                LOG_INFO_ONCE("Depth-stencil surface 0x{:08X} is now filled with {}x{} samples per texel (it was {}x{})", depth_stencil->depth_data.address(),
                    samples_per_texel_x, samples_per_texel_y, cached_info->samples_per_texel_x, cached_info->samples_per_texel_y);
                cached_info->samples_per_texel_x = samples_per_texel_x;
                cached_info->samples_per_texel_y = samples_per_texel_y;
                cached_info->memory_width = memory_width;
                cached_info->memory_height = memory_height;
                cached_info->multisample_mode = target->multisample_mode;
                cached_info->total_bytes = ds_bytes_per_sample(depth_stencil->get_format()) * depth_stencil->get_stride() * static_cast<uint32_t>(memory_height);
            }

            // MSAA passes rasterise at the sample rate, so a pass whose colour surface downscales
            // draws through a viewport half the size of the pass that filled the shared depth/stencil
            constexpr bool disable_ds_resample = false;

            VKContext *ctx = reinterpret_cast<VKContext *>(state.context);
            uint32_t sx = 1, sy = 1;
            if (!disable_ds_resample
                && target->multisample_mode != SCE_GXM_MULTISAMPLE_NONE && ctx && ctx->record.color_surface.downscale
                && !depth_stencil->force_store) {
                sy = 2;
                if (target->multisample_mode == SCE_GXM_MULTISAMPLE_4X)
                    sx = 2;
            }
            vkutil::Image &full = cached_info->texture;
            const uint32_t src_w = width * sx;
            const uint32_t src_h = height * sy;
            const vk::FormatFeatureFlags blit_feats = vk::FormatFeatureFlagBits::eBlitSrc | vk::FormatFeatureFlagBits::eBlitDst;
            if ((sx > 1 || sy > 1) && full.image && full.width >= src_w && full.height >= src_h
                && (state.physical_device.getFormatProperties(full.format).optimalTilingFeatures & blit_feats) == blit_feats) {
                if (!cached_info->sample_rate_copy || cached_info->sample_rate_copy->width != width || cached_info->sample_rate_copy->height != height) {
                    if (cached_info->sample_rate_copy) {
                        destroy_framebuffers(cached_info->sample_rate_copy->view);
                        state.frame().destroy_queue.add_image(*cached_info->sample_rate_copy);
                        cached_info->sample_rate_copy.reset();
                    }
                    cached_info->sample_rate_copy = std::make_unique<vkutil::Image>(width, height, full.format);
                    cached_info->sample_rate_copy->init_image(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eSampled);
                }
                vkutil::Image &resampled = *cached_info->sample_rate_copy;
                vk::CommandBuffer cmd_buffer = reinterpret_cast<VKContext *>(state.context)->prerender_cmd;
                full.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
                resampled.transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
                const std::array<vk::Offset3D, 2> src_bounds{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(src_w - (sx - 1)), static_cast<int32_t>(src_h - (sy - 1)), 1 } };
                const std::array<vk::Offset3D, 2> dst_bounds{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(width), static_cast<int32_t>(height), 1 } };
                const auto region_for = [&](vk::ImageAspectFlagBits aspect) {
                    const vk::ImageSubresourceLayers layers{ aspect, 0, 0, 1 };
                    return vk::ImageBlit{
                        .srcSubresource = layers,
                        .srcOffsets = src_bounds,
                        .dstSubresource = layers,
                        .dstOffsets = dst_bounds
                    };
                };
                const std::array<vk::ImageBlit, 2> blit_regions{
                    region_for(vk::ImageAspectFlagBits::eDepth),
                    region_for(vk::ImageAspectFlagBits::eStencil)
                };
                cmd_buffer.blitImage(full.image, vk::ImageLayout::eTransferSrcOptimal, resampled.image, vk::ImageLayout::eTransferDstOptimal, blit_regions, vk::Filter::eNearest);
                full.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
                resampled.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
                LOG_INFO_ONCE("Depth/stencil resampled to the MSAA sample rate for a downscaling pass: "
                              "{}x{} region of {}x{} -> {}x{}",
                    src_w, src_h, full.width, full.height, width, height);
                return { resampled.view, &resampled };
            }

            return {
                cached_info->texture.view,
                &cached_info->texture
            };
        }
    } else {
        // retrieve a new depth stencil
        cached_info = ds_surface_queue.get_lru();
    }

    // erase it if it was used previously
    if (cached_info->surface.depth_data)
        depth_address_lookup.erase(cached_info->surface.depth_data.address());
    if (cached_info->surface.stencil_data)
        stencil_address_lookup.erase(cached_info->surface.stencil_data.address());
    if (cached_info->texture.image)
        destroy_surface(*cached_info);

    // update the lookup info
    ds_surface_queue.set_as_mru(cached_info);
    if (scene_context)
        cached_info->last_attached_frame = state.frame_timestamp;
    if (depth_stencil->depth_data)
        depth_address_lookup[depth_stencil->depth_data.address()] = cached_info;
    if (depth_stencil->stencil_data)
        stencil_address_lookup[depth_stencil->stencil_data.address()] = cached_info;

    cached_info->surface = *depth_stencil;
    cached_info->prev_attach_scene = 0;
    cached_info->last_attach_scene = attach_scene;
    cached_info->memory_width = memory_width;
    cached_info->memory_height = memory_height;
    cached_info->samples_per_texel_x = samples_per_texel_x;
    cached_info->samples_per_texel_y = samples_per_texel_y;
    cached_info->multisample_mode = target->multisample_mode;
    cached_info->stride_samples = depth_stencil->get_stride();
    cached_info->tiling = tiling;
    cached_info->total_bytes = ds_bytes_per_sample(depth_stencil->get_format()) * depth_stencil->get_stride() * memory_height;

    vkutil::Image &image = cached_info->texture;

    // use prerender cmd in case we read from the depth buffer (although I really doubt this could happen)
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    vk::CommandBuffer cmd_buffer = context->prerender_cmd;

    image.width = width;
    image.height = height;
    image.format = state.deep_stencil_use;
    image.layout = vkutil::ImageLayout::Undefined;
    image.init_image(vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eSampled);

    image.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
    vk::ClearDepthStencilValue clear_value{
        .depth = 1.0,
        .stencil = 0
    };
    cmd_buffer.clearDepthStencilImage(image.image, vk::ImageLayout::eTransferDstOptimal, clear_value, vkutil::ds_subresource_range);
    image.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);

    return {
        image.view,
        &image
    };
}

// a Vita reads a stencil through an 8-bit texture as normalized values while a Vulkan stencil view returns the raw integers
TextureLookupResult VKSurfaceCache::stencil_as_texture(DepthStencilSurfaceCacheInfo &info, vkutil::Image &source, const SceGxmTexture &gxm_texture, const Address surface_address) {
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    const SceGxmTextureFormat gxm_format = gxm::get_format(gxm_texture);
    const vk::Format format = gxm::get_base_format(gxm_format) == SCE_GXM_TEXTURE_BASE_FORMAT_S8 ? vk::Format::eR8Snorm : vk::Format::eR8Unorm;
    const vk::ComponentMapping swizzle = texture::translate_swizzle(gxm_format);

    StencilTextureCopy *copy = nullptr;
    for (StencilTextureCopy &candidate : info.stencil_copies) {
        if (candidate.source == source.image && candidate.image.format == format && candidate.image.width == source.width && candidate.image.height == source.height
            && candidate.swizzle.r == swizzle.r && candidate.swizzle.g == swizzle.g && candidate.swizzle.b == swizzle.b && candidate.swizzle.a == swizzle.a) {
            copy = &candidate;
            break;
        }
    }
    if (!copy) {
        StencilTextureCopy &created = info.stencil_copies.emplace_back();
        created.source = source.image;
        created.swizzle = swizzle;
        created.image = vkutil::Image(source.width, source.height, format);
        created.image.init_image(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst, swizzle);
        created.staging = vkutil::Buffer(static_cast<vk::DeviceSize>(source.width) * source.height);
        created.staging.init_buffer(vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);
        copy = &created;
        static uint32_t created_count = 0;
        if (++created_count <= 32 || created_count % 1000 == 0)
            LOG_INFO("[STENCILTEX] #{}: the stencil of depth-stencil surface 0x{:08X} ({}x{}) is read by a texture of format 0x{:08X}: copied into {} once per scene",
                created_count, surface_address, source.width, source.height, static_cast<uint32_t>(gxm_format), vk::to_string(format));
    }

    if (copy->scene_timestamp != context->scene_timestamp) {
        copy->scene_timestamp = context->scene_timestamp;
        // use prerender cmd as we can't copy an image or use pipeline barriers in a render pass
        vk::CommandBuffer cmd = context->prerender_cmd;
        const vkutil::ImageLayout home = source.layout;
        const vk::ImageMemoryBarrier to_copy{
            .srcAccessMask = vk::AccessFlagBits::eDepthStencilAttachmentWrite | vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vkutil::get_underlying_layout(home),
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = source.image,
            .subresourceRange = vkutil::ds_subresource_range
        };
        const vk::BufferMemoryBarrier staging_free{
            .srcAccessMask = vk::AccessFlagBits::eTransferRead,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = copy->staging.buffer,
            .offset = 0,
            .size = VK_WHOLE_SIZE
        };
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eEarlyFragmentTests | vk::PipelineStageFlagBits::eLateFragmentTests | vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eTransfer, {}, {}, staging_free, to_copy);
        source.layout = vkutil::ImageLayout::TransferSrc;

        const vk::BufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = { vk::ImageAspectFlagBits::eStencil, 0, 0, 1 },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { source.width, source.height, 1 }
        };
        cmd.copyImageToBuffer(source.image, vk::ImageLayout::eTransferSrcOptimal, copy->staging.buffer, region);
        source.transition_to(cmd, home == vkutil::ImageLayout::Undefined ? vkutil::ImageLayout::DepthStencilReadOnly : home, vkutil::ds_subresource_range);

        const vk::BufferMemoryBarrier staging_written{
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = copy->staging.buffer,
            .offset = 0,
            .size = VK_WHOLE_SIZE
        };
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, staging_written, {});
        copy->image.transition_to_discard(cmd, vkutil::ImageLayout::TransferDst);
        vk::BufferImageCopy upload = region;
        upload.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eColor;
        cmd.copyBufferToImage(copy->staging.buffer, copy->image.image, vk::ImageLayout::eTransferDstOptimal, upload);
        copy->image.transition_to(cmd, vkutil::ImageLayout::SampledImage);
    }

    return TextureLookupResult{
        copy->image.view,
        vkutil::ImageLayout::SampledImage,
        format
    };
}

std::optional<TextureLookupResult> VKSurfaceCache::retrieve_depth_stencil_as_texture(const SceGxmTexture &texture, TextureViewport *texture_viewport) {
    SceGxmTextureBaseFormat base_format = gxm::get_base_format(gxm::get_format(texture));
    bool can_be_depth = false;
    bool can_be_stencil = false;
    bool rgba_alias = false;

    uint32_t bytes_per_sample = 4;
    switch (base_format) {
        // 8bit stencil
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8:
    case SCE_GXM_TEXTURE_BASE_FORMAT_S8:
        bytes_per_sample = 1;
        can_be_stencil = true;
        break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_U16:
        bytes_per_sample = 2;
        [[fallthrough]];
    case SCE_GXM_TEXTURE_BASE_FORMAT_X8U24:
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32:
    case SCE_GXM_TEXTURE_BASE_FORMAT_F32M:
        can_be_depth = true;
        break;
        // S8D24 words as colour
    case SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8:
        rgba_alias = true;
        can_be_depth = true;
        break;
    default:
        break;
    }
    int32_t memory_width = gxm::get_width(texture);
    int32_t memory_height = gxm::get_height(texture);

    // the scene sampling a depth texture that is not served draws from memory the surface cache never filled
    const auto missed = [&]() -> std::optional<TextureLookupResult> {
        if (can_be_depth && !rgba_alias)
            note_depth_read_miss();
        return std::nullopt;
    };

    SurfaceTiling tiling;
    uint32_t stride_samples;

    switch (texture.texture_type()) {
    case SCE_GXM_TEXTURE_LINEAR:
        tiling = SurfaceTiling::Linear;
        stride_samples = align(memory_width, 8);
        break;
    case SCE_GXM_TEXTURE_LINEAR_STRIDED:
        tiling = SurfaceTiling::Linear;
        stride_samples = (gxm::get_stride_in_bytes(texture) * 8) / gxm::bits_per_pixel(base_format);
        break;
    case SCE_GXM_TEXTURE_TILED:
        tiling = SurfaceTiling::Tiled;
        stride_samples = align(memory_width, 32);
        break;
    default:
        // a depth/stencil is never swizzled
        return missed();
    }

    if (stride_samples % 32 != 0)
        // a depth/stencil always has a stride which is a multiple of the tile size
        return missed();

    // take upscaling into account
    uint32_t width = scaled_size(static_cast<uint32_t>(memory_width), state.res_multiplier, "depth surface read as a texture, width");
    uint32_t height = scaled_size(static_cast<uint32_t>(memory_height), state.res_multiplier, "depth surface read as a texture, height");
    uint32_t total_bytes = bytes_per_sample * stride_samples * memory_height;

    const uint32_t address = texture.data_addr << 2;
    uint32_t surface_address = 0;
    DepthStencilSurfaceCacheInfo *found_info = nullptr;

    auto surface_rows_allocated = [](const DepthStencilSurfaceCacheInfo *info) -> uint32_t {
        if (info->memory_height <= 0)
            return 0;
        const uint32_t rows = static_cast<uint32_t>(info->memory_height);
        return (info->tiling == SurfaceTiling::Tiled) ? align(rows, 32u) : rows;
    };

    if (can_be_depth) {
        // get the first depth surface with an address lower or equal to address
        auto it = depth_address_lookup.upper_bound(address);
        if (it != depth_address_lookup.begin()) {
            --it;

            uint32_t surface_bytes = it->second->total_bytes;
            if (it->second->memory_height > 0)
                surface_bytes = (surface_bytes / static_cast<uint32_t>(it->second->memory_height)) * surface_rows_allocated(it->second);

            // the texture must be contained entirely in the depth surface
            if (address + total_bytes <= it->first + surface_bytes) {
                surface_address = it->first;
                found_info = it->second;
            }
        }
    }
    if (!found_info && can_be_stencil) {
        // get the first stencil surface with an address lower or equal to address
        auto it = stencil_address_lookup.upper_bound(address);
        if (it != stencil_address_lookup.begin()) {
            --it;

            // note: we don't support sampling the stencil from a D24S8 depth-stencil
            // so we can assume any stencil uses only 1 byte per sample
            uint32_t surface_bytes = it->second->stride_samples * surface_rows_allocated(it->second) * 1;

            // the texture must be contained entirely in the stencil surface
            if (address + total_bytes <= it->first + surface_bytes) {
                surface_address = it->first;
                found_info = it->second;
            }
        }
    }

    if (found_info == nullptr)
        return missed();

    DepthStencilSurfaceCacheInfo &cached_info = *found_info;
    cached_info.texture_reads++;
    const bool from_stored = serves_stored_depth(cached_info);
    if (rgba_alias)
        return retrieve_depth_as_rgba_alias(texture, texture_viewport, cached_info, address - surface_address, tiling, stride_samples, width, height);

    if (tiling != cached_info.tiling || stride_samples != cached_info.stride_samples)
        return missed();

    // we sample from it, set the surface as most recently used
    ds_surface_queue.set_as_mru(found_info);

    width /= cached_info.samples_per_texel_x;
    height /= cached_info.samples_per_texel_y;

    const bool is_stencil = can_be_stencil;

    const uint32_t delta_samples = (address - surface_address) / bytes_per_sample;
    uint32_t delta_col_samples = delta_samples % stride_samples;
    uint32_t delta_row_samples = delta_samples / stride_samples;

    vk::ImageView ds_attachment = reinterpret_cast<VKContext *>(state.context)->current_ds_view;
    const bool reading_ds_attachment = cached_info.texture.view == ds_attachment;
    const bool same_dimension = memory_width == cached_info.memory_width
        && memory_height == cached_info.memory_height
        && delta_col_samples == 0
        && delta_row_samples == 0;

    if (!reading_ds_attachment && (state.features.use_texture_viewport || same_dimension)) {
        // we can just sample from the surface itself

        // we must create a new read-only view if it is not already present
        vk::ImageView &img_view = from_stored ? (is_stencil ? cached_info.stored_stencil_view : cached_info.stored_depth_view) : (is_stencil ? cached_info.stencil_view : cached_info.depth_view);
        if (!img_view) {
            vk::ImageSubresourceRange range = vkutil::ds_subresource_range;
            range.aspectMask = is_stencil ? vk::ImageAspectFlagBits::eStencil : vk::ImageAspectFlagBits::eDepth;
            vk::ImageViewCreateInfo view_info{
                .image = from_stored ? cached_info.stored_copy->image : cached_info.texture.image,
                .viewType = vk::ImageViewType::e2D,
                .format = state.deep_stencil_use,
                .components = {},
                .subresourceRange = range
            };
            img_view = state.device.createImageView(view_info);
        }

        const float inv_surface_width = 1 / static_cast<float>(cached_info.memory_width);
        const float inv_surface_height = 1 / static_cast<float>(cached_info.memory_height);
        if (state.features.use_texture_viewport) {
            texture_viewport->offset = {
                delta_col_samples * inv_surface_width,
                delta_row_samples * inv_surface_height
            };
            texture_viewport->ratio = {
                memory_width * inv_surface_width,
                memory_height * inv_surface_height
            };
        }

        if (is_stencil)
            return stencil_as_texture(cached_info, from_stored ? *cached_info.stored_copy : cached_info.texture, texture, surface_address);

        return TextureLookupResult{
            img_view,
            vkutil::ImageLayout::DepthStencilReadOnly,
            state.deep_stencil_use
        };
    }

    const uint64_t scene_timestamp = reinterpret_cast<VKContext *>(state.context)->scene_timestamp;

    int read_surface_idx = -1;
    for (int i = 0; i < cached_info.read_surfaces.size(); i++) {
        auto &read_surface = cached_info.read_surfaces[i];
        if (read_surface.rgba_alias_format == 0
            && read_surface.depth_view.width == width
            && read_surface.depth_view.height == height
            && read_surface.delta_row == delta_row_samples
            && read_surface.delta_col == delta_col_samples) {
            read_surface_idx = i;
            break;
        }
    }

    if (read_surface_idx == -1) {
        // no compatible read surface found

        DepthSurfaceView read_only{
            .depth_view = vkutil::Image(width, height, state.deep_stencil_use),
            .scene_timestamp = 0,
            .delta_col = delta_col_samples,
            .delta_row = delta_row_samples,
        };
        read_only.depth_view.init_image(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst);
        // we want a texture view with only the depth or stencil aspect bit
        // TODO: not efficient
        state.device.destroy(read_only.depth_view.view);
        read_only.depth_view.view = nullptr;

        read_surface_idx = cached_info.read_surfaces.size();
        cached_info.read_surfaces.emplace_back(std::move(read_only));
    }

    DepthSurfaceView &read_only = cached_info.read_surfaces[read_surface_idx];
    vkutil::Image &img_view = is_stencil ? read_only.stencil_view : read_only.depth_view;

    if (!img_view.view) {
        vk::ImageSubresourceRange range = vkutil::ds_subresource_range;
        range.aspectMask = is_stencil ? vk::ImageAspectFlagBits::eStencil : vk::ImageAspectFlagBits::eDepth;
        vk::ImageViewCreateInfo view_info{
            .image = read_only.depth_view.image,
            .viewType = vk::ImageViewType::e2D,
            .format = state.deep_stencil_use,
            .components = {},
            .subresourceRange = range
        };
        img_view.view = state.device.createImageView(view_info);
        img_view.layout = vkutil::ImageLayout::SampledImage;
    }

    if (is_stencil && read_only.scene_timestamp == scene_timestamp)
        return stencil_as_texture(cached_info, read_only.depth_view, texture, surface_address);

    // copy the depth stencil only once per scene
    if (read_only.scene_timestamp == scene_timestamp)
        return TextureLookupResult{
            img_view.view,
            img_view.layout,
            img_view.format
        };

    read_only.scene_timestamp = scene_timestamp;

    // use prerender cmd as we can't copy an image or use pipeline barriers in a render pass
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    vk::CommandBuffer cmd_buffer = context->prerender_cmd;

    delta_row_samples = static_cast<uint32_t>(delta_row_samples * state.res_multiplier) / cached_info.samples_per_texel_y;
    delta_col_samples = static_cast<uint32_t>(delta_col_samples * state.res_multiplier) / cached_info.samples_per_texel_x;

    read_only.depth_view.transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);

    vkutil::Image &source = from_stored ? *cached_info.stored_copy : cached_info.texture;
    source.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
    vk::ImageSubresourceLayers layers = vkutil::color_subresource_layer;
    layers.aspectMask = vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;

    // a same-aspect request for fewer samples at the surface start is a lower-resolution VIEW of the whole surface, and a fullscreen effect samples it with 0..1 UVs, so it must be scaled into and not cropped
    const uint32_t src_width = cached_info.texture.width - delta_col_samples;
    const uint32_t src_height = cached_info.texture.height - delta_row_samples;
    const bool downscaled_view = delta_col_samples == 0 && delta_row_samples == 0
        && (width < src_width || height < src_height)
        && static_cast<uint64_t>(src_width) * height == static_cast<uint64_t>(src_height) * width;

    if (downscaled_view) {
        const std::array<vk::Offset3D, 2> src_bounds{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(src_width), static_cast<int32_t>(src_height), 1 } };
        const std::array<vk::Offset3D, 2> dst_bounds{ vk::Offset3D{ 0, 0, 0 }, vk::Offset3D{ static_cast<int32_t>(width), static_cast<int32_t>(height), 1 } };
        const auto region_for = [&](vk::ImageAspectFlagBits aspect) {
            const vk::ImageSubresourceLayers aspect_layers{ aspect, 0, 0, 1 };
            return vk::ImageBlit{
                .srcSubresource = aspect_layers,
                .srcOffsets = src_bounds,
                .dstSubresource = aspect_layers,
                .dstOffsets = dst_bounds
            };
        };
        const std::array<vk::ImageBlit, 2> blit_regions{
            region_for(vk::ImageAspectFlagBits::eDepth),
            region_for(vk::ImageAspectFlagBits::eStencil)
        };
        // a depth/stencil blit must use nearest filtering
        cmd_buffer.blitImage(source.image, vk::ImageLayout::eTransferSrcOptimal, read_only.depth_view.image, vk::ImageLayout::eTransferDstOptimal, blit_regions, vk::Filter::eNearest);
    } else {
        vk::ImageCopy image_copy{
            .srcSubresource = layers,
            .srcOffset = { static_cast<int>(delta_col_samples), static_cast<int>(delta_row_samples), 0 },
            .dstSubresource = layers,
            .dstOffset = { 0, 0, 0 },
            .extent = { std::min(width, src_width), std::min(height, src_height), 1U }
        };
        cmd_buffer.copyImage(source.image, vk::ImageLayout::eTransferSrcOptimal, read_only.depth_view.image, vk::ImageLayout::eTransferDstOptimal, image_copy);
    }

    // transition back
    source.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
    read_only.depth_view.transition_to(cmd_buffer, vkutil::ImageLayout::SampledImage, vkutil::ds_subresource_range);

    if (is_stencil)
        return stencil_as_texture(cached_info, read_only.depth_view, texture, surface_address);

    return TextureLookupResult{
        img_view.view,
        img_view.layout,
        img_view.format
    };
}

static constexpr uint64_t DEPTH_ALIAS_MAX_AGE_FRAMES = 2;

std::optional<TextureLookupResult> VKSurfaceCache::retrieve_depth_as_rgba_alias(const SceGxmTexture &texture, TextureViewport *texture_viewport, DepthStencilSurfaceCacheInfo &cached_info,
    const uint32_t offset_bytes, const SurfaceTiling tiling, const uint32_t stride_samples, const uint32_t width, const uint32_t height) {
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    const vk::Format depth_format = cached_info.texture.format;
    const bool float_depth = depth_format == vk::Format::eD32SfloatS8Uint;
    const uint32_t delta_col_samples = (offset_bytes / 4) % stride_samples;
    const uint32_t delta_row_samples = (offset_bytes / 4) / stride_samples;
    const uint32_t source_x = static_cast<uint32_t>(delta_col_samples * state.res_multiplier);
    const uint32_t source_y = static_cast<uint32_t>(delta_row_samples * state.res_multiplier);

    if (tiling != cached_info.tiling || stride_samples != cached_info.stride_samples
        || (tiling == SurfaceTiling::Tiled && offset_bytes != 0)
        || cached_info.surface.get_format() != SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24
        || cached_info.multisample_mode != SCE_GXM_MULTISAMPLE_NONE
        || (!float_depth && depth_format != vk::Format::eD24UnormS8Uint)
        || state.frame_timestamp - cached_info.last_attached_frame > DEPTH_ALIAS_MAX_AGE_FRAMES
        || width == 0 || height == 0
        || static_cast<uint64_t>(source_x) + width > cached_info.texture.width
        || static_cast<uint64_t>(source_y) + height > cached_info.texture.height
        || !ensure_depth_alias_pipeline())
        return std::nullopt;

    const vk::DeviceSize max_range = state.physical_device_properties.limits.maxStorageBufferRange;
    const uint32_t band_rows = static_cast<uint32_t>(std::min<vk::DeviceSize>(height, (max_range - 3) / 5 / width));
    const vk::DeviceSize band_texels = static_cast<vk::DeviceSize>(width) * band_rows;
    if (band_rows == 0 || !ensure_depth_alias_scratch(band_texels * 4 + align(band_texels, 4)))
        return std::nullopt;

    ds_surface_queue.set_as_mru(&cached_info);

    const SceGxmTextureFormat texture_format = gxm::get_format(texture);
    const vk::Format alias_format = texture.gamma_mode ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm;
    DepthSurfaceView *alias = nullptr;
    for (auto &read_surface : cached_info.read_surfaces) {
        if (read_surface.rgba_alias_format == static_cast<uint32_t>(texture_format)
            && read_surface.depth_view.format == alias_format
            && read_surface.depth_view.width == width
            && read_surface.depth_view.height == height
            && read_surface.delta_col == delta_col_samples
            && read_surface.delta_row == delta_row_samples) {
            alias = &read_surface;
            break;
        }
    }
    if (!alias) {
        DepthSurfaceView view{
            .depth_view = vkutil::Image(width, height, alias_format),
            .scene_timestamp = 0,
            .delta_col = delta_col_samples,
            .delta_row = delta_row_samples,
            .rgba_alias_format = static_cast<uint32_t>(texture_format)
        };
        view.depth_view.init_image(vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst, texture::translate_swizzle(texture_format));
        cached_info.read_surfaces.emplace_back(std::move(view));
        alias = &cached_info.read_surfaces.back();
    }

    if (alias->scene_timestamp != context->scene_timestamp) {
        vk::CommandBuffer cmd_buffer = context->prerender_cmd;
        vkutil::Image &source = serves_stored_depth(cached_info) ? *cached_info.stored_copy : cached_info.texture;

        source.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
        alias->depth_view.transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst);
        cmd_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, depth_alias_pipeline);
        cmd_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, depth_alias_pipeline_layout, 0, depth_alias_desc_set, {});

        vk::BufferMemoryBarrier barrier{
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = depth_alias_scratch.buffer,
            .offset = 0,
            .size = VK_WHOLE_SIZE
        };
        for (uint32_t y = 0; y < height; y += band_rows) {
            const uint32_t rows = std::min(band_rows, height - y);
            const uint32_t count = width * rows;

            barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
            cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, barrier, {});

            const std::array<vk::BufferImageCopy, 2> to_buffer{
                vk::BufferImageCopy{
                    .bufferOffset = 0,
                    .imageSubresource = { vk::ImageAspectFlagBits::eDepth, 0, 0, 1 },
                    .imageOffset = { static_cast<int32_t>(source_x), static_cast<int32_t>(source_y + y), 0 },
                    .imageExtent = { width, rows, 1 } },
                vk::BufferImageCopy{
                    .bufferOffset = static_cast<vk::DeviceSize>(count) * 4,
                    .imageSubresource = { vk::ImageAspectFlagBits::eStencil, 0, 0, 1 },
                    .imageOffset = { static_cast<int32_t>(source_x), static_cast<int32_t>(source_y + y), 0 },
                    .imageExtent = { width, rows, 1 } }
            };
            cmd_buffer.copyImageToBuffer(source.image, vk::ImageLayout::eTransferSrcOptimal, depth_alias_scratch.buffer, to_buffer);

            barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
            cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader, {}, {}, barrier, {});

            const std::array<uint32_t, 4> params{ width, rows, count, float_depth ? 1u : 0u };
            cmd_buffer.pushConstants(depth_alias_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), params.data());
            cmd_buffer.dispatch((width + 7) / 8, (rows + 7) / 8, 1);

            barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
            barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead;
            cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, barrier, {});

            const vk::BufferImageCopy to_image{
                .bufferOffset = 0,
                .imageSubresource = vkutil::color_subresource_layer,
                .imageOffset = { 0, static_cast<int32_t>(y), 0 },
                .imageExtent = { width, rows, 1 }
            };
            cmd_buffer.copyBufferToImage(depth_alias_scratch.buffer, alias->depth_view.image, vk::ImageLayout::eTransferDstOptimal, to_image);
        }

        source.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
        alias->depth_view.transition_to(cmd_buffer, vkutil::ImageLayout::SampledImage);
        alias->scene_timestamp = context->scene_timestamp;
    }

    if (texture_viewport)
        *texture_viewport = TextureViewport{};
    return TextureLookupResult{
        alias->depth_view.view,
        alias->depth_view.layout,
        alias->depth_view.format
    };
}

static Framebuffer empty_framebuffer{};
// Vulkan gives sRGB formats no storage-image support, and the fragment shader already converts for itself
static constexpr bool COLOR_STORAGE_VIEW_IS_LINEAR = true;

vk::ImageView VKSurfaceCache::color_storage_view(ColorSurfaceCacheInfo &info) {
    if (!COLOR_STORAGE_VIEW_IS_LINEAR || info.texture.format != vk::Format::eR8G8B8A8Srgb)
        return info.texture.view;

    if (!info.linear_storage_view) {
        // a storage image must use an identity component mapping, which is what the surface view uses too
        const vk::ImageViewCreateInfo view_info{
            .image = info.texture.image,
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eR8G8B8A8Unorm,
            .components = vkutil::default_comp_mapping,
            .subresourceRange = vkutil::color_subresource_range
        };
        info.linear_storage_view = state.device.createImageView(view_info);
    }

    return info.linear_storage_view;
}

Framebuffer &VKSurfaceCache::retrieve_framebuffer_handle(MemState &mem, SceGxmColorSurface *color, SceGxmDepthStencilSurface *depth_stencil,
    vk::RenderPass standard_render_pass, vk::RenderPass interlock_render_pass, vk::ImageView &color_view, vk::ImageView &ds_view,
    vk::ImageView &color_storage_view_out) {
    if (!target) {
        LOG_ERROR("Unable to retrieve framebuffer with no active render target!");
        return empty_framebuffer;
    }

    if (!color && !depth_stencil)
        LOG_ERROR_ONCE("Depth stencil and color surface are both null!");

    // might get modified by retrieve_color_surface_for_framebuffer
    state.pipeline_cache.can_use_deferred_compilation = true;

    // First retrieve separately the color surface and ds surface
    SurfaceRetrieveResult color_result;
    SurfaceRetrieveResult ds_result;

    if (color) {
        color_result = retrieve_color_surface_for_framebuffer(mem, color);
    } else {
        color_result.view = target->color.view;
        color_result.base_image = &target->color;
        last_written_surface = nullptr;
    }

    if (depth_stencil) {
        ds_result = retrieve_depth_stencil_for_framebuffer(depth_stencil, target->width, target->height);
    } else {
        ds_result.view = target->depthstencil.view;
        ds_result.base_image = &target->depthstencil;
    }

    color_view = color_result.view;
    ds_view = ds_result.view;
    color_storage_view_out = color_result.storage_view ? color_result.storage_view : color_result.view;

    std::pair<vk::ImageView, vk::ImageView> key = { color_view, ds_view };
    const uint64_t color_serial = color_result.base_image->creation_serial;
    const uint64_t raw_serial = color_result.raw_image ? color_result.raw_image->creation_serial : 0;
    const uint64_t ds_serial = ds_result.base_image->creation_serial;
    auto it = framebuffer_array.find(key);

    if (it != framebuffer_array.end()) {
        Framebuffer &cached = it->second;
        if (cached.base_image == color_result.base_image && cached.raw_image == color_result.raw_image && cached.ds_image == ds_result.base_image
            && cached.color_serial == color_serial && cached.raw_serial == raw_serial && cached.ds_serial == ds_serial) {
            // we already created a framebuffer for this pair
            return cached;
        }
        static uint32_t stale_hits = 0;
        if (++stale_hits <= 16 || stale_hits % 1000 == 0)
            LOG_WARN("Cached framebuffer for colour view 0x{:X} and depth-stencil view 0x{:X} was built on images since destroyed: rebuilt (#{})",
                std::bit_cast<uint64_t>(color_view), std::bit_cast<uint64_t>(ds_view), stale_hits);
        vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;
        destroy_queue.add(cached.standard);
        destroy_queue.add(cached.shader_interlock);
        framebuffer_array.erase(it);
    }

    // make the framebuffer as big as possible
    const uint32_t framebuffer_width = std::min(color_result.base_image->width, ds_result.base_image->width);
    const uint32_t framebuffer_height = std::min(color_result.base_image->height, ds_result.base_image->height);

    vk::FramebufferCreateInfo fb_info{
        .renderPass = standard_render_pass,
        .width = framebuffer_width,
        .height = framebuffer_height,
        .layers = 1
    };
    vk::ImageView attachments[] = { color_result.view, color_result.raw_image ? color_result.raw_image->view : ds_result.view, ds_result.view };
    fb_info.setAttachments(attachments);
    fb_info.attachmentCount = color_result.raw_image ? 3 : 2;
    vk::Framebuffer fb_standard = state.device.createFramebuffer(fb_info);

    vk::Framebuffer fb_interlock = nullptr;
    if (state.features.support_shader_interlock) {
        // we also need to create the framebuffer for shader interlock
        fb_info.renderPass = interlock_render_pass;
        fb_info.pAttachments = &attachments[2];
        fb_info.attachmentCount = 1;
        fb_interlock = state.device.createFramebuffer(fb_info);
    }

    return (framebuffer_array[key] = { fb_standard, fb_interlock, color_result.base_image, framebuffer_width, framebuffer_height, color_result.raw_image, ds_result.base_image,
                color_serial, raw_serial, ds_serial });
}

std::map<Address, ColorSurfaceCacheInfo *>::iterator VKSurfaceCache::find_color_surface_containing(Address address, uint32_t size) {
    // the guard keeps small transfers on their existing exact-match path
    constexpr uint32_t min_surface_read_size = KiB(16);
    if (size < min_surface_read_size)
        return color_address_lookup.end();

    auto it = color_address_lookup.upper_bound(address);
    if (it == color_address_lookup.begin())
        return color_address_lookup.end();
    --it;

    const auto contains = [&](const std::map<Address, ColorSurfaceCacheInfo *>::iterator &i) {
        return address >= i->first
            && static_cast<uint64_t>(address) + size <= static_cast<uint64_t>(i->first) + i->second->total_bytes;
    };

    if (contains(it))
        return it;
    if (it == color_address_lookup.begin())
        return color_address_lookup.end();
    --it;
    return contains(it) ? it : color_address_lookup.end();
}

bool VKSurfaceCache::has_newer_overlapping_surface(const ColorSurfaceCacheInfo &surface) const {
    const uint64_t begin = surface.data.address();
    const uint64_t end = begin + surface.total_bytes;
    for (const auto &[base, info] : color_address_lookup) {
        if (info == &surface || base >= end || static_cast<uint64_t>(base) + info->total_bytes <= begin)
            continue;
        if (info->last_scene_rendered > surface.last_scene_rendered)
            return true;
    }
    return false;
}

void use_cached_copy(BufferSyncRequest &request, const ColorSurfaceCacheInfo &surface, const int32_t x0, const int32_t y0, const int32_t x1, const int32_t y1) {
    const int32_t copied_x1 = surface.post_sync_x0 + static_cast<int32_t>(surface.post_sync_width);
    const int32_t copied_y1 = surface.post_sync_y0 + static_cast<int32_t>(surface.post_sync_height);
    if (!surface.cached_copy_ready || x0 < surface.post_sync_x0 || y0 < surface.post_sync_y0 || x1 > copied_x1 || y1 > copied_y1)
        return;
    request.cached_in = &surface;
    request.generation = surface.generation;
    request.cached_offset = request.location - surface.data.address();
}

const uint8_t *VKSurfaceCache::cached_copy_rows(const BufferSyncRequest &request, std::unique_lock<std::mutex> &lock) {
    if (!request.cached_in)
        return nullptr;
    lock = std::unique_lock<std::mutex>(post_sync_mutex);
    if (request.cached_in->generation != request.generation) {
        lock.unlock();
        return nullptr;
    }
    const vkutil::Buffer &copy = *request.cached_in->cached_copy;
    state.allocator.invalidateAllocation(copy.allocation, request.cached_offset, request.size);
    return static_cast<const uint8_t *>(copy.mapped_data) + request.cached_offset;
}

static BufferSyncRequest mirror_copy_back_request(const VKState &state, const ColorSurfaceCacheInfo &surface) {
    if (!DOUBLE_BUFFER_IMMEDIATE_COPY_BACK || state.mapping_method != MappingMethod::DoubleBuffer || !surface.need_buffer_sync
        || surface.post_sync_width == 0 || surface.post_sync_height == 0)
        return {};
    const uint32_t bpp = gxm::bits_per_pixel(surface.format) / 8;
    const uint32_t x0 = static_cast<uint32_t>(surface.post_sync_x0);
    const uint32_t y0 = static_cast<uint32_t>(surface.post_sync_y0);
    if (surface.tiling == SurfaceTiling::Tiled) {
        const uint32_t x1 = x0 + surface.post_sync_width;
        const uint32_t y1 = y0 + surface.post_sync_height;
        if ((x0 % 32) != 0 || (y0 % 32) != 0 || ((x1 % 32) != 0 && x1 < surface.original_width) || ((y1 % 32) != 0 && y1 < surface.original_height))
            return {};
        const uint32_t tile_bytes = 1024 * bpp;
        const uint32_t row_stride = (align(static_cast<uint32_t>(surface.original_width), 32) >> 5) * tile_bytes;
        const uint32_t row_bytes = ((align(x1, 32) - x0) >> 5) * tile_bytes;
        const uint32_t rows = (align(y1, 32) - y0) >> 5;
        BufferSyncRequest request{ surface.data.address() + (y0 >> 5) * row_stride + (x0 >> 5) * tile_bytes, (rows - 1) * row_stride + row_bytes, row_stride, row_bytes, rows };
        use_cached_copy(request, surface, x0, y0, x1, y1);
        return request;
    }
    const uint32_t row_bytes = surface.post_sync_width * bpp;
    BufferSyncRequest request{ surface.data.address() + y0 * surface.stride_bytes + x0 * bpp, (surface.post_sync_height - 1) * surface.stride_bytes + row_bytes,
        surface.stride_bytes, row_bytes, surface.post_sync_height };
    use_cached_copy(request, surface, x0, y0, x0 + surface.post_sync_width, y0 + surface.post_sync_height);
    return request;
}

BufferSyncRequest VKSurfaceCache::scene_copy_back_request(const ColorSurfaceCacheInfo &surface) const {
    if (surface.post_sync_width == 0 || surface.post_sync_height == 0)
        return {};
    const uint32_t bpp = gxm::bits_per_pixel(surface.format) / 8;
    const uint32_t x0 = static_cast<uint32_t>(surface.post_sync_x0);
    const uint32_t y0 = static_cast<uint32_t>(surface.post_sync_y0);
    if (surface.tiling == SurfaceTiling::Tiled) {
        const uint32_t tile_bytes = 1024 * bpp;
        const uint32_t row_stride = (align(static_cast<uint32_t>(surface.original_width), 32) >> 5) * tile_bytes;
        const uint32_t tx0 = x0 >> 5;
        const uint32_t ty0 = y0 >> 5;
        const uint32_t row_bytes = ((align(x0 + surface.post_sync_width, 32) >> 5) - tx0) * tile_bytes;
        const uint32_t rows = (align(y0 + surface.post_sync_height, 32) >> 5) - ty0;
        BufferSyncRequest request{ surface.data.address() + ty0 * row_stride + tx0 * tile_bytes, (rows - 1) * row_stride + row_bytes, row_stride, row_bytes, rows };
        use_cached_copy(request, surface, x0, y0, x0 + surface.post_sync_width, y0 + surface.post_sync_height);
        return request;
    }
    const uint32_t row_bytes = surface.post_sync_width * bpp;
    BufferSyncRequest request{ surface.data.address() + y0 * surface.stride_bytes + x0 * bpp, (surface.post_sync_height - 1) * surface.stride_bytes + row_bytes,
        surface.stride_bytes, row_bytes, surface.post_sync_height };
    use_cached_copy(request, surface, x0, y0, x0 + surface.post_sync_width, y0 + surface.post_sync_height);
    return request;
}

static const uint8_t *mirror_rows(VKState &state, const BufferSyncRequest &request) {
    const auto it = state.mapped_memories.lower_bound(request.location);
    if (it == state.mapped_memories.end() || static_cast<uint64_t>(it->first) + it->second.size < static_cast<uint64_t>(request.location) + request.size)
        return nullptr;
    const vkutil::Buffer *const buffer = std::get_if<vkutil::Buffer>(&it->second.buffer_impl);
    return (buffer && buffer->mapped_data) ? static_cast<const uint8_t *>(buffer->mapped_data) + (request.location - it->first) : nullptr;
}

static void copy_mirror_to_guest(VKState &state, MemState &mem, const BufferSyncRequest &request) {
    const uint8_t *src = mirror_rows(state, request);
    if (!src) {
        LOG_ERROR("Buffer Sync request for {}-{} is not fully mapped", log_hex(request.location), log_hex(request.location + request.size));
        return;
    }
    std::unique_lock<std::mutex> cached_copy_lock;
    if (const uint8_t *const cached = state.surface_cache.cached_copy_rows(request, cached_copy_lock))
        src = cached;
    surface_sync_internal_write = true;
    for (uint32_t row = 0; row < request.row_count; row++)
        memcpy_to_guest(mem, request.location + row * request.row_stride, src + static_cast<size_t>(row) * request.row_stride, request.row_bytes);
    surface_sync_internal_write = false;
}

bool VKSurfaceCache::check_for_surface(MemState &mem, Address source_address, CallbackRequestFunction &callback, Address target_address, uint32_t source_size) {
    if (!state.features.enable_memory_mapping || state.disable_surface_sync)
        return false;

    if (target_address)
        note_cpu_write(target_address);

    if (vector_utils::find_index(cpu_surfaces_changed, source_address) != -1) {
        // there is a transfer operation pending on this surface, just add the callback after and we are done
        state.request_queue.push(CallbackRequest{ new CallbackRequestFunction(std::move(callback)) });

        if (target_address)
            cpu_surfaces_changed.push_back(target_address);
        return true;
    }

    auto it = color_address_lookup.find(source_address);
    if (it == color_address_lookup.end()) {
        it = find_color_surface_containing(source_address, source_size);
        if (it == color_address_lookup.end())
            return false;
        LOG_INFO_ONCE("[XFER] transfer source 0x{:08X} is a sub-rectangle of the surface at 0x{:08X}; syncing it before the CPU read", source_address, it->first);
    }

    auto &surface = *it->second;
    VKContext &context = *static_cast<VKContext *>(state.context);
    // a surface rendered frames ago is up to date in memory only if it was written back since or the CPU wrote over it
    const bool stale = surface.last_frame_rendered + MAX_FRAMES_RENDERING <= state.frame_timestamp;
    const bool sync_stale = stale && surface.written_back_scene < surface.last_scene_rendered && !*surface.dirty && !has_newer_overlapping_surface(surface);
    const bool double_buffer_copy_back = DOUBLE_BUFFER_IMMEDIATE_COPY_BACK && state.mapping_method == MappingMethod::DoubleBuffer;
    const bool mirror_only = double_buffer_copy_back && surface.gpu_read_sync_only;
    if (stale && !sync_stale)
        return false;

    // we found something
    if (!*surface.need_surface_sync || sync_stale || mirror_only) {
        // first send the command to sync the surface with the GPU
        *surface.need_surface_sync = true;

        // we shouldn't have a command buffer being used, but just in case
        vk::CommandBuffer prev_cmd = context.render_cmd;

        // for the time being, just create a temp command buffer / fence
        // That's not the best approach but I guess it works
        vk::CommandBuffer surface_cmd = nullptr;
        vk::Fence fence = state.device.createFence({});
        ColorSurfaceCacheInfo *returned_info = nullptr;
        {
            std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
            surface_cmd = vkutil::create_single_time_command(state.device, state.multithread_command_pool);

            context.render_cmd = surface_cmd;
            // this can run mid-scene so the scene's own surface must survive the sync
            ColorSurfaceCacheInfo *const prev_last_written = last_written_surface;
            last_written_surface = &surface;
            // this write-back is for a CPU reader so it has to reach guest memory
            const bool gpu_read_sync_only = surface.gpu_read_sync_only;
            if (double_buffer_copy_back)
                surface.gpu_read_sync_only = false;
            returned_info = perform_surface_sync();
            surface.gpu_read_sync_only = gpu_read_sync_only;
            last_written_surface = (prev_last_written == &surface) ? nullptr : prev_last_written;
            context.render_cmd = prev_cmd;

            surface_cmd.end();
        }
        // submit this command
        vk::SubmitInfo submit_info{};
        submit_info.setCommandBuffers(surface_cmd);
        state.general_queue.submit(submit_info, fence);

        // now we need to wait for the fence, then destroy it along with the command buffer
        // to prevent memory leaks
        CallbackRequestFunction vk_callback = [&state = this->state, fence, surface_cmd]() {
            auto result = state.device.waitForFences(fence, vk::True, std::numeric_limits<uint64_t>::max());
            if (result != vk::Result::eSuccess)
                LOG_ERROR("Could not wait for fences.");

            // destroy the objects
            state.device.destroyFence(fence);

            std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
            state.device.freeCommandBuffers(state.multithread_command_pool, surface_cmd);
        };
        state.request_queue.push(CallbackRequest{ new CallbackRequestFunction(std::move(vk_callback)) });

        if (returned_info) {
            const BufferSyncRequest copy_back = mirror_copy_back_request(state, *returned_info);
            if (copy_back.size)
                state.request_queue.push(copy_back);
            state.request_queue.push(PostSurfaceSyncRequest{ *returned_info });
        }
    }

    // now push the callback
    state.request_queue.push(CallbackRequest{ new CallbackRequestFunction(std::move(callback)) });

    if (target_address)
        cpu_surfaces_changed.push_back(target_address);

    return true;
}

void VKSurfaceCache::submit_immediate_surface_sync(ColorSurfaceCacheInfo &surface, MemState *mem, Address sync_addr, uint32_t sync_size) {
    VKContext &context = *static_cast<VKContext *>(state.context);

    // first send the command to sync the surface with the GPU
    *surface.need_surface_sync = true;

    // we shouldn't have a command buffer being used, but just in case
    vk::CommandBuffer prev_cmd = context.render_cmd;
    // this can be called mid-scene, so preserve the scene's last written surface
    ColorSurfaceCacheInfo *prev_last_written = last_written_surface;

    // for the time being, just create a temp command buffer / fence
    // That's not the best approach but I guess it works
    vk::CommandBuffer surface_cmd = nullptr;
    vk::Fence fence = state.device.createFence({});
    ColorSurfaceCacheInfo *returned_info = nullptr;
    {
        std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
        surface_cmd = vkutil::create_single_time_command(state.device, state.multithread_command_pool);

        context.render_cmd = surface_cmd;
        last_written_surface = &surface;
        // a CPU reader needs the write-back to reach guest memory
        const bool gpu_read_sync_only = surface.gpu_read_sync_only;
        if (DOUBLE_BUFFER_IMMEDIATE_COPY_BACK && mem != nullptr && state.mapping_method == MappingMethod::DoubleBuffer)
            surface.gpu_read_sync_only = false;
        returned_info = perform_surface_sync();
        surface.gpu_read_sync_only = gpu_read_sync_only;
        context.render_cmd = prev_cmd;
        last_written_surface = (prev_last_written == &surface) ? nullptr : prev_last_written;

        surface_cmd.end();
    }
    // submit this command
    vk::SubmitInfo submit_info{};
    submit_info.setCommandBuffers(surface_cmd);
    state.general_queue.submit(submit_info, fence);

    if (mem != nullptr) {
        // synchronous completion: the caller (a CPU operation like sceGxmTransfer) needs the
        // guest memory content to be correct and ordered exactly like the hardware transfer
        // unit would � wait for the copy and write guest RAM before returning
        auto result = state.device.waitForFences(fence, vk::True, std::numeric_limits<uint64_t>::max());
        if (result != vk::Result::eSuccess)
            LOG_ERROR("Could not wait for fences.");
        state.device.destroyFence(fence);
        {
            std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
            state.device.freeCommandBuffers(state.multithread_command_pool, surface_cmd);
        }

        if (returned_info) {
            const BufferSyncRequest copy_back = mirror_copy_back_request(state, *returned_info);
            if (copy_back.size)
                copy_mirror_to_guest(state, *mem, copy_back);
            surface_sync_internal_write = true;
            perform_post_surface_sync(*mem, PostSurfaceSyncRequest{ *returned_info });
            surface_sync_internal_write = false;
        }
        return;
    }

    // asynchronous completion: wait for the fence on the wait thread, then destroy it along
    // with the command buffer to prevent memory leaks
    CallbackRequestFunction vk_callback = [&state = this->state, fence, surface_cmd]() {
        auto result = state.device.waitForFences(fence, vk::True, std::numeric_limits<uint64_t>::max());
        if (result != vk::Result::eSuccess)
            LOG_ERROR("Could not wait for fences.");

        // destroy the objects
        state.device.destroyFence(fence);

        std::lock_guard<std::mutex> lock(state.multithread_pool_mutex);
        state.device.freeCommandBuffers(state.multithread_command_pool, surface_cmd);
    };
    state.request_queue.push(CallbackRequest{ new CallbackRequestFunction(std::move(vk_callback)) });

    if (returned_info) {
        const BufferSyncRequest copy_back = mirror_copy_back_request(state, *returned_info);
        if (copy_back.size)
            state.request_queue.push(copy_back);
        state.request_queue.push(PostSurfaceSyncRequest{ *returned_info });
    }
}

bool VKSurfaceCache::sync_surface_for_gpu_read(Address address, uint32_t size) {
    if (!state.features.enable_memory_mapping || state.disable_surface_sync)
        return false;

    // Range-based lookup: find the surface whose base address is <= address
    auto it = color_address_lookup.upper_bound(address);
    if (it == color_address_lookup.begin())
        return false;
    --it;

    // A smaller surface can shadow a larger one; check one entry back if needed.
    if (it->first != address) {
        const bool first_contained = address >= it->first
            && static_cast<uint64_t>(address) + size <= static_cast<uint64_t>(it->first) + it->second->total_bytes;
        if (!first_contained && it != color_address_lookup.begin()) {
            --it;
        }
    }

    auto &surface = *it->second;
    if (it->first != address) {
        constexpr uint32_t min_surface_read_size = KiB(16);
        const bool contained = address >= it->first
            && static_cast<uint64_t>(address) + size <= static_cast<uint64_t>(it->first) + surface.total_bytes;
        const bool engaged = contained && (size == 0 || size >= min_surface_read_size);
        if (!engaged)
            return false;
    }

    // if the surface has not been rendered recently, its memory content is as up to date as it gets
    if (surface.last_frame_rendered + MAX_FRAMES_RENDERING <= state.frame_timestamp)
        return false;

    // once need_surface_sync is set, the end-of-scene sync in perform_surface_sync keeps the
    // memory up to date every time the surface is rendered, so only the first read needs this
    if (!*surface.need_surface_sync) {
        // GPU-only readers don't need the data written back to guest RAM
        surface.gpu_read_sync_only = true;
        submit_immediate_surface_sync(surface, nullptr);
    }

    return true;
}

Address VKSurfaceCache::color_surface_limit(const Address address) const {
    auto it = color_address_lookup.upper_bound(address);
    const Address next = it == color_address_lookup.end() ? ~0u : it->first;
    if (it != color_address_lookup.begin()) {
        --it;
        if (static_cast<uint64_t>(it->first) + it->second->total_bytes > address)
            return address;
    }
    return next;
}

int VKSurfaceCache::sync_surfaces_for_cpu_read(MemState &mem, Address address, uint32_t size) {
    if (!state.features.enable_memory_mapping || state.disable_surface_sync || !state.context)
        return 0;

    const uint64_t range_end = static_cast<uint64_t>(address) + size;
    std::vector<ColorSurfaceCacheInfo *> to_sync;
    for (const auto &[base, info] : color_address_lookup) {
        if (base >= range_end || static_cast<uint64_t>(base) + info->total_bytes <= address)
            continue;
        const bool recent = info->last_frame_rendered + MAX_FRAMES_RENDERING > state.frame_timestamp;
        const bool cpu_newer = info->dirty && *info->dirty;
        if (recent && !cpu_newer)
            to_sync.push_back(info);
    }

    for (ColorSurfaceCacheInfo *info : to_sync)
        submit_immediate_surface_sync(*info, &mem);

    return static_cast<int>(to_sync.size());
}

ColorSurfaceCacheInfo *VKSurfaceCache::perform_surface_sync() {
    struct ForgetWrittenSurface {
        ColorSurfaceCacheInfo *&surface;
        ~ForgetWrittenSurface() {
            surface = nullptr;
        }
    } forget_written_surface{ last_written_surface };

    // surface sync is supported only if memory mapping is enabled
    if (!state.features.enable_memory_mapping)
        return nullptr;

    if (last_written_surface && last_written_surface->dirty && *last_written_surface->dirty
        && last_written_surface->original_width <= SMALL_LINEAR_SURFACE_LIMIT
        && last_written_surface->original_height <= SMALL_LINEAR_SURFACE_LIMIT) {
        // The guest wrote into this range after we rendered, so its bytes are newer than our image
        return nullptr;
    }

    if (last_written_surface == nullptr || !*last_written_surface->need_surface_sync) {
        return nullptr;
    }

    // repack-format surfaces (CPU-converted writeback) sync at most once per 25ms
    if (surface_sync_needs_f10_repack(*last_written_surface) || surface_sync_needs_se5_repack(*last_written_surface)) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_written_surface->last_repack_sync_time < std::chrono::milliseconds(25)) {
            f10_skip_count.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        last_written_surface->last_repack_sync_time = now;
        f10_sync_count.fetch_add(1, std::memory_order_relaxed);
    }

    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    vk::CommandBuffer cmd_buffer = context->render_cmd;

    const bool sync_from_raw = last_written_surface->raw_image && !last_written_surface->content_is_blended;
    vk::Image image_to_copy = sync_from_raw ? last_written_surface->raw_image->image : last_written_surface->texture.image;
    const vk::Format sync_format = sync_from_raw ? vk::Format::eR16G16B16A16Uint : last_written_surface->texture.format;
    vk::ImageLayout image_layout = vk::ImageLayout::eGeneral;

    {
        vk::ImageMemoryBarrier sync_src_barrier{
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image_to_copy,
            .subresourceRange = vkutil::color_subresource_range
        };
        cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, sync_src_barrier);
    }

    // this works for surface swizzles
    bool is_swizzle_identity = last_written_surface->swizzle.r == vk::ComponentSwizzle::eR;
    if (!is_swizzle_identity && !format_support_swizzle(last_written_surface->format)) {
        LOG_WARN_ONCE("Surface sync with swizzle not support on {}", vk::to_string(last_written_surface->texture.format));

        is_swizzle_identity = true;
    }

    const uint32_t pixel_stride = (last_written_surface->stride_bytes * 8) / gxm::bits_per_pixel(last_written_surface->format);
    const bool needs_copy_buffer = format_need_additional_memory(last_written_surface->format) || surface_sync_needs_u4u4u4u4_repack(*last_written_surface) || surface_sync_needs_f10_repack(*last_written_surface) || surface_sync_needs_se5_repack(*last_written_surface);
    const bool tiled_layout = last_written_surface->tiling == SurfaceTiling::Tiled;

    // The CPU repacks and in-place swizzle both walk memory as rows which tiled memory isn't
    if (tiled_layout && (needs_copy_buffer || !is_swizzle_identity))
        return nullptr;

    // For macrotile-sync surfaces at non-integer scale factors, clamp the sync
    // to only the rendered macroblocks.
    bool clamp_sync = false;
    int32_t sync_x0 = 0, sync_y0 = 0;
    uint32_t sync_w = last_written_surface->original_width;
    uint32_t sync_h = last_written_surface->original_height;

    if (state.res_multiplier != 1.0f
        && context->render_target && context->render_target->has_macroblock_sync
        && !sync_from_raw && !needs_copy_buffer
        && context->rendered_rect_x1 > context->rendered_rect_x0
        && context->rendered_rect_y1 > context->rendered_rect_y0) {
        int32_t nx0 = static_cast<int32_t>(context->rendered_rect_x0 / state.res_multiplier);
        int32_t ny0 = static_cast<int32_t>(context->rendered_rect_y0 / state.res_multiplier);
        int32_t nx1 = static_cast<int32_t>(context->rendered_rect_x1 / state.res_multiplier);
        int32_t ny1 = static_cast<int32_t>(context->rendered_rect_y1 / state.res_multiplier);

        if (nx0 > 0 || ny0 > 0
            || nx1 < static_cast<int32_t>(last_written_surface->original_width)
            || ny1 < static_cast<int32_t>(last_written_surface->original_height)) {
            clamp_sync = true;
            sync_x0 = nx0;
            sync_y0 = ny0;
            sync_w = static_cast<uint32_t>(nx1 - nx0);
            sync_h = static_cast<uint32_t>(ny1 - ny0);
        }
    }

    bool rt_clamped = false;
    if (state.surface_sync_clamp_rt && !sync_from_raw && !needs_copy_buffer
        && last_written_surface->rendered_w > 0 && last_written_surface->rendered_h > 0
        && (last_written_surface->rendered_w < last_written_surface->original_width || last_written_surface->rendered_h < last_written_surface->original_height)) {
        const int32_t lim_x1 = static_cast<int32_t>(last_written_surface->rendered_w);
        const int32_t lim_y1 = static_cast<int32_t>(last_written_surface->rendered_h);
        const int32_t cur_x1 = sync_x0 + static_cast<int32_t>(sync_w);
        const int32_t cur_y1 = sync_y0 + static_cast<int32_t>(sync_h);
        const int32_t new_x1 = std::min(cur_x1, lim_x1);
        const int32_t new_y1 = std::min(cur_y1, lim_y1);
        if (new_x1 < cur_x1 || new_y1 < cur_y1) {
            sync_w = static_cast<uint32_t>(std::max(0, new_x1 - sync_x0));
            sync_h = static_cast<uint32_t>(std::max(0, new_y1 - sync_y0));
            clamp_sync = true;
            rt_clamped = true;
        }
    }
    // a smaller re-bind at the same address keeps the bigger cache entry (its full size would overrun the bound surface)
    if (last_written_surface->bound_width > 0 && last_written_surface->bound_height > 0
        && (last_written_surface->bound_width < last_written_surface->original_width || last_written_surface->bound_height < last_written_surface->original_height)) {
        const int32_t cur_x1 = sync_x0 + static_cast<int32_t>(sync_w);
        const int32_t cur_y1 = sync_y0 + static_cast<int32_t>(sync_h);
        const int32_t new_x1 = std::min(cur_x1, static_cast<int32_t>(last_written_surface->bound_width));
        const int32_t new_y1 = std::min(cur_y1, static_cast<int32_t>(last_written_surface->bound_height));
        if (new_x1 < cur_x1 || new_y1 < cur_y1) {
            sync_w = static_cast<uint32_t>(std::max(0, new_x1 - sync_x0));
            sync_h = static_cast<uint32_t>(std::max(0, new_y1 - sync_y0));
            clamp_sync = true;
            rt_clamped = true;
        }
    }
    bool partial_scene_sync = false;
    if (is_small_writeback_surface(last_written_surface->tiling, last_written_surface->original_width, last_written_surface->original_height)) {
        const ColorSurfaceCacheInfo &ws = *last_written_surface;
        const bool covers_all = ws.written_x0 <= 0 && ws.written_y0 <= 0
            && ws.written_x1 >= static_cast<int32_t>(ws.original_width)
            && ws.written_y1 >= static_cast<int32_t>(ws.original_height);
        if (!covers_all) {
            // a surface drawn only in part (NFS Most Wanted's exposure meter atlas, read by the CPU) gives back just what
            // this scene drew: those pixels are fresh while the rest of our image may be older than guest memory
            const int32_t px0 = std::max(sync_x0, ws.scene_x0);
            const int32_t py0 = std::max(sync_y0, ws.scene_y0);
            const int32_t px1 = std::min(sync_x0 + static_cast<int32_t>(sync_w), ws.scene_x1);
            const int32_t py1 = std::min(sync_y0 + static_cast<int32_t>(sync_h), ws.scene_y1);
            if (ws.tiling != SurfaceTiling::Linear || needs_copy_buffer || px1 <= px0 || py1 <= py0)
                return nullptr;
            sync_x0 = px0;
            sync_y0 = py0;
            sync_w = static_cast<uint32_t>(px1 - px0);
            sync_h = static_cast<uint32_t>(py1 - py0);
            clamp_sync = true;
            rt_clamped = true;
            partial_scene_sync = true;
        }
    }

    bool skip_writeback = false;
    if (state.surface_sync_clamp_rt && !sync_from_raw && !needs_copy_buffer) {
        const ColorSurfaceCacheInfo &ws = *last_written_surface;
        if (ws.written_x1 <= ws.written_x0 || ws.written_y1 <= ws.written_y0) {
            // nothing was ever drawn into it: the GPU changed no memory, there is nothing to write back
            skip_writeback = true;
        } else {
            const int32_t cur_x0 = sync_x0, cur_y0 = sync_y0;
            const int32_t cur_x1 = sync_x0 + static_cast<int32_t>(sync_w), cur_y1 = sync_y0 + static_cast<int32_t>(sync_h);
            const int32_t nx0 = std::max(cur_x0, ws.written_x0), ny0 = std::max(cur_y0, ws.written_y0);
            const int32_t nx1 = std::min(cur_x1, ws.written_x1), ny1 = std::min(cur_y1, ws.written_y1);
            if (nx1 <= nx0 || ny1 <= ny0) {
                skip_writeback = true;
            } else if (nx0 != cur_x0 || ny0 != cur_y0 || nx1 != cur_x1 || ny1 != cur_y1) {
                sync_x0 = nx0;
                sync_y0 = ny0;
                sync_w = static_cast<uint32_t>(nx1 - nx0);
                sync_h = static_cast<uint32_t>(ny1 - ny0);
                clamp_sync = true;
                rt_clamped = true;
            }
        }
    }
    if (skip_writeback || sync_w == 0 || sync_h == 0)
        return nullptr;

    if (state.res_multiplier != 1.0f) {
        // scale back the image using a blit command first

        if (!last_written_surface->blit_image)
            last_written_surface->blit_image = std::make_unique<vkutil::Image>();

        vkutil::Image &blit_image = *last_written_surface->blit_image;

        if (blit_image.image && blit_image.format != sync_format) {
            state.frame().destroy_queue.add_image(blit_image);
            blit_image = vkutil::Image();
        }

        if (!blit_image.image) {
            blit_image.format = sync_format;
            blit_image.width = last_written_surface->original_width;
            blit_image.height = last_written_surface->original_height;

            blit_image.init_image(vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst);
            blit_image.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst);
        } else {
            if (clamp_sync)
                blit_image.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst);
            else
                blit_image.transition_to_discard(cmd_buffer, vkutil::ImageLayout::TransferDst);
        }

        int32_t src_x0 = 0, src_y0 = 0;
        int32_t src_x1 = last_written_surface->width, src_y1 = last_written_surface->height;
        int32_t dst_x0 = 0, dst_y0 = 0;
        int32_t dst_x1 = last_written_surface->original_width, dst_y1 = last_written_surface->original_height;

        if (clamp_sync) {
            if (rt_clamped) {
                src_x0 = static_cast<int32_t>(sync_x0 * state.res_multiplier);
                src_y0 = static_cast<int32_t>(sync_y0 * state.res_multiplier);
                src_x1 = static_cast<int32_t>((sync_x0 + static_cast<int32_t>(sync_w)) * state.res_multiplier);
                src_y1 = static_cast<int32_t>((sync_y0 + static_cast<int32_t>(sync_h)) * state.res_multiplier);
            } else {
                src_x0 = context->rendered_rect_x0;
                src_y0 = context->rendered_rect_y0;
                src_x1 = context->rendered_rect_x1;
                src_y1 = context->rendered_rect_y1;
            }
            dst_x0 = sync_x0;
            dst_y0 = sync_y0;
            dst_x1 = sync_x0 + static_cast<int32_t>(sync_w);
            dst_y1 = sync_y0 + static_cast<int32_t>(sync_h);
        }

        vk::ImageBlit blit{
            .srcSubresource = vkutil::color_subresource_layer,
            .srcOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ src_x0, src_y0, 0 }, vk::Offset3D{ src_x1, src_y1, 1 } },
            .dstSubresource = vkutil::color_subresource_layer,
            .dstOffsets = std::array<vk::Offset3D, 2>{ vk::Offset3D{ dst_x0, dst_y0, 0 }, vk::Offset3D{ dst_x1, dst_y1, 1 } },
        };
        const bool raw_words = last_written_surface->format == SCE_GXM_COLOR_BASE_FORMAT_F32 || last_written_surface->format == SCE_GXM_COLOR_BASE_FORMAT_F32F32;
        const vk::Filter sync_filter = (sync_from_raw || raw_words) ? vk::Filter::eNearest : vk::Filter::eLinear;
        cmd_buffer.blitImage(image_to_copy, image_layout, blit_image.image, vk::ImageLayout::eTransferDstOptimal, blit, sync_filter);

        blit_image.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc);
        image_to_copy = blit_image.image;
        image_layout = vk::ImageLayout::eTransferSrcOptimal;
    }

    vk::Buffer buffer;
    uint32_t offset;

    if (needs_copy_buffer) {
        if (!last_written_surface->copy_buffer)
            last_written_surface->copy_buffer = std::make_unique<vkutil::Buffer>();

        vkutil::Buffer &copy_buffer = *last_written_surface->copy_buffer;

        if (!copy_buffer.buffer) {
            copy_buffer.size = static_cast<vk::DeviceSize>(pixel_stride) * last_written_surface->original_height * vk::blockSize(last_written_surface->texture.format);
            // the CPU repack reads this whole buffer back so it must be host-cached. Reading write-combined memory costs ~60ms for a 4MB surface.
            copy_buffer.init_buffer(vk::BufferUsageFlagBits::eTransferDst, state.read_back_needs_cached_copy ? vkutil::vma_cached_readback_alloc : vkutil::vma_readback_alloc);
        }

        buffer = copy_buffer.buffer;
        offset = 0;

        last_written_surface->need_buffer_sync = false;
        last_written_surface->need_post_surface_sync = true;
    } else {
        std::tie(buffer, offset) = state.get_matching_mapping(last_written_surface->data);
        if (!buffer) {
            // no GPU mapping backs this memory meaning there is nowhere to copy the rendered image
            return nullptr;
        }
        if (tiled_layout) {
            // whole tiles can reach past stride x height when the height is not a multiple of 32 !
            const uint32_t tiled_bytes = (align(last_written_surface->original_width, 32) >> 5) * (align(last_written_surface->original_height, 32) >> 5) * 1024 * static_cast<uint32_t>(vk::blockSize(sync_format));
            const auto [end_buffer, end_offset] = state.get_matching_mapping(Ptr<void>(last_written_surface->data.address() + tiled_bytes - 1));
            if (end_buffer != buffer || end_offset != offset + tiled_bytes - 1)
                return nullptr;
        }
        last_written_surface->need_buffer_sync = !last_written_surface->gpu_read_sync_only;
        last_written_surface->need_post_surface_sync = !is_swizzle_identity;
    }

    // a post-sync converts only what this copy writes
    last_written_surface->post_sync_x0 = sync_x0;
    last_written_surface->post_sync_y0 = sync_y0;
    last_written_surface->post_sync_width = sync_w;
    last_written_surface->post_sync_height = sync_h;
    last_written_surface->partial_write_back = partial_scene_sync;

    vk::BufferImageCopy copy{
        .bufferOffset = offset,
        .bufferRowLength = pixel_stride,
        .bufferImageHeight = last_written_surface->original_height,
        .imageSubresource = vkutil::color_subresource_layer,
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { last_written_surface->original_width, last_written_surface->original_height, 1 }
    };

    if (clamp_sync) {
        const uint32_t block_size = static_cast<uint32_t>(vk::blockSize(sync_format));
        copy.bufferOffset = offset + (static_cast<uint32_t>(sync_y0) * pixel_stride + static_cast<uint32_t>(sync_x0)) * block_size;
        copy.imageOffset = { sync_x0, sync_y0, 0 };
        copy.imageExtent = { sync_w, sync_h, 1 };
    }

    const uint32_t texel_bytes = static_cast<uint32_t>(vk::blockSize(sync_format));
    vk::DeviceSize layout_bytes = static_cast<vk::DeviceSize>(pixel_stride) * last_written_surface->original_height * texel_bytes;
    std::vector<vk::BufferImageCopy> copies;
    if (tiled_layout) {
        // tiled memory holds 32x32 tiles one after another so every tile is copied straight into its own place
        const uint32_t tiles_per_row = align(last_written_surface->original_width, 32) >> 5;
        const uint32_t tile_rows = align(last_written_surface->original_height, 32) >> 5;
        const int32_t sync_x1 = std::min(sync_x0 + static_cast<int32_t>(sync_w), static_cast<int32_t>(last_written_surface->original_width));
        const int32_t sync_y1 = std::min(sync_y0 + static_cast<int32_t>(sync_h), static_cast<int32_t>(last_written_surface->original_height));
        layout_bytes = static_cast<vk::DeviceSize>(tiles_per_row) * tile_rows * 1024 * texel_bytes;
        copies.reserve(tiles_per_row * tile_rows);
        for (uint32_t ty = 0; ty < tile_rows; ty++) {
            for (uint32_t tx = 0; tx < tiles_per_row; tx++) {
                const int32_t tile_x0 = static_cast<int32_t>(tx << 5), tile_y0 = static_cast<int32_t>(ty << 5);
                const int32_t x0 = std::max(tile_x0, sync_x0), y0 = std::max(tile_y0, sync_y0);
                const int32_t x1 = std::min(tile_x0 + 32, sync_x1), y1 = std::min(tile_y0 + 32, sync_y1);
                if (x1 <= x0 || y1 <= y0)
                    continue;
                const uint32_t texel_in_tile = (static_cast<uint32_t>(y0 - tile_y0) << 5) | static_cast<uint32_t>(x0 - tile_x0);
                copies.push_back(vk::BufferImageCopy{
                    .bufferOffset = offset + (static_cast<vk::DeviceSize>(ty * tiles_per_row + tx) * 1024 + texel_in_tile) * texel_bytes,
                    .bufferRowLength = 32,
                    .bufferImageHeight = 32,
                    .imageSubresource = vkutil::color_subresource_layer,
                    .imageOffset = { x0, y0, 0 },
                    .imageExtent = { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0), 1 } });
            }
        }
    } else {
        copies.push_back(copy);
    }
    if (!copies.empty())
        cmd_buffer.copyImageToBuffer(image_to_copy, image_layout, buffer, copies);

    last_written_surface->cached_copy_ready = false;
    if (state.read_back_needs_cached_copy && !copies.empty()) {
        // not worth a second copy below this
        constexpr uint32_t min_cached_copy_bytes = KiB(4);
        // guest memory gets back whole tiles
        const bool can_be_read_back = !tiled_layout || ((sync_x0 | sync_y0 | sync_w | sync_h) % 32) == 0;
        const bool large_enough = sync_w * sync_h * texel_bytes >= min_cached_copy_bytes;
        const bool is_read_back = last_written_surface->need_buffer_sync && state.mapping_method == MappingMethod::DoubleBuffer;
        vk::Buffer cpu_buffer = needs_copy_buffer ? buffer : vk::Buffer();
        if (is_read_back && can_be_read_back && large_enough) {
            if (!last_written_surface->cached_copy) {
                last_written_surface->cached_copy = std::make_unique<vkutil::Buffer>(layout_bytes);
                last_written_surface->cached_copy->init_buffer(vk::BufferUsageFlagBits::eTransferDst, vkutil::vma_cached_readback_alloc);
            }
            const vkutil::Buffer &cached_copy = *last_written_surface->cached_copy;
            if (cached_copy.mapped_data && cached_copy.size >= layout_bytes) {
                for (vk::BufferImageCopy &region : copies)
                    region.bufferOffset -= offset;
                cmd_buffer.copyImageToBuffer(image_to_copy, image_layout, cached_copy.buffer, copies);
                cpu_buffer = cached_copy.buffer;
                last_written_surface->cached_copy_ready = true;
            }
        }
        if (cpu_buffer) {
            const vk::BufferMemoryBarrier host_read{
                .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
                .dstAccessMask = vk::AccessFlagBits::eHostRead,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = cpu_buffer,
                .offset = 0,
                .size = VK_WHOLE_SIZE
            };
            cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, {}, host_read, {});
        }
    }

    if (!last_written_surface->gpu_read_sync_only)
        last_written_surface->written_back_scene = last_written_surface->last_scene_rendered;

    ColorSurfaceCacheInfo *return_value = last_written_surface;
    last_written_surface = nullptr;

    return return_value;
}

template <typename T>
static void swizzle_text_T_2(T *pixels, uint32_t nb_pixel) {
    for (uint32_t i = 0; i < nb_pixel; i++) {
        std::swap(pixels[2 * i], pixels[2 * i + 1]);
    }
}

template <typename T, size_t type>
static void swizzle_text_T_4(T *pixels, uint32_t nb_pixel) {
    for (uint32_t i = 0; i < nb_pixel; i++) {
        if constexpr (type == 0) {
            // BGRA
            std::swap(pixels[4 * i], pixels[4 * i + 2]);
        } else if constexpr (type == 1) {
            // ABGR
            std::swap(pixels[4 * i], pixels[4 * i + 3]);
            std::swap(pixels[4 * i + 1], pixels[4 * i + 2]);
        } else {
            // ARGB
            T copy[] = { pixels[4 * i],
                pixels[4 * i + 1],
                pixels[4 * i + 2],
                pixels[4 * i + 3] };
            pixels[4 * i] = copy[3];
            pixels[4 * i + 1] = copy[0];
            pixels[4 * i + 2] = copy[1];
            pixels[4 * i + 3] = copy[2];
        }
    }
}

template <typename T>
static void swizzle_text_T(T *pixels, uint32_t nb_pixel, ColorSurfaceCacheInfo *surface) {
    // there can only be 2 or 4 component textures here
    if (vk::componentCount(surface->texture.format) == 2) {
        swizzle_text_T_2<T>(pixels, nb_pixel);
    } else {
        // find the swizzle
        // swizzles are inversed
        switch (surface->swizzle.r) {
        case vk::ComponentSwizzle::eB:
            // BGRA
            swizzle_text_T_4<T, 0>(pixels, nb_pixel);
            break;
        case vk::ComponentSwizzle::eA:
            // ABGR
            swizzle_text_T_4<T, 1>(pixels, nb_pixel);
            break;
        case vk::ComponentSwizzle::eG:
            // ARGB
            swizzle_text_T_4<T, 2>(pixels, nb_pixel);
            break;
        }
    }
}

template <typename T>
static void swizzle_rect_T(uint8_t *pixels, uint32_t pixel_stride, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, ColorSurfaceCacheInfo *surface) {
    const uint32_t components = vk::componentCount(surface->texture.format) == 2 ? 2 : 4;
    for (uint32_t y = y0; y < y0 + height; y++)
        swizzle_text_T<T>(reinterpret_cast<T *>(pixels) + (y * pixel_stride + x0) * components, width, surface);
}

PostSurfaceSyncRequest::PostSurfaceSyncRequest(ColorSurfaceCacheInfo &surface)
    : cache_info(&surface)
    , generation(surface.generation)
    , x0(surface.post_sync_x0)
    , y0(surface.post_sync_y0)
    , width(surface.post_sync_width)
    , height(surface.post_sync_height) {
}

void VKSurfaceCache::perform_post_surface_sync(const MemState &mem, const PostSurfaceSyncRequest &request) {
    ColorSurfaceCacheInfo *const surface = request.cache_info;
    if (surface == nullptr)
        return;

    const std::lock_guard<std::mutex> lock(post_sync_mutex);
    if (surface->generation != request.generation) {
        static std::atomic<uint32_t> dropped{ 0 };
        const uint32_t count = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (count <= 8 || count % 1000 == 0)
            LOG_WARN("Surface write-back dropped: its surface was destroyed before the copy finished ({} so far)", count);
        return;
    }

    const bool reads_copy_buffer = surface_sync_needs_u4u4u4u4_repack(*surface) || surface_sync_needs_f10_repack(*surface)
        || surface_sync_needs_se5_repack(*surface) || format_need_additional_memory(surface->format);
    if (reads_copy_buffer) {
        if (!surface->copy_buffer || !surface->copy_buffer->mapped_data)
            return;
        state.allocator.invalidateAllocation(surface->copy_buffer->allocation, 0, VK_WHOLE_SIZE);
    }

    const uint32_t pixel_stride = (surface->stride_bytes * 8) / gxm::bits_per_pixel(surface->format);
    uint8_t *pixels = surface->data.cast<uint8_t>().get(mem);

    if (surface_sync_needs_u4u4u4u4_repack(*surface)) {
        pack_rgba8_to_r4g4b4a4(pixels, static_cast<const uint8_t *>(surface->copy_buffer->mapped_data), pixel_stride, surface->original_width, surface->original_height, surface->swizzle);
        return;
    }

    if (surface_sync_needs_f10_repack(*surface)) {
        const auto t0 = std::chrono::steady_clock::now();
        pack_rgba16f_to_u2f10f10f10(pixels, static_cast<const uint8_t *>(surface->copy_buffer->mapped_data), pixel_stride, surface->original_height);
        f10_repack_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);

        return;
    }

    if (surface_sync_needs_se5_repack(*surface)) {
        pack_rgba16f_to_se5m9m9m9(pixels, static_cast<const uint8_t *>(surface->copy_buffer->mapped_data), pixel_stride, surface->original_height);
        return;
    }

    if (format_need_additional_memory(surface->format)) {
        // special case, use a custom function
        const bool is_swizzle_identity = surface->swizzle.r == vk::ComponentSwizzle::eR;
        if (!surface->sws_context) {
            const AVPixelFormat dst_fmt = is_swizzle_identity ? AV_PIX_FMT_RGB24 : AV_PIX_FMT_BGR24;
            surface->sws_context = sws_getContext(surface->original_width, surface->original_height, AV_PIX_FMT_RGB0, surface->original_width, surface->original_height, dst_fmt, 0, nullptr, nullptr, nullptr);
            assert(surface->sws_context != NULL);
        }

        int src_stride = pixel_stride * 4;
        int dst_stride = pixel_stride * 3;
        sws_scale(surface->sws_context, reinterpret_cast<const uint8_t *const *>(&surface->copy_buffer->mapped_data), &src_stride, 0, surface->original_height, &pixels, &dst_stride);
        return;
    }

    const uint32_t x0 = std::min<uint32_t>(static_cast<uint32_t>(request.x0), pixel_stride);
    const uint32_t y0 = std::min<uint32_t>(static_cast<uint32_t>(request.y0), surface->original_height);
    const uint32_t width = std::min<uint32_t>(request.width, pixel_stride - x0);
    const uint32_t height = std::min<uint32_t>(request.height, surface->original_height - y0);
    switch (vk::componentBits(surface->texture.format, 0)) {
    case 8:
        swizzle_rect_T<uint8_t>(pixels, pixel_stride, x0, y0, width, height, surface);
        break;
    case 16:
        swizzle_rect_T<uint16_t>(pixels, pixel_stride, x0, y0, width, height, surface);
        break;
    case 32:
        swizzle_rect_T<uint32_t>(pixels, pixel_stride, x0, y0, width, height, surface);
        break;
    }
}

void VKSurfaceCache::destroy_associated_framebuffers(const VKRenderTarget *render_target) {
    if (!render_target)
        return;

    destroy_framebuffers(render_target->color.view);
    destroy_framebuffers(render_target->depthstencil.view);
}

void VKSurfaceCache::note_cpu_write(const Address address) {
    auto it = color_address_lookup.upper_bound(address);
    if (it == color_address_lookup.begin())
        return;
    ColorSurfaceCacheInfo &info = *std::prev(it)->second;
    if (info.data.address() + info.total_bytes > address)
        info.last_frame_cpu_written = state.frame_timestamp;
}

vk::ImageView VKSurfaceCache::sourcing_color_surface_for_presentation(Ptr<const void> address, uint32_t pitch, Viewport &viewport, PresentSurfaceInfo *present_info) {
    // get closest surface with an address below address
    auto ite = color_address_lookup.upper_bound(address.address());
    if (ite == color_address_lookup.begin()) {
        return nullptr;
    }
    --ite;

    ColorSurfaceCacheInfo &info = *ite->second;
    if (info.data.address() + info.total_bytes <= address.address())
        // they do not overlap
        return nullptr;

    const uint64_t frame = state.frame_timestamp;
    if ((*info.dirty || info.last_frame_cpu_written > info.last_frame_rendered) && info.last_frame_rendered + 2 <= frame)
        return nullptr;

    if (info.stride_bytes == pitch * 4) {
        // In assumption the format is RGBA8
        const size_t data_delta = address.address() - ite->first;
        uint32_t limited_height = viewport.height;
        if ((data_delta % (pitch * 4)) == 0) {
            uint32_t start_sourced_line = static_cast<uint32_t>((data_delta / (pitch * 4)) * state.res_multiplier);
            if ((start_sourced_line + viewport.height) > info.height) {
                // Sometimes the surface is just missing a little bit of lines
                if (start_sourced_line < info.height) {
                    // Just limit the height and display it
                    limited_height = info.height - start_sourced_line;
                } else {
                    LOG_ERROR("Trying to present non-existent segment in cached color surface!");
                    return nullptr;
                }
            }

            // Compute position in texture
            viewport.offset_x = 0;
            viewport.offset_y = start_sourced_line;
            viewport.width = std::min(viewport.width, static_cast<uint32_t>(info.width));
            viewport.height = limited_height;
            viewport.texture_width = info.width;
            viewport.texture_height = info.height;

            if (present_info) {
                present_info->image = info.texture.image;
                present_info->plain_rgba8 = (info.swizzle == vkutil::rgba_mapping && info.texture.format == vk::Format::eR8G8B8A8Unorm);
            }

            if (info.swizzle == vkutil::rgba_mapping && info.texture.format == vk::Format::eR8G8B8A8Unorm)
                return info.texture.view;

            if (!info.alternate_view) {
                // create a view with the right swizzle and without gamma correction
                vk::ImageViewCreateInfo view_info{
                    .image = info.texture.image,
                    .viewType = vk::ImageViewType::e2D,
                    .format = vk::Format::eR8G8B8A8Unorm,
                    .components = vkutil::color_to_texture_swizzle(info.swizzle, vkutil::rgba_mapping),
                    .subresourceRange = vkutil::color_subresource_range
                };
                info.alternate_view = state.device.createImageView(view_info);
            }

            return info.alternate_view;
        }
    }

    return nullptr;
}

std::vector<uint32_t> VKSurfaceCache::dump_frame(Ptr<const void> address, uint32_t width, uint32_t height, uint32_t pitch) {
    // get closest surface with an address below address
    auto ite = color_address_lookup.upper_bound(address.address());
    if (ite == color_address_lookup.begin()) {
        return {};
    }
    --ite;

    const ColorSurfaceCacheInfo &info = *ite->second;

    const uint32_t data_delta = address.address() - ite->first;
    const uint32_t pitch_byte = pitch * 4;
    if (info.stride_bytes != pitch_byte || data_delta % pitch_byte != 0)
        return {};

    const uint32_t line_delta = static_cast<uint32_t>((data_delta / pitch_byte) * state.res_multiplier);
    if (line_delta >= info.height)
        return {};

    const uint32_t real_height = std::min(height, info.height - line_delta);

    std::vector<uint32_t> frame(width * height, 0);

    // we need a temporary buffer and command buffer for this
    // this is a raii buffer, it will be destroyed at the end of this function
    vkutil::Buffer temp_buff(width * height * 4);
    temp_buff.init_buffer(vk::BufferUsageFlagBits::eTransferDst, vkutil::vma_mapped_alloc);
    vk::CommandBuffer cmd_buffer = vkutil::create_single_time_command(state.device, state.general_command_pool);

    // layout is general, we can directly copy from it
    vk::BufferImageCopy image_copy{
        .bufferOffset = 0,
        .bufferRowLength = width,
        .bufferImageHeight = height,
        .imageSubresource = vkutil::color_subresource_layer,
        .imageOffset = { 0, static_cast<int>(line_delta), 0 },
        .imageExtent = { width, real_height, 1 }
    };
    cmd_buffer.copyImageToBuffer(info.texture.image, vk::ImageLayout::eGeneral, temp_buff.buffer, image_copy);

    // this will cause a waitIdle, not an issue
    vkutil::end_single_time_command(state.device, state.general_queue, state.general_command_pool, cmd_buffer);

    // on non-coherent staging memory the CPU would read stale data without an explicit invalidate
    const vk::MemoryPropertyFlags dump_mem_props = state.allocator.getAllocationMemoryProperties(temp_buff.allocation);
    if (!(dump_mem_props & vk::MemoryPropertyFlagBits::eHostCoherent))
        state.allocator.invalidateAllocation(temp_buff.allocation, 0, VK_WHOLE_SIZE);

    memcpy(frame.data(), temp_buff.mapped_data, frame.size() * 4);

    return frame;
}

void VKSurfaceCache::ensure_reinterpret_pipeline() {
    if (reinterpret_pipeline)
        return;

    const fs::path shader_path = state.static_assets / "shaders-builtin/vulkan" / "surface_cast_reinterpret.comp.spv";
    reinterpret_shader = vkutil::load_shader(state.device, shader_path);

    // point sampler used only so the shader can texelFetch the store
    vk::SamplerCreateInfo sampler_info{
        .magFilter = vk::Filter::eNearest,
        .minFilter = vk::Filter::eNearest,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge
    };
    reinterpret_sampler = state.device.createSampler(sampler_info);

    // set 0: binding 0 = store (combined image sampler), binding 1 = cast (storage image)
    std::array<vk::DescriptorSetLayoutBinding, 2> bindings{};
    bindings[0] = vk::DescriptorSetLayoutBinding{
        .binding = 0,
        .descriptorType = vk::DescriptorType::eCombinedImageSampler,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute
    };
    bindings[1] = vk::DescriptorSetLayoutBinding{
        .binding = 1,
        .descriptorType = vk::DescriptorType::eStorageImage,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute
    };
    vk::DescriptorSetLayoutCreateInfo layout_info{};
    layout_info.setBindings(bindings);
    reinterpret_desc_layout = state.device.createDescriptorSetLayout(layout_info);

    vk::PushConstantRange push_range{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(ReinterpretPushConstants)
    };
    vk::PipelineLayoutCreateInfo pl_info{};
    pl_info.setSetLayouts(reinterpret_desc_layout);
    pl_info.setPushConstantRanges(push_range);
    reinterpret_pipeline_layout = state.device.createPipelineLayout(pl_info);

    vk::PipelineShaderStageCreateInfo stage{
        .stage = vk::ShaderStageFlagBits::eCompute,
        .module = reinterpret_shader,
        .pName = "main"
    };
    vk::ComputePipelineCreateInfo pipeline_info{
        .stage = stage,
        .layout = reinterpret_pipeline_layout
    };
    reinterpret_pipeline = state.device.createComputePipeline(nullptr, pipeline_info).value;

    constexpr uint32_t NB_SETS = 256;
    std::array<vk::DescriptorPoolSize, 2> pool_sizes{
        vk::DescriptorPoolSize{ vk::DescriptorType::eCombinedImageSampler, NB_SETS },
        vk::DescriptorPoolSize{ vk::DescriptorType::eStorageImage, NB_SETS }
    };
    vk::DescriptorPoolCreateInfo pool_info{ .maxSets = NB_SETS };
    pool_info.setPoolSizes(pool_sizes);
    reinterpret_desc_pool = state.device.createDescriptorPool(pool_info);

    std::vector<vk::DescriptorSetLayout> layouts(NB_SETS, reinterpret_desc_layout);
    vk::DescriptorSetAllocateInfo alloc_info{ .descriptorPool = reinterpret_desc_pool };
    alloc_info.setSetLayouts(layouts);
    reinterpret_desc_sets = state.device.allocateDescriptorSets(alloc_info);
    reinterpret_desc_idx = 0;
}

bool VKSurfaceCache::ensure_depth_alias_pipeline() {
    if (depth_alias_pipeline)
        return true;
    if (depth_alias_unavailable)
        return false;

    if (!(state.physical_device_queue_families[state.general_family_index].queueFlags & vk::QueueFlagBits::eCompute)) {
        LOG_ERROR("The graphics queue has no compute support, a U8U8U8U8 texture over a depth buffer will read guest memory instead");
        depth_alias_unavailable = true;
        return false;
    }
    const fs::path shader_path = state.static_assets / "shaders-builtin/vulkan" / "depth_alias_pack.comp.spv";
    depth_alias_shader = vkutil::load_shader(state.device, shader_path);
    if (!depth_alias_shader) {
        LOG_ERROR("Could not load {}, a U8U8U8U8 texture over a depth buffer will read guest memory instead", shader_path);
        depth_alias_unavailable = true;
        return false;
    }

    const vk::DescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = vk::DescriptorType::eStorageBuffer,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute
    };
    vk::DescriptorSetLayoutCreateInfo layout_info{};
    layout_info.setBindings(binding);
    depth_alias_desc_layout = state.device.createDescriptorSetLayout(layout_info);

    const vk::PushConstantRange push_range{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = 4 * sizeof(uint32_t)
    };
    vk::PipelineLayoutCreateInfo pl_info{};
    pl_info.setSetLayouts(depth_alias_desc_layout);
    pl_info.setPushConstantRanges(push_range);
    depth_alias_pipeline_layout = state.device.createPipelineLayout(pl_info);

    const vk::ComputePipelineCreateInfo pipeline_info{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = depth_alias_shader,
            .pName = "main" },
        .layout = depth_alias_pipeline_layout
    };
    depth_alias_pipeline = state.device.createComputePipeline(nullptr, pipeline_info).value;
    return true;
}

bool VKSurfaceCache::ensure_depth_alias_scratch(const vk::DeviceSize size) {
    if (depth_alias_scratch.buffer && depth_alias_scratch.size >= size)
        return true;

    vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;
    destroy_queue.add_buffer(depth_alias_scratch);
    destroy_queue.add(depth_alias_desc_pool);
    depth_alias_desc_set = nullptr;

    depth_alias_scratch = vkutil::Buffer(size);
    depth_alias_scratch.init_buffer(vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);

    const vk::DescriptorPoolSize pool_size{ vk::DescriptorType::eStorageBuffer, 1 };
    vk::DescriptorPoolCreateInfo pool_info{ .maxSets = 1 };
    pool_info.setPoolSizes(pool_size);
    depth_alias_desc_pool = state.device.createDescriptorPool(pool_info);

    vk::DescriptorSetAllocateInfo alloc_info{ .descriptorPool = depth_alias_desc_pool };
    alloc_info.setSetLayouts(depth_alias_desc_layout);
    depth_alias_desc_set = state.device.allocateDescriptorSets(alloc_info).front();

    const vk::DescriptorBufferInfo buffer_info{ depth_alias_scratch.buffer, 0, VK_WHOLE_SIZE };
    vk::WriteDescriptorSet write{
        .dstSet = depth_alias_desc_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer
    };
    write.setBufferInfo(buffer_info);
    state.device.updateDescriptorSets(write, {});
    return true;
}

void VKSurfaceCache::note_shader_written_memory(const Address address, const uint32_t size) {
    for (auto &range : shader_written_memory) {
        if (range.first == address) {
            range.second = std::max(range.second, size);
            return;
        }
    }
    if (shader_written_memory.size() >= 64)
        shader_written_memory.erase(shader_written_memory.begin());
    shader_written_memory.emplace_back(address, size);
}

uint32_t clamp_to_mapping(const VKState &state, const Address address, const uint64_t size) {
    const auto mapping = state.mapped_memories.lower_bound(address);
    if (mapping == state.mapped_memories.end() || static_cast<uint64_t>(mapping->first) + mapping->second.size <= address)
        return 0;
    return static_cast<uint32_t>(std::min<uint64_t>(size, static_cast<uint64_t>(mapping->first) + mapping->second.size - address));
}

void VKSurfaceCache::upload_guest_samples(DepthStencilSurfaceCacheInfo &info, const vk::ImageAspectFlagBits aspect, const uint64_t device_address, const uint32_t sample_bytes, const bool upscaled) {
    const bool is_depth = aspect == vk::ImageAspectFlagBits::eDepth;
    const uint32_t src_width = upscaled ? info.texture.width : std::min(static_cast<uint32_t>(info.memory_width), info.stride_samples);
    const uint32_t src_height = upscaled ? info.texture.height : static_cast<uint32_t>(info.memory_height);
    const uint32_t src_stride = (upscaled ? info.texture.width : info.stride_samples) * sample_bytes;
    const uint32_t dst_width = std::min(info.texture.width, static_cast<uint32_t>(std::lround(info.memory_width * state.res_multiplier / info.samples_per_texel_x)));
    const uint32_t dst_height = std::min(info.texture.height, static_cast<uint32_t>(std::lround(info.memory_height * state.res_multiplier / info.samples_per_texel_y)));
    const vk::DeviceSize staged_bytes = align(static_cast<vk::DeviceSize>(dst_width) * dst_height * (is_depth ? 4 : 1), 4);
    if (dst_width == 0 || dst_height == 0 || !ensure_stencil_upload_scratch(staged_bytes))
        return;

    vk::CommandBuffer cmd_buffer = reinterpret_cast<VKContext *>(state.context)->prerender_cmd;
    // the stores of earlier scenes and the previous upload's copy
    const vk::MemoryBarrier before{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferRead,
        .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
    };
    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eVertexShader | vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eComputeShader, {}, before, {}, {});
    cmd_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, stencil_upload_pipeline);
    cmd_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, stencil_upload_pipeline_layout, 0, stencil_upload_desc_set, {});
    const uint32_t output_kind = !is_depth ? 0 : (info.texture.format == vk::Format::eD32SfloatS8Uint ? 1 : 2);
    const std::array<uint32_t, 10> params{ static_cast<uint32_t>(device_address & ~uint64_t(3)), static_cast<uint32_t>(device_address >> 32),
        static_cast<uint32_t>(device_address & 3), src_stride, src_width, src_height, dst_width, dst_height, sample_bytes, output_kind };
    cmd_buffer.pushConstants(stencil_upload_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), params.data());
    const uint32_t groups = static_cast<uint32_t>((staged_bytes / 4 + 63) / 64);
    const uint32_t groups_x = std::min(groups, state.physical_device_properties.limits.maxComputeWorkGroupCount[0]);
    cmd_buffer.dispatch(groups_x, (groups + groups_x - 1) / groups_x, 1);
    const vk::MemoryBarrier staged{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eTransferRead
    };
    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer, {}, staged, {}, {});
    info.texture.transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
    const vk::BufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = dst_width,
        .bufferImageHeight = dst_height,
        .imageSubresource = { aspect, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { dst_width, dst_height, 1 }
    };
    cmd_buffer.copyBufferToImage(stencil_upload_scratch.buffer, info.texture.image, vk::ImageLayout::eTransferDstOptimal, region);
    info.texture.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
}

static bool is_linear_s8d24(const DepthStencilSurfaceCacheInfo &info) {
    return info.texture.image && info.surface.get_format() == SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24 && info.tiling == SurfaceTiling::Linear
        && (info.texture.format == vk::Format::eD32SfloatS8Uint || info.texture.format == vk::Format::eD24UnormS8Uint);
}

static void make_room(VKState &state, vkutil::Buffer &buffer, const vk::DeviceSize bytes, const vk::BufferUsageFlags extra_usage) {
    if (buffer.buffer && buffer.size >= bytes)
        return;
    state.frame().destroy_queue.add_buffer(buffer);
    buffer = vkutil::Buffer(bytes);
    buffer.init_buffer(vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress | extra_usage);
}

UpscaledCopy VKSurfaceCache::upscaled_copy(VKContext &context, const Address address, const bool is_store) {
    const vk::Extent2D target = context.last_viewport;
    if (address == 0 || target.width == 0 || target.height == 0)
        return {};

    const auto ratio = [](const uint32_t surface_pixels, const uint32_t target_pixels) {
        return static_cast<uint32_t>((static_cast<uint64_t>(surface_pixels) << 16) / target_pixels);
    };
    constexpr vk::DeviceSize slack = 256;

    if (is_store) {
        const auto depth = depth_address_lookup.find(address);
        if (depth == depth_address_lookup.end() || !is_linear_s8d24(*depth->second))
            return {};
        DepthStencilSurfaceCacheInfo &info = *depth->second;
        if (info.texture.width < target.width || info.texture.height < target.height)
            return {};
        const uint32_t stride = info.texture.width * 4;
        make_room(state, info.upscaled_store, static_cast<vk::DeviceSize>(stride) * info.texture.height + slack, {});
        info.upscaled_store_written = true;
        return { state.device.getBufferAddress({ .buffer = info.upscaled_store.buffer }), 0, info.stride_samples * 4, stride, 4, static_cast<uint16_t>(info.texture.height), 1 << 16, 1 << 16 };
    }

    auto it = color_address_lookup.upper_bound(address);
    if (it == color_address_lookup.begin())
        return {};
    --it;
    ColorSurfaceCacheInfo &info = *it->second;
    if (address - it->first >= info.total_bytes)
        return {};
    const vkutil::Image &image = (info.raw_image && !info.content_is_blended) ? *info.raw_image : info.texture;
    const uint32_t texel_bytes = gxm::bits_per_pixel(info.format) / 8;
    if (&info == last_written_surface || info.last_frame_rendered + MAX_FRAMES_RENDERING <= state.frame_timestamp
        || info.tiling != SurfaceTiling::Linear || !image.image || vk::blockSize(image.format) != texel_bytes || texel_bytes < 4 || !std::has_single_bit(texel_bytes)
        || info.drawn_viewport.width < target.width || info.drawn_viewport.height < target.height)
        return {};

    const uint32_t stride = image.width * texel_bytes;
    if (info.upscaled_copy_scene != context.scene_timestamp) {
        info.upscaled_copy_scene = context.scene_timestamp;
        if (!info.upscaled_copy)
            info.upscaled_copy = std::make_unique<vkutil::Buffer>();
        make_room(state, *info.upscaled_copy, static_cast<vk::DeviceSize>(stride) * image.height + slack, vk::BufferUsageFlagBits::eTransferDst);

        vk::CommandBuffer cmd_buffer = context.prerender_cmd;
        const vk::ImageMemoryBarrier drawn{
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eShaderWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image.image,
            .subresourceRange = vkutil::color_subresource_range
        };
        cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, drawn);
        const vk::BufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = vkutil::color_subresource_layer,
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { image.width, image.height, 1 }
        };
        cmd_buffer.copyImageToBuffer(image.image, vk::ImageLayout::eGeneral, info.upscaled_copy->buffer, region);
        const vk::MemoryBarrier copied{
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eShaderRead
        };
        cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, copied, {}, {});
    }

    return { state.device.getBufferAddress({ .buffer = info.upscaled_copy->buffer }), address - it->first, info.stride_bytes, stride, static_cast<uint16_t>(texel_bytes),
        static_cast<uint16_t>(image.height), ratio(info.drawn_viewport.width, target.width), ratio(info.drawn_viewport.height, target.height) };
}

uint64_t VKSurfaceCache::prepare_pixel_depths(VKContext &context, DepthStencilSurfaceCacheInfo &depth, const uint32_t under_x, const uint32_t under_y) {
    if (!depth.pixel_depths)
        depth.pixel_depths = std::make_unique<PixelDepths>();
    PixelDepths &depths = *depth.pixel_depths;
    if (depths.scene != context.scene_timestamp) {
        const vk::MemoryBarrier reused{
            .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
            .dstAccessMask = vk::AccessFlagBits::eShaderWrite
        };
        context.prerender_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eFragmentShader, {}, reused, {}, {});
    }
    depths.scene = context.scene_timestamp;
    depths.under_x = under_x;
    depths.under_y = under_y;
    depths.width = context.last_viewport.width * under_x;
    depths.height = context.last_viewport.height * under_y;
    make_room(state, depths.buffer, static_cast<vk::DeviceSize>(depths.width) * depths.height * 4, vk::BufferUsageFlagBits::eTransferSrc);
    has_pixel_depths = true;
    return state.device.getBufferAddress({ .buffer = depths.buffer.buffer });
}

void VKSurfaceCache::fill_upscaled_table(VKContext &context, const FragmentProgram &program, const uint16_t first_entry) {
    const auto pair = [](const uint32_t low, const uint32_t high) {
        return low | (static_cast<uint64_t>(high) << 32);
    };
    const auto depth_at = [&](const Address address) -> DepthStencilSurfaceCacheInfo * {
        const auto it = depth_address_lookup.find(address);
        return it == depth_address_lookup.end() ? nullptr : it->second;
    };

    std::array<UpscaledCopy, shader::MAX_UPSCALED_BUFFERS> copies;
    DepthStencilSurfaceCacheInfo *depth = nullptr;
    uint32_t ratio_x = 0;
    uint32_t ratio_y = 0;
    bool any_copy = false;
    const uint32_t buffers = state.res_multiplier > 1.0f ? program.dynamic_uniform_buffers : 0;
    const uint32_t read_buffers = buffers & ~static_cast<uint32_t>(program.written_uniform_buffers);
    // the buffers are rows of one picture and the first can start a few pixels before it
    Address last_row = 0;
    for (uint16_t block = 0; block < program.buffer_count; block++) {
        if (read_buffers & (1u << block))
            last_row = std::max(last_row, context.frag_buffer_addresses[block]);
    }
    const UpscaledCopy picture = upscaled_copy(context, last_row, false);
    const Address picture_start = last_row - picture.offset;
    for (uint16_t block = 0; block < program.buffer_count; block++) {
        if (!(buffers & (1u << block)))
            continue;
        const Address address = context.frag_buffer_addresses[block];
        const bool is_store = !(read_buffers & (1u << block));
        if (!is_store && picture.address != 0 && address + picture.surface_stride >= picture_start) {
            copies[block] = picture;
            copies[block].offset = address - picture_start;
        } else {
            copies[block] = upscaled_copy(context, address, is_store);
        }
        if (copies[block].address == 0)
            continue;
        any_copy = true;
        if (is_store) {
            depth = depth_at(address);
        } else {
            ratio_x = std::max(ratio_x, copies[block].ratio_x);
            ratio_y = std::max(ratio_y, copies[block].ratio_y);
        }
    }
    if (!depth)
        depth = depth_at(context.record.depth_stencil_surface.depth_data.address());

    const uint32_t under_x = std::max((ratio_x + 0x8000) >> 16, 1u);
    const uint32_t under_y = std::max((ratio_y + 0x8000) >> 16, 1u);
    const uint64_t depths_address = (depth && under_x * under_y > 1) ? prepare_pixel_depths(context, *depth, under_x, under_y) : 0;

    auto &ublock = context.curr_frag_ublock;
    int entry = first_entry;
    for (uint16_t block = 0; block < program.buffer_count; block++) {
        const UpscaledCopy &copy = copies[block];
        ublock.set_buffer_address(entry++, copy.address);
        ublock.set_buffer_address(entry++, pair(copy.offset, copy.surface_stride));
        ublock.set_buffer_address(entry++, pair(copy.stride, copy.texel_bytes | (static_cast<uint32_t>(copy.rows) << 16)));
        ublock.set_buffer_address(entry++, pair(copy.ratio_x, copy.ratio_y));
        ublock.set_buffer_address(entry++, pair(copy.ratio_x / under_x, copy.ratio_y / under_y));
    }
    ublock.set_buffer_address(entry++, any_copy);
    ublock.set_buffer_address(entry++, depths_address);
    ublock.set_buffer_address(entry++, pair(context.last_viewport.width * under_x * 4, under_x | (under_y << 16)));
}

void VKSurfaceCache::record_enlarged_layer(vk::CommandBuffer cmd_buffer, ColorSurfaceCacheInfo &layer, DepthStencilSurfaceCacheInfo &depth) {
    if (!depth.depth_view) {
        vk::ImageSubresourceRange range = vkutil::ds_subresource_range;
        range.aspectMask = vk::ImageAspectFlagBits::eDepth;
        const vk::ImageViewCreateInfo view_info{
            .image = depth.texture.image,
            .viewType = vk::ImageViewType::e2D,
            .format = depth.texture.format,
            .components = {},
            .subresourceRange = range
        };
        depth.depth_view = state.device.createImageView(view_info);
    }

    const vk::DescriptorSet desc_set = enlarge_desc_sets[enlarge_desc_idx];
    enlarge_desc_idx = (enlarge_desc_idx + 1) % static_cast<uint32_t>(enlarge_desc_sets.size());
    const std::array<vk::DescriptorImageInfo, 3> images{
        vk::DescriptorImageInfo{ enlarge_sampler, layer.enlarged_from, vk::ImageLayout::eGeneral },
        vk::DescriptorImageInfo{ enlarge_sampler, depth.depth_view, vk::ImageLayout::eDepthStencilReadOnlyOptimal },
        vk::DescriptorImageInfo{ nullptr, layer.enlarged->view, vk::ImageLayout::eGeneral }
    };
    std::array<vk::WriteDescriptorSet, 3> writes;
    for (uint32_t i = 0; i < 3; i++) {
        writes[i] = vk::WriteDescriptorSet{
            .dstSet = desc_set,
            .dstBinding = i,
            .descriptorType = i == 2 ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eCombinedImageSampler
        };
        writes[i].setImageInfo(images[i]);
    }
    state.device.updateDescriptorSets(writes, {});

    const vk::MemoryBarrier drawn{
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite | vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eShaderRead
    };
    cmd_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eLateFragmentTests | vk::PipelineStageFlagBits::eFragmentShader | vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eComputeShader, {}, drawn, {}, {});
    layer.enlarged->transition_to_discard(cmd_buffer, vkutil::ImageLayout::StorageImage);

    const PixelDepths &depths = *depth.pixel_depths;
    const EnlargePushConstants constants{
        .depths_address = state.device.getBufferAddress({ .buffer = depths.buffer.buffer }),
        .width = depths.width,
        .height = depths.height,
        .under_x = depths.under_x,
        .under_y = depths.under_y
    };
    cmd_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, enlarge_pipeline);
    cmd_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, enlarge_pipeline_layout, 0, desc_set, {});
    cmd_buffer.pushConstants(enlarge_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(constants), &constants);
    cmd_buffer.dispatch((depths.width + 7) / 8, (depths.height + 7) / 8, 1);
    layer.enlarged->transition_to(cmd_buffer, vkutil::ImageLayout::SampledImage);
}

// A draw as large as the picture reads the layer and its depth buffer with one value per pixel
void VKSurfaceCache::enlarge_layer(VKContext &context, const Address address, TextureLookupResult &result) {
    if (!has_pixel_depths)
        return;
    const auto color_at = [&](const Address color) -> ColorSurfaceCacheInfo * {
        const auto it = color_address_lookup.find(color);
        return it == color_address_lookup.end() ? nullptr : it->second;
    };
    const auto depth_at = [&](const Address depth) -> DepthStencilSurfaceCacheInfo * {
        const auto it = depth_address_lookup.find(depth);
        return it == depth_address_lookup.end() ? nullptr : it->second;
    };

    DepthStencilSurfaceCacheInfo *depth = depth_at(address);
    const bool reads_depth = depth && depth->pixel_depths;
    ColorSurfaceCacheInfo *const layer = color_at(reads_depth ? depth->pixel_depths->layer : address);
    depth = layer ? depth_at(layer->layer_depth) : nullptr;
    if (!depth || !depth->pixel_depths || (reads_depth && layer->layer_depth != address))
        return;

    PixelDepths &depths = *depth->pixel_depths;
    if (std::abs(context.viewport.width) < depths.width || std::abs(context.viewport.height) < depths.height)
        return;
    const bool is_whole_view = reads_depth ? result.view == depth->depth_view : (result.view == layer->texture.view || result.view == layer->alternate_view);
    const bool is_current = layer->layer_scene == layer->last_scene_rendered && depths.scene < layer->layer_scene && depth->last_attach_scene <= depths.scene;
    const bool is_same_area = layer->texture.width * depths.under_x == depths.width && layer->texture.height * depths.under_y == depths.height
        && depth->texture.width >= layer->texture.width && depth->texture.height >= layer->texture.height;
    if (!is_whole_view || !is_current || !is_same_area || !ensure_enlarge_pipeline())
        return;

    const auto fit_image = [&](vkutil::Image &image, const vk::Format format, const vk::ImageUsageFlagBits filled_by) {
        if (image.image && image.width == depths.width && image.height == depths.height)
            return;
        if (image.image)
            state.frame().destroy_queue.add_image(image);
        image = vkutil::Image(depths.width, depths.height, format);
        image.init_image(vk::ImageUsageFlagBits::eSampled | filled_by);
    };

    if (reads_depth) {
        fit_image(depths.image, vk::Format::eR32Sfloat, vk::ImageUsageFlagBits::eTransferDst);
        if (depths.image_scene != depths.scene) {
            depths.image_scene = depths.scene;
            const vk::MemoryBarrier derived{
                .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                .dstAccessMask = vk::AccessFlagBits::eTransferRead
            };
            context.prerender_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eTransfer, {}, derived, {}, {});
            depths.image.transition_to_discard(context.prerender_cmd, vkutil::ImageLayout::TransferDst);
            const vk::BufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = vkutil::color_subresource_layer,
                .imageOffset = { 0, 0, 0 },
                .imageExtent = { depths.width, depths.height, 1 }
            };
            context.prerender_cmd.copyBufferToImage(depths.buffer.buffer, depths.image.image, vk::ImageLayout::eTransferDstOptimal, region);
            depths.image.transition_to(context.prerender_cmd, vkutil::ImageLayout::SampledImage);
        }
        result = TextureLookupResult{ depths.image.view, vkutil::ImageLayout::SampledImage, depths.image.format };
        return;
    }

    const bool is_made = layer->enlarged && layer->enlarged_scene == layer->last_scene_rendered;
    if (is_made && layer->enlarged_from != result.view)
        return;
    if (!is_made) {
        if (!layer->enlarged)
            layer->enlarged = std::make_unique<vkutil::Image>();
        fit_image(*layer->enlarged, vk::Format::eR16G16B16A16Sfloat, vk::ImageUsageFlagBits::eStorage);
        layer->enlarged_from = result.view;
        layer->enlarged_scene = layer->last_scene_rendered;
        record_enlarged_layer(context.prerender_cmd, *layer, *depth);
    }
    result = TextureLookupResult{ layer->enlarged->view, vkutil::ImageLayout::SampledImage, layer->enlarged->format };
}

void VKSurfaceCache::load_shader_written_depth(const SceGxmDepthStencilSurface &loaded) {
    const auto is_loaded_surface = [&](const DepthStencilSurfaceCacheInfo &info) {
        return info.surface.get_format() == loaded.get_format() && info.surface.get_type() == loaded.get_type() && info.stride_samples == loaded.get_stride()
            && info.texture.width >= target->width && info.texture.height >= target->height;
    };
    for (auto it = shader_written_memory.begin(); it != shader_written_memory.end();) {
        const Address address = it->first;
        const auto depth = depth_address_lookup.find(address);
        DepthStencilSurfaceCacheInfo *info = depth != depth_address_lookup.end() ? depth->second : nullptr;
        // the scene can load a depth buffer that no scene ever drew to
        if (loaded.force_load && loaded.depth_data.address() == address && (!info || !is_loaded_surface(*info))) {
            // forces a new image
            if (info)
                info->stride_samples = 0;
            SceGxmDepthStencilSurface surface = loaded;
            retrieve_depth_stencil_for_framebuffer(&surface, target->width, target->height);
            info = depth_address_lookup.at(address);
        }
        if (info == nullptr || !info->texture.image || info->memory_width <= 0 || info->memory_height <= 0) {
            ++it;
            continue;
        }
        const uint64_t plane_bytes = static_cast<uint64_t>(info->stride_samples) * info->memory_height * 4;
        if (!is_linear_s8d24(*info) || clamp_to_mapping(state, address, plane_bytes) != plane_bytes || !ensure_stencil_upload_pipeline()) {
            LOG_WARN_ONCE("Programs store to the memory of depth buffer 0x{:08X} (format 0x{:X}, {}), which is not taken in", address,
                static_cast<uint32_t>(info->surface.get_format()), info->tiling == SurfaceTiling::Linear ? "linear" : "tiled");
            ++it;
            continue;
        }
        const bool upscaled = std::exchange(info->upscaled_store_written, false);
        const uint64_t device_address = upscaled ? state.device.getBufferAddress({ .buffer = info->upscaled_store.buffer }) : state.get_matching_device_address(address);
        upload_guest_samples(*info, vk::ImageAspectFlagBits::eDepth, device_address, 4, upscaled);
        upload_guest_samples(*info, vk::ImageAspectFlagBits::eStencil, device_address + 3, 4, upscaled);
        info->depth_content_stored = true;
        info->stored_copy_current = false;
        it = shader_written_memory.erase(it);
    }
}

// The GPU loads a force-loaded stencil from memory (also one that only the CPU filled)
void VKSurfaceCache::load_stencil_from_memory(const SceGxmDepthStencilSurface &depth_stencil, const vkutil::Image *ds_image, MemState &mem) {
    if (!depth_stencil.stencil_data)
        return;

    DepthStencilSurfaceCacheInfo *info = nullptr;
    if (depth_stencil.depth_data) {
        const auto it = depth_address_lookup.find(depth_stencil.depth_data.address());
        if (it != depth_address_lookup.end())
            info = it->second;
    } else {
        const auto it = stencil_address_lookup.find(depth_stencil.stencil_data.address());
        if (it != stencil_address_lookup.end())
            info = it->second;
    }
    if (info == nullptr || !info->texture.image || info->memory_width <= 0 || info->memory_height <= 0)
        return;

    const Address plane = depth_stencil.stencil_data.address();
    const uint64_t plane_end = plane + static_cast<uint64_t>(info->stride_samples) * info->memory_height;
    bool stored_to = false;
    for (auto it = shader_written_memory.begin(); it != shader_written_memory.end();) {
        if (it->first<plane_end &&static_cast<uint64_t>(it->first) + it->second> plane) {
            stored_to = true;
            it = shader_written_memory.erase(it);
        } else {
            ++it;
        }
    }

    const SceGxmDepthStencilFormat format = depth_stencil.get_format();
    const bool own_plane = format == SCE_GXM_DEPTH_STENCIL_FORMAT_S8 || format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8 || format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32M_S8;
    if (stored_to) {
        gpu_written_stencils.insert(plane);
    } else {
        const uint32_t readable = clamp_to_mapping(state, plane, plane_end - plane);
        const uint8_t *bytes = Ptr<const uint8_t>(plane).get(mem);
        // memory that holds one value everywhere was not filled for a stencil test
        if (!own_plane || info->tiling != SurfaceTiling::Linear || ds_image != &info->texture || gpu_written_stencils.contains(plane)
            || readable < 2 || std::memcmp(bytes, bytes + 1, readable - 1) == 0)
            return;
    }

    static constexpr const char *refusals[] = { "its stencil shares words with the depth", "the surface is tiled", "the scene draws into another image (a resampled copy, or the store surface of a scene that loads from this one)", "the plane is not in mapped memory", "the upload shader is unavailable" };
    int refusal = -1;
    uint64_t device_address = 0;
    if (!own_plane)
        refusal = 0;
    else if (info->tiling != SurfaceTiling::Linear)
        refusal = 1;
    else if (ds_image != &info->texture)
        refusal = 2;
    else if (!state.features.enable_memory_mapping || (device_address = state.get_matching_device_address(plane)) == 0)
        refusal = 3;
    else if (!ensure_stencil_upload_pipeline())
        refusal = 4;
    if (refusal >= 0) {
        if (!(stencil_upload_refusals & (1u << refusal))) {
            stencil_upload_refusals |= 1u << refusal;
            LOG_WARN("A scene loads depth/stencil 0x{:08X}/0x{:08X} (format 0x{:X}) whose stencil programs stored to, not taken in: {}",
                depth_stencil.depth_data.address(), plane, static_cast<uint32_t>(format), refusals[refusal]);
        }
        return;
    }

    if (state.mapping_method == MappingMethod::DoubleBuffer)
        state.buffer_trapping.access_buffer(plane, clamp_to_mapping(state, plane, plane_end - plane), mem, true, true);
    upload_guest_samples(*info, vk::ImageAspectFlagBits::eStencil, device_address, 1);
}

void VKSurfaceCache::load_depth_stencil_from_surface(const SceGxmDepthStencilSurface &load_surface, vkutil::Image *store_image) {
    DepthStencilSurfaceCacheInfo *load_info = nullptr;
    if (load_surface.depth_data) {
        const auto it = depth_address_lookup.find(load_surface.depth_data.address());
        if (it != depth_address_lookup.end())
            load_info = it->second;
    } else if (load_surface.stencil_data) {
        const auto it = stencil_address_lookup.find(load_surface.stencil_data.address());
        if (it != stencil_address_lookup.end())
            load_info = it->second;
    }
    if (load_info == nullptr || !load_info->texture.image || &load_info->texture == store_image)
        return;
    vkutil::Image &source = serves_stored_depth(*load_info) ? *load_info->stored_copy : load_info->texture;
    const uint32_t width = std::min(source.width, store_image->width);
    const uint32_t height = std::min(source.height, store_image->height);
    if (source.format != store_image->format || width == 0 || height == 0)
        return;

    vk::CommandBuffer cmd_buffer = reinterpret_cast<VKContext *>(state.context)->prerender_cmd;
    source.transition_to(cmd_buffer, vkutil::ImageLayout::TransferSrc, vkutil::ds_subresource_range);
    store_image->transition_to(cmd_buffer, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
    const auto region_for = [&](vk::ImageAspectFlagBits aspect) {
        const vk::ImageSubresourceLayers layers{ aspect, 0, 0, 1 };
        return vk::ImageCopy{
            .srcSubresource = layers,
            .srcOffset = { 0, 0, 0 },
            .dstSubresource = layers,
            .dstOffset = { 0, 0, 0 },
            .extent = { width, height, 1 }
        };
    };
    const std::array<vk::ImageCopy, 2> regions{
        region_for(vk::ImageAspectFlagBits::eDepth),
        region_for(vk::ImageAspectFlagBits::eStencil)
    };
    cmd_buffer.copyImage(source.image, vk::ImageLayout::eTransferSrcOptimal, store_image->image, vk::ImageLayout::eTransferDstOptimal, regions);
    source.transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
    store_image->transition_to(cmd_buffer, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);

    if (load_info->pixel_depths && last_written_surface) {
        last_written_surface->layer_depth = load_surface.depth_data.address();
        last_written_surface->layer_scene = last_written_surface->last_scene_rendered;
        load_info->pixel_depths->layer = last_written_surface->data.address();
    }
}

void VKSurfaceCache::note_depth_read_miss() {
    VKContext *context = reinterpret_cast<VKContext *>(state.context);
    if (!context)
        return;
    const auto it = color_address_lookup.find(context->record.color_surface.data.address());
    if (it != color_address_lookup.end())
        it->second->missed_depth_read_scene = context->scene_timestamp;
}

// a game can render 32-bit float values into a colour surface and load the same memory as the F32 depth buffer of a later scene
void VKSurfaceCache::load_depth_from_aliased_color(const SceGxmDepthStencilSurface &depth_stencil, vkutil::Image *ds_image) {
    const Address depth_address = depth_stencil.depth_data.address();
    const auto depth_it = depth_address_lookup.find(depth_address);
    const auto color_it = color_address_lookup.find(depth_address);
    if (!depth_address || !ds_image || depth_it == depth_address_lookup.end() || color_it == color_address_lookup.end())
        return;
    DepthStencilSurfaceCacheInfo &depth_info = *depth_it->second;
    ColorSurfaceCacheInfo &color_info = *color_it->second;

    const SceGxmDepthStencilFormat ds_format = depth_stencil.get_format();
    const bool float_depth = ds_format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32 || ds_format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32_S8
        || ds_format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32M || ds_format == SCE_GXM_DEPTH_STENCIL_FORMAT_DF32M_S8;
    const SurfaceTiling ds_tiling = depth_stencil.get_type() == SCE_GXM_DEPTH_STENCIL_SURFACE_LINEAR ? SurfaceTiling::Linear : SurfaceTiling::Tiled;
    if (!float_depth || color_info.format != SCE_GXM_COLOR_BASE_FORMAT_F32 || color_info.tiling != ds_tiling
        || color_info.stride_bytes != depth_stencil.get_stride() * 4 || !color_info.texture.image || color_info.texture.format != vk::Format::eR32Sfloat
        || (ds_image->format != vk::Format::eD32SfloatS8Uint && ds_image->format != vk::Format::eD32Sfloat))
        return;
    // only colour rendered since the depth buffer was last used, by a scene that was served its depth reads, holds what the game wrote there
    if (color_info.last_scene_rendered <= depth_info.prev_attach_scene || color_info.missed_depth_read_scene == color_info.last_scene_rendered)
        return;

    const uint32_t width = std::min(color_info.texture.width, ds_image->width);
    const uint32_t height = std::min(color_info.texture.height, ds_image->height);
    const vk::DeviceSize bytes = static_cast<vk::DeviceSize>(width) * height * 4;
    vkutil::Buffer &staging = depth_info.alias_staging;
    if (!staging.buffer || staging.size < bytes) {
        state.frame().destroy_queue.add_buffer(staging);
        staging = vkutil::Buffer(bytes);
        staging.init_buffer(vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst);
    }

    vk::CommandBuffer cmd = reinterpret_cast<VKContext *>(state.context)->prerender_cmd;
    const vk::BufferMemoryBarrier staging_free{
        .srcAccessMask = vk::AccessFlagBits::eTransferRead,
        .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = staging.buffer,
        .offset = 0,
        .size = VK_WHOLE_SIZE
    };
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, staging_free, {});

    const vkutil::ImageLayout color_home = color_info.texture.layout;
    color_info.texture.transition_to(cmd, vkutil::ImageLayout::TransferSrc);
    const vk::BufferImageCopy color_region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = { vk::ImageAspectFlagBits::eColor, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { width, height, 1 }
    };
    cmd.copyImageToBuffer(color_info.texture.image, vk::ImageLayout::eTransferSrcOptimal, staging.buffer, color_region);
    color_info.texture.transition_to(cmd, color_home == vkutil::ImageLayout::Undefined ? vkutil::ImageLayout::SampledImage : color_home);

    const vk::BufferMemoryBarrier staging_written{
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eTransferRead,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = staging.buffer,
        .offset = 0,
        .size = VK_WHOLE_SIZE
    };
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, staging_written, {});

    ds_image->transition_to(cmd, vkutil::ImageLayout::TransferDst, vkutil::ds_subresource_range);
    vk::BufferImageCopy depth_region = color_region;
    depth_region.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eDepth;
    cmd.copyBufferToImage(staging.buffer, ds_image->image, vk::ImageLayout::eTransferDstOptimal, depth_region);
    ds_image->transition_to(cmd, vkutil::ImageLayout::DepthStencilReadOnly, vkutil::ds_subresource_range);
    LOG_INFO_ONCE("Float colour surface 0x{:08X} is loaded as the depth buffer of a later scene: its values are copied into the depth", depth_address);
}

bool VKSurfaceCache::ensure_stencil_upload_pipeline() {
    if (stencil_upload_pipeline)
        return true;
    if (stencil_upload_unavailable)
        return false;

    if (!(state.physical_device_queue_families[state.general_family_index].queueFlags & vk::QueueFlagBits::eCompute)) {
        LOG_ERROR("The graphics queue has no compute support, a stencil plane that programs store to is not taken in");
        stencil_upload_unavailable = true;
        return false;
    }
    const fs::path shader_path = state.static_assets / "shaders-builtin/vulkan" / "stencil_upload.comp.spv";
    stencil_upload_shader = vkutil::load_shader(state.device, shader_path);
    if (!stencil_upload_shader) {
        LOG_ERROR("Could not load {}, a stencil plane that programs store to is not taken in", shader_path);
        stencil_upload_unavailable = true;
        return false;
    }

    // an old driver may fail to build it so carry on without the upload
    try {
        const vk::DescriptorSetLayoutBinding binding{
            .binding = 0,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute
        };
        vk::DescriptorSetLayoutCreateInfo layout_info{};
        layout_info.setBindings(binding);
        stencil_upload_desc_layout = state.device.createDescriptorSetLayout(layout_info);

        const vk::PushConstantRange push_range{
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .offset = 0,
            .size = 10 * sizeof(uint32_t)
        };
        vk::PipelineLayoutCreateInfo pl_info{};
        pl_info.setSetLayouts(stencil_upload_desc_layout);
        pl_info.setPushConstantRanges(push_range);
        stencil_upload_pipeline_layout = state.device.createPipelineLayout(pl_info);

        const vk::ComputePipelineCreateInfo pipeline_info{
            .stage = vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eCompute,
                .module = stencil_upload_shader,
                .pName = "main" },
            .layout = stencil_upload_pipeline_layout
        };
        stencil_upload_pipeline = state.device.createComputePipeline(nullptr, pipeline_info).value;
    } catch (const vk::SystemError &error) {
        LOG_ERROR("Could not create the stencil upload pipeline ({}), a stencil plane that programs store to is not taken in", error.what());
        stencil_upload_unavailable = true;
        return false;
    }
    return true;
}

bool VKSurfaceCache::ensure_enlarge_pipeline() {
    if (enlarge_pipeline)
        return true;
    if (enlarge_unavailable)
        return false;

    enlarge_unavailable = true;
    if (!(state.physical_device_queue_families[state.general_family_index].queueFlags & vk::QueueFlagBits::eCompute))
        return false;
    const fs::path shader_path = state.static_assets / "shaders-builtin/vulkan" / "enlarge_layer.comp.spv";
    enlarge_shader = vkutil::load_shader(state.device, shader_path);
    if (!enlarge_shader) {
        LOG_ERROR("Could not load {}", shader_path);
        return false;
    }

    try {
        enlarge_sampler = state.device.createSampler(vk::SamplerCreateInfo{});
        std::array<vk::DescriptorSetLayoutBinding, 3> bindings;
        for (uint32_t i = 0; i < 3; i++) {
            bindings[i] = vk::DescriptorSetLayoutBinding{
                .binding = i,
                .descriptorType = i == 2 ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eCombinedImageSampler,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eCompute
            };
        }
        vk::DescriptorSetLayoutCreateInfo layout_info{};
        layout_info.setBindings(bindings);
        enlarge_desc_layout = state.device.createDescriptorSetLayout(layout_info);

        const vk::PushConstantRange push_range{
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .offset = 0,
            .size = sizeof(EnlargePushConstants)
        };
        vk::PipelineLayoutCreateInfo pl_info{};
        pl_info.setSetLayouts(enlarge_desc_layout);
        pl_info.setPushConstantRanges(push_range);
        enlarge_pipeline_layout = state.device.createPipelineLayout(pl_info);

        constexpr uint32_t NB_SETS = 32;
        const std::array<vk::DescriptorPoolSize, 2> pool_sizes{
            vk::DescriptorPoolSize{ vk::DescriptorType::eCombinedImageSampler, 2 * NB_SETS },
            vk::DescriptorPoolSize{ vk::DescriptorType::eStorageImage, NB_SETS }
        };
        vk::DescriptorPoolCreateInfo pool_info{ .maxSets = NB_SETS };
        pool_info.setPoolSizes(pool_sizes);
        enlarge_desc_pool = state.device.createDescriptorPool(pool_info);
        const std::vector<vk::DescriptorSetLayout> layouts(NB_SETS, enlarge_desc_layout);
        vk::DescriptorSetAllocateInfo alloc_info{ .descriptorPool = enlarge_desc_pool };
        alloc_info.setSetLayouts(layouts);
        enlarge_desc_sets = state.device.allocateDescriptorSets(alloc_info);
        enlarge_desc_idx = 0;

        const vk::ComputePipelineCreateInfo pipeline_info{
            .stage = vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eCompute,
                .module = enlarge_shader,
                .pName = "main" },
            .layout = enlarge_pipeline_layout
        };
        enlarge_pipeline = state.device.createComputePipeline(nullptr, pipeline_info).value;
    } catch (const vk::SystemError &error) {
        LOG_ERROR("Could not create the pipeline that enlarges a layer ({})", error.what());
        return false;
    }
    enlarge_unavailable = false;
    return true;
}

bool VKSurfaceCache::ensure_stencil_upload_scratch(const vk::DeviceSize size) {
    if (stencil_upload_scratch.buffer && stencil_upload_scratch.size >= size)
        return true;

    vkutil::DestroyQueue &destroy_queue = state.frame().destroy_queue;
    destroy_queue.add_buffer(stencil_upload_scratch);
    destroy_queue.add(stencil_upload_desc_pool);
    stencil_upload_desc_set = nullptr;

    stencil_upload_scratch = vkutil::Buffer(size);
    stencil_upload_scratch.init_buffer(vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc);

    const vk::DescriptorPoolSize pool_size{ vk::DescriptorType::eStorageBuffer, 1 };
    vk::DescriptorPoolCreateInfo pool_info{ .maxSets = 1 };
    pool_info.setPoolSizes(pool_size);
    stencil_upload_desc_pool = state.device.createDescriptorPool(pool_info);

    vk::DescriptorSetAllocateInfo alloc_info{ .descriptorPool = stencil_upload_desc_pool };
    alloc_info.setSetLayouts(stencil_upload_desc_layout);
    stencil_upload_desc_set = state.device.allocateDescriptorSets(alloc_info).front();

    const vk::DescriptorBufferInfo buffer_info{ stencil_upload_scratch.buffer, 0, VK_WHOLE_SIZE };
    vk::WriteDescriptorSet write{
        .dstSet = stencil_upload_desc_set,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eStorageBuffer
    };
    write.setBufferInfo(buffer_info);
    state.device.updateDescriptorSets(write, {});
    return true;
}

} // namespace renderer::vulkan
