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

#include <renderer/functions.h>

#include <chrono>
#include <cpu/functions.h>
#include <renderer/profile.h>
#include <renderer/texture_cache.h>

#include <gxm/functions.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include <util/align.h>
#include <util/log.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#ifdef _WIN32
#include <excpt.h> // EXCEPTION_EXECUTE_HANDLER for the SEH-guarded texture reads
#endif
#if defined(__x86_64__) && !defined(__APPLE__)
#include <xxh_x86dispatch.h>
#else
#define XXH_INLINE_ALL
#include <xxhash.h>
#endif

namespace renderer {
namespace texture {

// GPU writes don't trip write-protection, so keep hashing large textures
static constexpr bool protect_only_is_sufficient = true;

static uint64_t hash_data(const void *data, size_t size) {
    return XXH3_64bits(data, size);
}

static bool seh_xxh3_update(XXH3_state_t *state, const void *p, uint32_t n) {
#ifdef _WIN32
    __try {
        XXH3_64bits_update(state, p, n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    XXH3_64bits_update(state, p, n);
    return true;
#endif
}

static bool seh_memcpy(void *dst, const void *src, uint32_t n) {
#ifdef _WIN32
    __try {
        memcpy(dst, src, n);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    memcpy(dst, src, n);
    return true;
#endif
}

static uint32_t safe_copy_guest_range(const MemState &mem, Address addr, uint8_t *dst, uint32_t size) {
    uint32_t off = 0;
    while (off < size) {
        const Address cur = addr + off;
        const uint32_t page_left = 0x1000u - (cur & 0xFFFu);
        const uint32_t remaining = size - off;
        const uint32_t chunk = remaining < page_left ? remaining : page_left;
        if (!is_valid_addr_range(mem, cur, cur + chunk))
            break;
        if (!seh_memcpy(dst + off, Ptr<const void>(cur).get(mem), chunk))
            break;
        off += chunk;
    }
    return off;
}

// A block with both see-through and opaque texels is not always exact in ASTC: a texture with more than 2 % of them stays RGBA8.
static bool few_see_through_blocks(const MemState &mem, Address address, uint32_t size) {
    uint8_t blocks[0x1000];
    uint32_t see_through = 0;
    for (uint32_t at = 0; at < size; at += sizeof(blocks)) {
        const uint32_t copied = safe_copy_guest_range(mem, address + at, blocks, std::min<uint32_t>(sizeof(blocks), size - at));
        see_through += renderer::texture::count_see_through_bc1_blocks(blocks, copied / 8);
        if (see_through * 50 > size / 8)
            return false;
    }
    return size > 0;
}

static uint64_t hash_guest_texture_bytes(const MemState &mem, Address addr, uint32_t size) {
    if (!addr || size == 0)
        return 0;
    if (!mem.use_page_table)
        return XXH3_64bits(Ptr<const void>(addr).get(mem), size);

    static thread_local XXH3_state_t *state = XXH3_createState();
    XXH3_64bits_reset(state);
    uint32_t off = 0;
    while (off < size) {
        const Address cur = addr + off;
        const uint32_t page_left = 0x1000u - (cur & 0xFFFu);
        const uint32_t remaining = size - off;
        const uint32_t chunk = remaining < page_left ? remaining : page_left;
        // Same crash-safety as safe_copy_guest_range: seh_xxh3_update only catches a fault on Windows, so
        // validate each page before reading it (the guest memory can be freed mid-flight on any platform).
        if (!is_valid_addr_range(mem, cur, cur + chunk) || !seh_xxh3_update(state, Ptr<const void>(cur).get(mem), chunk)) {
            LOG_WARN_ONCE("hash_guest_texture_bytes: fault reading guest texture 0x{:08X} at +0x{:X} (page-table buffer boundary / stale mapping) — hash truncated", addr, off);
            break;
        }
        off += chunk;
    }
    return XXH3_64bits_digest(state);
}

static uint64_t hash_palette_data(const SceGxmTexture &texture, size_t count, const MemState &mem) {
    const uint32_t *const palette_bytes = get_texture_palette(texture, mem);
    return hash_data(palette_bytes, count * sizeof(uint32_t));
}

uint64_t hash_texture_data(const SceGxmTexture &texture, uint32_t texture_size, const MemState &mem) {
    const SceGxmTextureFormat format = gxm::get_format(texture);
    const SceGxmTextureBaseFormat base_format = gxm::get_base_format(format);
    const Ptr<const void> data(texture.data_addr << 2);
    uint64_t data_hash = 0;

    // the texture memory may have been freed by the game while this bind was queued
    if (data.address() && !is_valid_addr_range(mem, data.address(), data.address() + texture_size)) {
        LOG_WARN_ONCE("Texture data not in valid memory (addr=0x{:08X} size={}), not hashing", data.address(), texture_size);
        return 0;
    }

    if (data.address()) {
        data_hash = hash_guest_texture_bytes(mem, data.address(), texture_size);
    }

    switch (base_format) {
    case SCE_GXM_TEXTURE_BASE_FORMAT_P4:
        return data_hash ^ hash_palette_data(texture, 16, mem);
    case SCE_GXM_TEXTURE_BASE_FORMAT_P8:
        return data_hash ^ hash_palette_data(texture, 256, mem);
    default:
        return data_hash;
    }
}

// Function to hash an arbitrary swizzled texture in the most optimized way possible
// this is a recursive function which calls itself on the 4 higher block making the sizzle
// once a block entirely in the swizzle is found, it stops and hash it
// the pixels should be hash in the exact order they appear in the memory
static void hash_arbitrary_swizzled(const uint8_t *data, uint32_t width, uint32_t height, uint32_t texture_width, uint32_t texture_height, uint32_t texture_size, XXH3_state_t *hash_state) {
    if (width >= texture_width && height >= texture_height) {
        // whole block is included, hash it
        XXH3_64bits_update(hash_state, data, texture_size);
        return;
    }

    // divide the current block in 4 subblocks
    const uint32_t block_width = texture_width / 2;
    const uint32_t block_height = texture_height / 2;
    const uint32_t block_size = texture_size / 4;

    // we always hash the first subblock (it always contains something)
    hash_arbitrary_swizzled(data, width, height, block_width, block_height, block_size, hash_state);

    if (height > block_height) {
        hash_arbitrary_swizzled(data + block_size, width, height - block_height, block_width, block_height, block_size, hash_state);
    }

    if (width > block_width) {
        hash_arbitrary_swizzled(data + 2 * block_size, width - block_width, height, block_width, block_height, block_size, hash_state);
    }

    if (height > block_height && width > block_width) {
        hash_arbitrary_swizzled(data + 3 * block_size, width - block_width, height - block_height, block_width, block_height, block_size, hash_state);
    }
}

// hash only the visible pixels of a tiled texture
static void hash_unaligned_tiled(const uint8_t *data, uint32_t width, uint32_t height, uint32_t block_width, uint32_t block_height, uint32_t bpp, XXH3_state_t *hash_state) {
    // a tile is 32x32
    constexpr uint32_t tile_mask = 0x1F;

    const uint32_t width_down_aligned = align_down(width, 32);
    const uint32_t height_down_aligned = align_down(height, 32);

    // we need to take blocks into account, so consider a block line as
    // a 32xblock_height rectangle of pixels
    const uint32_t tile_block_lines = 32 / block_height;
    const uint32_t total_line_size = (32 * block_height * bpp) / 8;

    if (width == width_down_aligned) {
        // just hash everything (except the bottom) in one go
        const uint32_t hash_size = (width * height_down_aligned * bpp) / 8;
        XXH3_64bits_update(hash_state, data, hash_size);
        data += hash_size;
    } else {
        // need to hash block lines one by one
        const uint32_t block_lines = height_down_aligned / 32;
        const uint32_t filled_line_size = (width_down_aligned * 32 * bpp) / 8;
        const uint32_t end_line_used = ((width & tile_mask) * block_height * bpp) / 8;

        // we are only using the left of the tiles
        for (uint32_t block_line = 0; block_line < block_lines; block_line++) {
            XXH3_64bits_update(hash_state, data, filled_line_size);
            data += filled_line_size;

            for (uint32_t tile_block_line = 0; tile_block_line < tile_block_lines; tile_block_line++) {
                XXH3_64bits_update(hash_state, data, end_line_used);
                data += total_line_size;
            }
        }
    }

    if (height == height_down_aligned)
        // we are done
        return;

    // we are only using the top of the tiles
    const uint32_t tile_size = (32 * 32 * bpp) / 8;
    const uint32_t used_tile_size = (32 * (height & tile_mask) * bpp) / 8;
    const uint32_t nb_tiles_x = width_down_aligned / 32;
    for (uint32_t tile_x = 0; tile_x < nb_tiles_x; tile_x++) {
        XXH3_64bits_update(hash_state, data, used_tile_size);
        data += tile_size;
    }

    if (width == width_down_aligned)
        // we are done
        return;

    // We are only using the top left part of the bottom right tile
    const uint32_t end_line_used = ((width & tile_mask) * block_height * bpp) / 8;
    const uint32_t nb_lines_used = (height & tile_mask) / block_height;
    for (uint32_t line = 0; line < nb_lines_used; line++) {
        XXH3_64bits_update(hash_state, data, end_line_used);
        data += total_line_size;
    }
}

static bool seh_hash_unaligned_tiled(const uint8_t *data, uint32_t width, uint32_t height, uint32_t block_width, uint32_t block_height, uint32_t bpp, XXH3_state_t *hash_state) {
#ifdef _WIN32
    __try {
        hash_unaligned_tiled(data, width, height, block_width, block_height, bpp, hash_state);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    hash_unaligned_tiled(data, width, height, block_width, block_height, bpp, hash_state);
    return true;
#endif
}

static bool seh_hash_arbitrary_swizzled(const uint8_t *data, uint32_t width, uint32_t height, uint32_t texture_width, uint32_t texture_height, uint32_t texture_size, XXH3_state_t *hash_state) {
#ifdef _WIN32
    __try {
        hash_arbitrary_swizzled(data, width, height, texture_width, texture_height, texture_size, hash_state);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    hash_arbitrary_swizzled(data, width, height, texture_width, texture_height, texture_size, hash_state);
    return true;
#endif
}

uint64_t hash_texture_nostride(const SceGxmTexture &texture, const MemState &mem) {
    const SceGxmTextureFormat format = gxm::get_format(texture);
    const SceGxmTextureBaseFormat base_format = gxm::get_base_format(format);
    const Ptr<const uint8_t> data(texture.data_addr << 2);

    if (!data)
        return 0;

    uint32_t width = gxm::get_width(texture);
    uint32_t height = gxm::get_height(texture);
    auto [block_width, block_height] = gxm::get_block_size(base_format);
    width = align(width, block_width);
    height = align(height, block_height);

    // put the width and height of the texture in the hash
    // also put the gamma mode in case the same texture is used with and without srgb
    // and put the swizzle, although it's only used for textures with 3 or more components
    uint64_t hash = width << 16
        | height
        | static_cast<uint64_t>(texture.gamma_mode != 0) << 32
        | static_cast<uint64_t>(texture.swizzle_format) << 33;

    // handle paletted texture (create one hash for each variant)
    switch (base_format) {
    case SCE_GXM_TEXTURE_BASE_FORMAT_P4:
        hash ^= hash_palette_data(texture, 16, mem);
        // update the block dimensions in this case (needed for hashing latter)
        block_width = 2;
        block_height = 1;
        break;
    case SCE_GXM_TEXTURE_BASE_FORMAT_P8:
        hash ^= hash_palette_data(texture, 256, mem);
        break;
    default:
        break;
    }

    // special case
    if (gxm::is_yuv_format(base_format)) {
        hash ^= hash_guest_texture_bytes(mem, data.address(), gxm::texture_size_first_mip(texture));
        return hash;
    }

    const uint32_t bpp = gxm::bits_per_pixel(base_format);

    // if there is no pixel in the stride, we can just hash the whole texture
    bool has_no_stride = true;
    uint32_t stride_in_pixels = width;
    switch (texture.texture_type()) {
    case SCE_GXM_TEXTURE_LINEAR_STRIDED:
        stride_in_pixels = (gxm::get_stride_in_bytes(texture) * 8) / bpp;
        has_no_stride = stride_in_pixels == width;
        break;
    case SCE_GXM_TEXTURE_LINEAR:
        stride_in_pixels = align(width, 8);
        has_no_stride = stride_in_pixels == width;
        break;
    case SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY:
    case SCE_GXM_TEXTURE_CUBE_ARBITRARY:
        // it has no stride if both width and height are powers of 2
        has_no_stride = (width & (width - 1)) == 0 && (height & (height - 1)) == 0;
        break;
    case SCE_GXM_TEXTURE_TILED:
        // it has no stride if both the width and height are multiple of the tile size (32)
        stride_in_pixels = align(width, 32);
        has_no_stride = (width & 0x1F) == 0 && (height & 0x1F) == 0;
        break;
    default:
        break;
    }

    if (has_no_stride) {
        // just hash the whole first mips and we are done
        // perform the computation with 64-bit integers for safety
        // I checked, width * height * bpp will always fit in a 32-bit unsigned integer
        uint32_t texture_size = (width * height * bpp) / 8;
        hash ^= hash_guest_texture_bytes(mem, data.address(), texture_size);
        return hash;
    }

    // all the pixels are not in a contiguous memory range
    static XXH3_state_t *hash_state = XXH3_createState();
    XXH3_64bits_reset(hash_state);

    if (texture.texture_type() == SCE_GXM_TEXTURE_LINEAR || texture.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED) {
        // hash line by line
        // need to take block compressed textures into account
        uint32_t block_stride_in_bytes = (stride_in_pixels * block_height * bpp) / 8;
        uint32_t block_width_in_bytes = (width * block_height * bpp) / 8;
        uint32_t nb_blocks_y = height / block_height;
        for (uint32_t block_y = 0; block_y < nb_blocks_y; block_y++) {
            const void *row = Ptr<const void>(data.address() + block_y * block_stride_in_bytes).get(mem);
            if (!seh_xxh3_update(hash_state, row, block_width_in_bytes)) {
                LOG_WARN_ONCE("texture hash (strided): fault reading guest 0x{:08X} row {} (page-table) — hash truncated", data.address(), block_y);
                break;
            }
        }

        hash ^= XXH3_64bits_digest(hash_state);
        return hash;
    }

    if (texture.texture_type() == SCE_GXM_TEXTURE_TILED) {
        // some side tiles have non-used pixels
        if (!seh_hash_unaligned_tiled(data.get(mem), width, height, block_width, block_height, bpp, hash_state))
            LOG_WARN_ONCE("texture hash (tiled): fault reading guest 0x{:08X} (page-table) — hash truncated", data.address());

        hash ^= XXH3_64bits_digest(hash_state);
        return hash;
    }

    // texture is arbitrarily swizzled
    // hash completely used block by completely used block
    const uint32_t texture_width = next_power_of_two(width);
    const uint32_t texture_height = next_power_of_two(height);
    const uint32_t texture_size = (texture_width * texture_height * bpp) / 8;
    if (!seh_hash_arbitrary_swizzled(data.get(mem), width, height, texture_width, texture_height, texture_size, hash_state))
        LOG_WARN_ONCE("texture hash (swizzled): fault reading guest 0x{:08X} (page-table) — hash truncated", data.address());
    hash ^= XXH3_64bits_digest(hash_state);
    return hash;
}

uint16_t get_upload_mip(const uint16_t true_mip, const uint16_t width, const uint16_t height) {
    uint16_t max_mip_text = std::bit_width(std::min(width, height));
    return std::min(true_mip, max_mip_text);
}
} // namespace texture

using namespace texture;

namespace {
size_t palette_variants_kept(const uint32_t guest_bytes, const SceGxmTextureBaseFormat base_format) {
    const uint64_t rgba_bytes = std::max<uint64_t>(1, static_cast<uint64_t>(guest_bytes) * (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_P4 ? 8 : 4));
    return static_cast<size_t>(std::clamp<uint64_t>((64ull << 20) / rgba_bytes, 4, 64));
}

constexpr size_t linear_indices_budget = 32u << 20;
} // namespace

TextureCache::ContentKey TextureCache::content_key(TextureGxmDataRepr shape, const uint64_t hash, const uint64_t palette_hash) {
    shape[2] = 0;
    ContentKey key;
    key.hash = hash;
    key.palette_hash = palette_hash;
    key.shape = shape;
    return key;
}

TextureCache::ContentKey TextureCache::registered_key(const TextureCacheInfo &info) {
    return content_key(std::bit_cast<TextureGxmDataRepr>(info.texture), info.registered_hash, info.registered_palette_hash);
}

void TextureCache::remember_content(TextureCacheInfo &info) {
    forget_content(info);
    if (!info.use_hash || info.texture_size == 0)
        return;
    info.registered_hash = info.hash;
    info.registered_palette_hash = info.palette_hash;
    info.content_registered = true;
    content_lookup[registered_key(info)] = &info;
}

void TextureCache::forget_content(TextureCacheInfo &info) {
    if (!info.content_registered)
        return;
    const auto it = content_lookup.find(registered_key(info));
    if (it != content_lookup.end() && it->second == &info)
        content_lookup.erase(it);
    info.content_registered = false;
}

bool TextureCache::content_left_address(const TextureCacheInfo &info, const MemState &mem) {
    return !info.content_registered || (hash_texture_data(info.texture, info.texture_size, mem) ^ 1) != info.registered_hash;
}

// an unchanged texture is no longer read each scene once its memory is watched
bool TextureCache::content_changed(TextureCacheInfo &info, const SceGxmTexture &gxm_texture, MemState &mem) {
    const bool as_replacement = import_textures || export_textures;
    const auto check = [&] {
        const uint64_t previous_hash = info.hash;
        info.hash = as_replacement ? hash_texture_nostride(gxm_texture, mem) : hash_texture_data(gxm_texture, info.texture_size, mem) ^ 1;
        return info.hash != previous_hash;
    };

    const bool palette_unknown = gxm_texture.palette_addr == 0 && gxm::is_paletted_format(gxm::get_base_format(gxm::get_format(gxm_texture)));
    if (!mem.write_watch.active() || as_replacement || palette_unknown)
        return check();

    TextureCacheInfo::Watch &watch = info.watch;
    const Address address = gxm_texture.data_addr << 2;
    const auto unwritten = [&] {
        return mem.write_watch.unwritten_since(watch.since, address, info.texture_size);
    };
    if (watch.since != 0) {
        if (unwritten()) {
            // some are compared all the same so a write that went unnoticed cannot stay on screen
            constexpr uint32_t skips_per_comparison = 64;
            const bool compare = watch.skipped == 0 || (watch.skipped + info.index) % skips_per_comparison == 0;
            watch.skipped++;
            if (!compare || !check())
                return false;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (unwritten()) {
                LOG_ERROR("Unhandled write to the watched texture at {} ({} bytes), all textures are compared every scene from now on", log_hex(address), info.texture_size);
                mem.write_watch.give_up();
            }
            watch = {};
            return true;
        }
        // memory written often is cheaper to compare each time
        const uint32_t checks_needed = watch.skipped >= 600 ? TextureCacheInfo::Watch{}.checks_needed : std::min(watch.checks_needed * 2, 256u);
        watch = {};
        watch.checks_needed = checks_needed;
    }

    // watched before it is read so a write in between counts
    if (watch.steady_checks >= watch.checks_needed)
        watch.since = watch_guest_writes(mem, address, info.texture_size);
    const bool changed = check();
    watch.steady_checks = changed ? 0 : watch.steady_checks + 1;
    return changed;
}

void TextureCache::move_entry(TextureCacheInfo &info, const TextureGxmDataRepr &texture_repr, const uint32_t texture_size, const uint64_t hash) {
    erase_key(info);
    texture_lookup[texture_repr] = &info;
    info.texture = std::bit_cast<SceGxmTexture>(texture_repr);
    info.texture_size = texture_size;
    info.hash = hash;
    info.use_hash = true;
    info.dirty = false;
    info.last_hash_scene = current_scene;
    info.watch = {};
}

void TextureCache::erase_key(const TextureCacheInfo &info) {
    const TextureGxmDataRepr key = std::bit_cast<TextureGxmDataRepr>(info.texture);
    const auto it = texture_lookup.find(key);
    if (it != texture_lookup.end() && it->second == &info)
        texture_lookup.erase(it);
    const auto family = palette_families.find(palette_family_key(key));
    if (family != palette_families.end()) {
        auto &variants = family->second;
        variants.erase(std::remove(variants.begin(), variants.end(), &info), variants.end());
        if (variants.empty())
            palette_families.erase(family);
    }
}

TextureGxmDataRepr TextureCache::palette_family_key(TextureGxmDataRepr key) {
    key[3] &= ~0x03FFFFFFu;
    return key;
}

const uint8_t *TextureCache::kept_linear_indices(LinearIndices &kept, const uint32_t mip, const uint8_t *swizzled, const uint32_t width, const uint32_t height, const uint32_t address, const MemState &mem) {
    const uint32_t count = width * height;
    const uint64_t hash = hash_guest_texture_bytes(mem, address, count);
    if (mip < kept.mip_hash.size() && kept.mip_hash[mip] == hash && kept.mip_data[mip].size() == count)
        return kept.mip_data[mip].data();
    if (kept.mip_hash.size() <= mip) {
        kept.mip_hash.resize(mip + 1);
        kept.mip_data.resize(mip + 1);
    }
    std::vector<uint8_t> &data = kept.mip_data[mip];
    linear_indices_bytes -= data.size();
    data.resize(count);
    linear_indices_bytes += count;
    swizzled_texture_to_linear_texture(data.data(), swizzled, static_cast<uint16_t>(width), static_cast<uint16_t>(height), 8);
    kept.mip_hash[mip] = hash;
    return data.data();
}

void TextureCache::trim_linear_indices(const TextureGxmDataRepr &keep) {
    while (linear_indices_bytes > linear_indices_budget) {
        auto oldest = linear_indices.end();
        for (auto it = linear_indices.begin(); it != linear_indices.end(); ++it)
            if (it->first != keep && (oldest == linear_indices.end() || it->second.last_use < oldest->second.last_use))
                oldest = it;
        if (oldest == linear_indices.end())
            return;
        for (const auto &data : oldest->second.mip_data)
            linear_indices_bytes -= data.size();
        linear_indices.erase(oldest);
    }
}

bool TextureCache::init(const bool hashless_texture_cache, const fs::path &texture_folder, std::string_view game_id, const size_t sampler_cache_size) {
    use_protect = hashless_texture_cache;
    content_lookup.clear();
    palette_families.clear();
    linear_indices.clear();
    linear_indices_bytes = 0;

    // initialize the texture queue
    texture_queue.init(TextureCacheSize);
    // set the proper index of each entry
    for (size_t i = 0; i < TextureCacheSize; i++)
        texture_queue.items[i].content.index = static_cast<int>(i);

    // prevent stutter caused by the hashmap resizing
    texture_lookup.reserve(TextureCacheSize);

    use_sampler_cache = sampler_cache_size > 0;
    if (use_sampler_cache) {
        sampler_queue.init(sampler_cache_size);

        for (size_t i = 0; i < sampler_cache_size; i++)
            sampler_queue.items[i].content.index = static_cast<int>(i);

        sampler_lookup.reserve(sampler_cache_size);
    }

    export_folder = texture_folder / "export" / std::string(game_id);
    import_folder = texture_folder / "import" / std::string(game_id);

    refresh_available_textures();

    return true;
}

void TextureCache::upload_texture(const SceGxmTexture &gxm_texture, MemState &mem) {
    R_PROFILE(__func__);

    bool is_vulkan = (backend == renderer::Backend::Vulkan);

    const SceGxmTextureFormat fmt = gxm::get_format(gxm_texture);
    const SceGxmTextureBaseFormat base_format = gxm::get_base_format(fmt);

    if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_YUV422) {
        LOG_ERROR_ONCE("Unimplemented YUV format 0x{:0X}, please report it to the developers.", fmt::underlying(base_format));
        return;
    }

    uint32_t width = gxm::get_width(gxm_texture);
    uint32_t height = gxm::get_height(gxm_texture);

    const Ptr<uint8_t> data(gxm_texture.data_addr << 2);
    uint8_t *texture_data = data.get(mem);

    if (!texture_data) {
        LOG_ERROR_ONCE("Texture data at 0x{:X} is not mapped ({}x{} format 0x{:X}) - keeping the previous texture content", gxm_texture.data_addr << 2, width, height, fmt::underlying(fmt));
        return;
    }

    static thread_local std::vector<uint8_t> texture_staging;
    if (mem.use_page_table) {
        uint32_t total_size = gxm::texture_size(gxm_texture);
        const auto tt = gxm_texture.texture_type();
        if (tt == SCE_GXM_TEXTURE_CUBE || tt == SCE_GXM_TEXTURE_CUBE_ARBITRARY) {
            const uint32_t face = gxm::texture_size_first_mip(gxm_texture);
            const uint32_t safe_cube = 6u * (2u * face + 2048u); // 6 faces x (mip-chain slack + 2048 face align)
            total_size = std::max(total_size, safe_cube);
        }
        if (total_size > 0) {
            constexpr uint32_t staging_pad = 0x4000; // absorb minor decode overshoot past texture_size
            texture_staging.assign(static_cast<size_t>(total_size) + staging_pad, 0);
            const uint32_t copied = safe_copy_guest_range(mem, data.address(), texture_staging.data(), total_size);
            if (copied < total_size)
                LOG_WARN_ONCE("upload_texture: guest texture 0x{:08X} size 0x{:X}: only 0x{:X} bytes readable (page-table buffer boundary) — tail zero-filled", data.address(), total_size, copied);
            texture_data = texture_staging.data();
        }
    }

    std::vector<uint8_t> &texture_data_decompressed = scratch_decompressed;
    std::vector<uint8_t> &texture_pixels_lineared = scratch_lineared;
    texture_data_decompressed.clear();
    texture_pixels_lineared.clear();

    const void *pixels = nullptr;

    uint32_t pixels_per_stride = 0;
    uint32_t bpp = gxm::bits_per_pixel(base_format);
    uint32_t bytes_per_pixel = (bpp + 7) >> 3;

    const auto texture_type = gxm_texture.texture_type();
    const bool is_swizzled = (texture_type == SCE_GXM_TEXTURE_SWIZZLED) || (texture_type == SCE_GXM_TEXTURE_CUBE) || (texture_type == SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY) || (texture_type == SCE_GXM_TEXTURE_CUBE_ARBITRARY);

    uint32_t mip_index = 0;
    uint32_t total_mip = get_upload_mip(gxm_texture.true_mip_count(), width, height);
    uint32_t face_uploaded_count = 0;
    uint32_t face_total_count;
    uint32_t total_source_so_far = 0;

    // Modified during decompression
    const uint32_t org_width = width;
    const uint32_t org_height = height;

    uint32_t face_align_bytes = 4;

    // > 0 means texture cube
    int upload_type = 0;

    face_total_count = 1;
    if (texture_type == SCE_GXM_TEXTURE_CUBE || texture_type == SCE_GXM_TEXTURE_CUBE_ARBITRARY) {
        upload_type = 1;
        face_total_count = 6;

        if (gxm_texture.mip_count != 0xF) {
            const bool twok_align_cond1 = width >= 32 && height >= 32 && (bpp <= 8 || gxm::is_block_compressed_format(base_format));
            const bool twok_align_cond2 = width >= 16 && height >= 16 && (bpp == 16 || bpp == 32);
            const bool twok_align_cond3 = width >= 8 && height >= 8 && bpp == 64;

            if (twok_align_cond1 || twok_align_cond2 || twok_align_cond3) {
                face_align_bytes = 2048;
            }
        }
    }

    const bool index_first = base_format == SCE_GXM_TEXTURE_BASE_FORMAT_P8 && upload_type == 0 && (texture_type == SCE_GXM_TEXTURE_SWIZZLED || texture_type == SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY);
    LinearIndices *kept = nullptr;
    if (index_first && upload_paletted) {
        const auto family = palette_families.find(upload_family_key);
        if (family != palette_families.end() && family->second.size() >= 2) {
            kept = &linear_indices[upload_family_key];
            kept->last_use = ++linear_indices_clock;
        }
    }

    uint32_t layout_width;
    uint32_t layout_height;
    if (gxm_texture.mip_count == 0xF && texture_type == SCE_GXM_TEXTURE_LINEAR) {
        // a mipcount of 0xF means no mips, so for cube and planes, they follow each other directly without padding
        layout_width = width;
        layout_height = height;
    } else {
        layout_width = next_power_of_two(width);
        layout_height = next_power_of_two(height);
    }
    auto [block_width, block_height] = gxm::get_block_size(base_format);
    // block size in bytes
    const uint32_t block_size = (block_width * block_height * bpp) / 8;
    // from the number of pixels in a mipmap, we can get the number of blocks by shifting to the right by block_shift
    const uint32_t block_shift = std::bit_width(block_width * block_height) - 1;

    uint32_t align_width = block_width;
    uint32_t align_height = block_height;
    if (texture_type == SCE_GXM_TEXTURE_LINEAR) {
        align_width = std::max(align_width, 8U);
    } else if (texture_type == SCE_GXM_TEXTURE_TILED) {
        align_width = std::max(align_width, 32U);
        align_height = std::max(align_height, 32U);
    }

    const uint32_t org_layout_width = layout_width;
    const uint32_t org_layout_height = layout_height;

    while (face_uploaded_count < face_total_count && org_width > 0 && org_height > 0) {
        pixels = texture_data;
        bool unswizzled = false;

        bpp = gxm::bits_per_pixel(base_format);
        bytes_per_pixel = (bpp + 7) >> 3;

        SceGxmTextureBaseFormat upload_format = base_format;
        uint32_t memory_height = height;

        // Get pixels per stride
        pixels_per_stride = width;
        switch (texture_type) {
        case SCE_GXM_TEXTURE_SWIZZLED_ARBITRARY:
        case SCE_GXM_TEXTURE_CUBE_ARBITRARY:
            pixels_per_stride = next_power_of_two(width);
            memory_height = next_power_of_two(height);
            break;
        case SCE_GXM_TEXTURE_LINEAR_STRIDED:
            pixels_per_stride = gxm::get_stride_in_bytes(gxm_texture) / bytes_per_pixel;
            if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_P4 || gxm::is_etc_format(base_format)) // 4 bits per pixel, therefore bytes_per_pixel should be 0.5 and not 1, correct it here
                pixels_per_stride *= 2;
            break;
        default:
            break;
        }
        pixels_per_stride = align(pixels_per_stride, align_width);
        memory_height = align(memory_height, align_height);

        // A queued bind can be processed after the game released the staging memory, and reading it crashes on decommitted.
        {
            const uint32_t src_read_size = (pixels_per_stride * memory_height * gxm::bits_per_pixel(base_format)) / 8;
            const Address src_address = (gxm_texture.data_addr << 2) + total_source_so_far;
            if (src_read_size > 0 && !is_valid_addr_range(mem, src_address, src_address + src_read_size)) {
                LOG_WARN("Texture upload source is not in valid memory (addr=0x{:08X} size={}), skipping upload", src_address, src_read_size);
                break;
            }
        }

        // perform all needed conversions (formats not supported by modern GPUs)
        switch (base_format) {
        case SCE_GXM_TEXTURE_BASE_FORMAT_P4:
        case SCE_GXM_TEXTURE_BASE_FORMAT_P8:
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            if (base_format == SCE_GXM_TEXTURE_BASE_FORMAT_P8) {
                const uint8_t *indices = static_cast<const uint8_t *>(pixels);
                if (kept) {
                    indices = kept_linear_indices(*kept, mip_index, indices, pixels_per_stride, memory_height, (gxm_texture.data_addr << 2) + total_source_so_far, mem);
                    unswizzled = true;
                } else if (index_first) {
                    texture_pixels_lineared.resize(pixels_per_stride * memory_height);
                    swizzled_texture_to_linear_texture(texture_pixels_lineared.data(), indices, pixels_per_stride, memory_height, 8);
                    indices = texture_pixels_lineared.data();
                    unswizzled = true;
                }
                palette_texture_to_rgba_8(reinterpret_cast<uint32_t *>(texture_data_decompressed.data()),
                    indices, pixels_per_stride, memory_height, get_texture_palette(gxm_texture, mem));
            } else {
                palette_texture_to_rgba_4(reinterpret_cast<uint32_t *>(texture_data_decompressed.data()),
                    static_cast<const uint8_t *>(pixels), pixels_per_stride, memory_height, get_texture_palette(gxm_texture, mem));
            }
            pixels = texture_data_decompressed.data();
            bytes_per_pixel = 4;
            bpp = 32;
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8;
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP:
        case SCE_GXM_TEXTURE_BASE_FORMAT_PVRT4BPP:
        case SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII2BPP:
        case SCE_GXM_TEXTURE_BASE_FORMAT_PVRTII4BPP:
            if (support_pvrt) {
                LOG_INFO_ONCE("Your device support SCE_GXM_TEXTURE_BASE_FORMAT_PVRT");
                break;
            }
            if (!is_swizzled)
                LOG_ERROR_ONCE("Unhandled non-swizzled PVRT format, please report it to the developers");

            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            // this actually also unswizzles the texture
            decompress_compressed_texture(base_format, texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
            bytes_per_pixel = 4;
            bpp = 32;
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8;
            pixels = texture_data_decompressed.data();
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_U8U3U3U2:
            // Convert U8U3U3U2 to U8U8U8U8
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            convert_U8U3U3U2_to_U8U8U8U8(texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
            pixels = texture_data_decompressed.data();
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8;
            bpp = 32;
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_SE5M9M9M9:
            // this format is supported on all GPUs with vulkan
            if (is_vulkan && support_e5rgb9) {
                LOG_INFO_ONCE("Your device support SCE_GXM_TEXTURE_BASE_FORMAT_SE5M9M9M9");
                break;
            }
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 6);
            decompress_packed_float_e5m9m9m9(base_format, texture_data_decompressed.data(), pixels, width, memory_height);
            pixels = texture_data_decompressed.data();
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_U2F10F10F10:
            // openGL keeps its (wrong) path
            if (!is_vulkan) {
                LOG_INFO_ONCE("Your device support SCE_GXM_TEXTURE_BASE_FORMAT_U2F10F10F10");
                break;
            }
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 8);
            convert_u2f10f10f10_to_f16f16f16f16(texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height, fmt);
            pixels = texture_data_decompressed.data();
            bytes_per_pixel = 8;
            bpp = 64;
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_F16F16F16F16;
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_X8U24:
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            if (is_vulkan && support_x8d24) {
                LOG_INFO_ONCE("Your device support SCE_GXM_TEXTURE_BASE_FORMAT_X8U24");
                break;
            } else if (is_vulkan) {
                // d24_u8 or x8_d24 is not supported on all GPUs (thanks AMD)
                convert_x8u24_to_f32(texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height, fmt);
                upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_F32;
            } else {
                // X8 = [24-31], D24 = [0-23], technically this is GL_UNSIGNED_INT_24_8_REV which does not exist
                // TODO: Requires shader to convert the normalized value read by GL to unsigned int. Just multiply by 2^24-1 when reading and you're done.
                // TODO: this is wrong, the depth is in the upper or lower 24 bits according to the swizzle
                convert_x8u24_to_u24x8(texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
            }
            pixels = texture_data_decompressed.data();
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_F32M:
            // Convert F32M to F32
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            convert_f32m_to_f32(texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
            pixels = texture_data_decompressed.data();
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_F32;
            break;
        case SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P2:
        case SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3: {
            const bool is_p3 = base_format == SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3;
            const auto yuv_swizzle = static_cast<SceGxmTextureSwizzleYUV420Mode>(fmt & SCE_GXM_TEXTURE_SWIZZLE_MASK);
            const bool v_plane_first = is_p3 && (yuv_swizzle == SCE_GXM_TEXTURE_SWIZZLE_YVU_CSC0 || yuv_swizzle == SCE_GXM_TEXTURE_SWIZZLE_YVU_CSC1);
            texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
            yuv420_texture_to_rgb(yuv_conversion_cache, texture_data_decompressed.data(), static_cast<const uint8_t *>(pixels), pixels_per_stride, memory_height, layout_width, layout_height, is_p3, v_plane_first);
            pixels = texture_data_decompressed.data();
            bpp = 32;
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8;
            break;
        }
        default:
            break;
        }

        const bool is_etc = gxm::is_etc_format(base_format);
        if (texture_type == SCE_GXM_TEXTURE_TILED && is_etc)
            LOG_ERROR_ONCE("Unhandled tiled ETC1 format, please report it to the developers");

        if (!unswizzled && texture_type != SCE_GXM_TEXTURE_LINEAR && texture_type != SCE_GXM_TEXTURE_LINEAR_STRIDED && !gxm::is_pvrt_format(base_format)
            && !(texture_type == SCE_GXM_TEXTURE_TILED && is_etc)) {
            // Convert data to linear layout
            // a conversion above may have widened the texels
            bytes_per_pixel = (bpp + 7) >> 3;
            texture_pixels_lineared.resize(pixels_per_stride * memory_height * bytes_per_pixel);

            if (is_swizzled && (gxm::is_bcn_format(base_format) || is_etc))
                // just unswizzle the blocks
                resolve_z_order_compressed_texture(base_format, texture_pixels_lineared.data(), pixels, pixels_per_stride, memory_height);
            else if (is_swizzled)
                swizzled_texture_to_linear_texture(texture_pixels_lineared.data(), static_cast<const uint8_t *>(pixels), pixels_per_stride, memory_height,
                    static_cast<std::uint8_t>(bpp));
            else
                tiled_texture_to_linear_texture(texture_pixels_lineared.data(), static_cast<const uint8_t *>(pixels), pixels_per_stride, memory_height,
                    static_cast<std::uint8_t>(bpp));

            pixels = texture_pixels_lineared.data();
        }

        if (is_etc) {
            const size_t etc_bytes = static_cast<size_t>(pixels_per_stride) * memory_height / 2;
            if (pixels != texture_pixels_lineared.data()) {
                texture_pixels_lineared.resize(etc_bytes);
                memcpy(texture_pixels_lineared.data(), pixels, etc_bytes);
                pixels = texture_pixels_lineared.data();
            }
            for (size_t i = 0; i + 4 <= etc_bytes; i += 4)
                std::reverse(texture_pixels_lineared.begin() + i, texture_pixels_lineared.begin() + i + 4);
        }

        if (current_info->as_astc) {
            const uint32_t block_count = (pixels_per_stride / 4) * (memory_height / 4);
            texture_data_decompressed.resize(block_count * 16);
            convert_bc1_to_astc(texture_data_decompressed.data(), static_cast<const uint8_t *>(pixels), block_count);
            pixels = texture_data_decompressed.data();
            upload_format = SCE_GXM_TEXTURE_BASE_FORMAT_ASTC4x4;
        } else if (is_etc ? !support_etc : (!support_dxt && gxm::is_bcn_format(base_format))) {
            // decompress the texture
            const int num_comp = is_etc ? 4 : gxm::get_num_components(base_format);
            texture_data_decompressed.resize(pixels_per_stride * memory_height * num_comp);
            decompress_compressed_texture(base_format, texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
            pixels = texture_data_decompressed.data();
            bpp = num_comp * 8;
            upload_format = get_matching_decompressed_format(base_format);
        }

        upload_texture_impl(upload_format, width, height, mip_index, pixels, upload_type, pixels_per_stride);
        if (export_textures) {
            if (is_etc && support_etc) {
                // DDS has no ETC format so export the decoded texture
                texture_data_decompressed.resize(pixels_per_stride * memory_height * 4);
                decompress_compressed_texture(base_format, texture_data_decompressed.data(), pixels, pixels_per_stride, memory_height);
                export_texture_impl(SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8, width, height, mip_index, texture_data_decompressed.data(), upload_type, pixels_per_stride);
            } else {
                export_texture_impl(upload_format, width, height, mip_index, pixels, upload_type, pixels_per_stride);
            }
        }

        const uint32_t nb_pixels = align(layout_width, align_width) * align(layout_height, align_height);
        const uint32_t mip_size = (nb_pixels >> block_shift) * block_size;
        texture_data += mip_size;
        total_source_so_far += mip_size;

        mip_index++;
        width /= 2;
        height /= 2;
        layout_width /= 2;
        layout_height /= 2;

        if (mip_index == total_mip) {
            if ((texture_type == SCE_GXM_TEXTURE_CUBE || texture_type == SCE_GXM_TEXTURE_CUBE_ARBITRARY) && gxm_texture.mip_count != 0xF) {
                // we must do as if all possible mips are here
                while (layout_width > 0 && layout_height > 0) {
                    const uint32_t nb_pixels = align(layout_width, align_width) * align(layout_height, align_height);
                    const uint32_t mip_size = (nb_pixels >> block_shift) * block_size;
                    texture_data += mip_size;
                    total_source_so_far += mip_size;
                    layout_width /= 2;
                    layout_height /= 2;
                }
            }

            mip_index = 0;
            face_uploaded_count++;

            layout_width = org_layout_width;
            layout_height = org_layout_height;
            width = org_width;
            height = org_height;

            upload_type++;

            uint32_t source_unaligned_size = total_source_so_far;
            total_source_so_far = align(total_source_so_far, face_align_bytes);

            texture_data += total_source_so_far - source_unaligned_size;
        }
    }

    if (kept)
        trim_linear_indices(upload_family_key);

    // one very large texture should not keep its buffers forever
    if (texture_data_decompressed.capacity() > 32u * 1024 * 1024)
        std::vector<uint8_t>().swap(texture_data_decompressed);
    if (texture_pixels_lineared.capacity() > 32u * 1024 * 1024)
        std::vector<uint8_t>().swap(texture_pixels_lineared);
}

// remove everything related to the sampler state
static constexpr TextureGxmDataRepr default_texture_mask = {
    0x981E0000,
    0xFFFFFFFF,
    0xFFFFFFFC,
    0xF3FFFFFF
};
static constexpr TextureGxmDataRepr strided_texture_mask = {
    0x9FFE0E06,
    0xFFFFFFFF,
    0xFFFFFFFC,
    0xF3FFFFFF
};

void TextureCache::cache_and_bind_texture(const SceGxmTexture &gxm_texture, MemState &mem) {
    R_PROFILE(__func__);

    size_t index = 0;
    bool configure = false;
    bool upload = false;

    // Try to find GXM texture in cache.
    int cached_gxm_texture_index = -1;
    TextureGxmDataRepr texture_repr = std::bit_cast<TextureGxmDataRepr>(gxm_texture);
    if (use_sampler_cache) {
        // remove the sampler state from the representation
        const TextureGxmDataRepr &mask = (gxm_texture.texture_type() == SCE_GXM_TEXTURE_LINEAR_STRIDED) ? strided_texture_mask : default_texture_mask;
        for (int i = 0; i < 4; i++)
            texture_repr[i] &= mask[i];
    }
    const SceGxmTextureBaseFormat key_base_format = gxm::get_base_format(gxm::get_format(gxm_texture));
    const bool paletted = gxm::is_paletted_format(key_base_format) && gxm_texture.palette_addr != 0;
    const uint64_t palette_hash = paletted ? hash_guest_texture_bytes(mem, gxm_texture.palette_addr << 6, (key_base_format == SCE_GXM_TEXTURE_BASE_FORMAT_P4 ? 16 : 256) * sizeof(uint32_t)) : 0;
    if (paletted)
        texture_repr[3] = (texture_repr[3] & ~0x03FFFFFFu) | (static_cast<uint32_t>(palette_hash) & 0x03FFFFFFu);
    auto gxm_it = texture_lookup.find(texture_repr);
    if (gxm_it != texture_lookup.end())
        // we found the texture in the cache
        cached_gxm_texture_index = gxm_it->second->index;

    Address range_protect_begin = 0;
    Address range_protect_end = 0;

    TextureCacheInfo *info;
    if (cached_gxm_texture_index == -1) {
        // Texture not found in cache.
        // track the WHOLE mip chain, not just the first level
        uint32_t texture_size = gxm::texture_size(gxm_texture);
        if (texture_size > 0 && !is_valid_addr_range(mem, gxm_texture.data_addr << 2, (gxm_texture.data_addr << 2) + texture_size))
            texture_size = gxm::texture_size_first_mip(gxm_texture);

        // To prevent protecting too commonly accessed data that belongs to the page where the texture also resides
        // (for example, uniform buffer value and texture data got mixed, so page faults are triggered too many, it's not always good).
        // This works under the assumption that once this big enough texture decided to modify. It will have to modify either all of its data,
        // or replace with an entire new texture.
        bool should_use_hash = true;
        if (use_protect && texture_size >= mem.host_page_size * 4) {
            range_protect_begin = align(gxm_texture.data_addr << 2, mem.host_page_size);
            range_protect_end = align_down((gxm_texture.data_addr << 2) + texture_size, mem.host_page_size);

            if (range_protect_end - range_protect_begin >= mem.host_page_size * 4) {
                should_use_hash = protect_only_is_sufficient;
            }
        }

        uint64_t hash = 0;
        if (should_use_hash) {
            if (import_textures || export_textures)
                hash = hash_texture_nostride(gxm_texture, mem);
            else
                // the xor 1 is to make sure it won't be the same as hash_texture_nostride
                hash = hash_texture_data(gxm_texture, texture_size, mem) ^ 1;
        }

        TextureCacheInfo *duplicate_of = nullptr;
        if (should_use_hash && !import_textures && !export_textures) {
            const ContentKey key = content_key(texture_repr, hash, palette_hash);
            const auto duplicate = content_lookup.find(key);
            if (duplicate != content_lookup.end() && duplicate->second->texture_size > 0 && registered_key(*duplicate->second) == key)
                duplicate_of = duplicate->second;
        }
        // a paletted entry no longer has the palette address its content check would need
        if (move_duplicate_texture_content && duplicate_of && !gxm::is_paletted_format(key_base_format) && content_left_address(*duplicate_of, mem)) {
            info = duplicate_of;
            index = info->index;
            move_entry(*info, texture_repr, texture_size, hash);
            configure = false;
            upload = false;
        } else {
            TextureCacheInfo *stale = nullptr;
            if (paletted && !import_textures && !export_textures) {
                const auto family = palette_families.find(palette_family_key(texture_repr));
                if (family != palette_families.end() && family->second.size() >= palette_variants_kept(texture_size, key_base_format)) {
                    for (TextureCacheInfo *variant : family->second)
                        if (current_frame - variant->last_use_frame >= 2 && (!stale || variant->last_use_frame < stale->last_use_frame))
                            stale = variant;
                }
            }
            if (stale) {
                info = stale;
                index = info->index;
                forget_content(*info);
                erase_key(*info);
                configure = false;
            } else {
                // get the least recently used texture, which info_list_head points to
                info = texture_queue.get_lru();
                index = info->index;
                forget_content(*info);
                if (info->texture_size > 0) {
                    // Cache is full.
                    LOG_WARN_ONCE("Texture cache is full. Starting to replace textures");
                    erase_key(*info);
                }
                configure = true;
            }
            texture_lookup[texture_repr] = info;
            if (paletted)
                palette_families[palette_family_key(texture_repr)].push_back(info);

            upload = true;
            info->texture_size = texture_size;
            info->texture = std::bit_cast<SceGxmTexture>(texture_repr);
            info->palette_hash = palette_hash;
            info->use_hash = should_use_hash;
            info->last_hash_scene = current_scene;
            info->watch = {};
            if (info->use_hash)
                info->hash = hash;
        }
    } else {
        // Texture is cached.
        index = cached_gxm_texture_index;
        info = gxm_it->second;
        configure = false;
        if (info->use_hash) {
            if (current_scene != 0 && info->last_hash_scene == current_scene) {
                upload = false;
            } else {
                info->last_hash_scene = current_scene;
                upload = content_changed(*info, gxm_texture, mem);
            }
        } else {
            range_protect_begin = align(gxm_texture.data_addr << 2, mem.host_page_size);
            range_protect_end = align_down((gxm_texture.data_addr << 2) + info->texture_size, mem.host_page_size);
            upload = info->dirty;
        }
        if (paletted && info->palette_hash != palette_hash) {
            info->palette_hash = palette_hash;
            upload = true;
        }
        if (move_into_rewritten_address && upload && info->use_hash && !import_textures && !export_textures && !gxm::is_paletted_format(key_base_format)) {
            const ContentKey key = content_key(texture_repr, info->hash, palette_hash);
            const auto holder = content_lookup.find(key);
            if (holder != content_lookup.end() && holder->second != info && holder->second->texture_size > 0 && registered_key(*holder->second) == key
                && content_left_address(*holder->second, mem)) {
                TextureCacheInfo *const target = holder->second;
                const uint64_t new_hash = info->hash;
                if (info->content_registered)
                    info->hash = info->registered_hash;
                info->watch = {};
                move_entry(*target, texture_repr, info->texture_size, new_hash);
                info = target;
                index = info->index;
                upload = false;
            }
        }
    }
    current_info = info;

    if (gxm_texture.data_addr == 0) {
        upload = false;
    }

    if (upload && !info->use_hash && (import_textures || export_textures)) {
        // we still need to get a hash of the texture
        info->hash = hash_texture_nostride(gxm_texture, mem);
    }

    importing_texture = false;
    if (upload && import_textures) {
        auto it = available_textures_hash.find(info->hash);
        if (it != available_textures_hash.end()) {
            importing_texture = true;
            loading_texture = it->second;
            // always configure for replacement texture (although it may have no effect)
            // the reason being that we may have two replacement textures for the same gxm identifier
            // with different dimensions, so we can't assume
            configure = true;
        }
    }

    if (upload && !importing_texture && info->is_imported)
        configure = true;

    if (configure || upload) {
        const bool as_astc = bc1_as_astc && upload && !importing_texture && !export_textures && key_base_format == SCE_GXM_TEXTURE_BASE_FORMAT_UBC1
            && few_see_through_blocks(mem, gxm_texture.data_addr << 2, info->texture_size);
        if (info->as_astc != as_astc)
            configure = true;
        info->as_astc = as_astc;
    }

    select(index, gxm_texture);

    if (configure) {
        bool need_configure = true;

        if (importing_texture)
            need_configure = !import_configure_texture();

        if (need_configure) {
            configure_texture(gxm_texture);
            importing_texture = false;
            info->is_imported = false;
        }
    }
    if (upload) {
        if (export_textures && !importing_texture)
            export_select(gxm_texture);

        if (importing_texture)
            import_upload_texture();
        else {
            upload_paletted = paletted;
            upload_family_key = palette_family_key(texture_repr);
            upload_texture(gxm_texture, mem);
            upload_paletted = false;
        }

        if (!info->use_hash) {
            info->dirty = false;
            add_protect(mem, range_protect_begin, range_protect_end - range_protect_begin, MemPerm::ReadOnly, [info, texture_repr](Address, bool) {
                if (memcmp(&info->texture, &texture_repr, sizeof(SceGxmTexture)) == 0) {
                    info->dirty = true;
                }

                return true;
            });
        }

        upload_done();
        if (export_textures && !importing_texture)
            export_done();
        if (importing_texture)
            import_done();

        if (info->use_hash && !import_textures && !export_textures)
            remember_content(*info);
        else
            forget_content(*info);
    }
    importing_texture = false;

    // set the texture as the mru
    info->last_use_frame = current_frame;
    texture_queue.set_as_mru(info);

    // retrieve the appropriate sampler if needed
    if (use_sampler_cache)
        cache_and_bind_sampler(gxm_texture, !texture_supports_linear_filter());
}

int TextureCache::cache_and_bind_sampler(const SceGxmTexture &gxm_texture, bool force_nearest) {
    uint32_t compact_repr = 0;
    if (gxm_texture.texture_type() != SCE_GXM_TEXTURE_LINEAR_STRIDED) {
        compact_repr = 0b01
            | (gxm_texture.vaddr_mode << 2)
            | (gxm_texture.uaddr_mode << 5)
            | (gxm_texture.mip_filter << 8)
            | (gxm_texture.min_filter << 9)
            | (gxm_texture.mag_filter << 11)
            | (gxm_texture.lod_bias << 13)
            | (gxm_texture.lod_min0 << 19)
            | (gxm_texture.lod_min1 << 21);
    } else {
        // has a special representation
        compact_repr = 0b11
            | (gxm_texture.vaddr_mode << 2)
            | (gxm_texture.uaddr_mode << 5)
            | (gxm_texture.mag_filter << 8);
    }

    compact_repr |= (static_cast<uint32_t>(force_nearest) << 23);
    // configure_sampler only enables anisotropy on textures with a mip chain
    compact_repr |= (static_cast<uint32_t>(gxm_texture.true_mip_count() > 1) << 24);

    auto it = sampler_lookup.find(compact_repr);
    if (it != sampler_lookup.end()) {
        sampler_queue.set_as_mru(it->second);
        last_bound_sampler_index = it->second->index;
        return last_bound_sampler_index;
    }

    // we didn't find a matching sampler, create a new one
    SamplerCacheInfo *info = sampler_queue.get_lru();
    if (info->value != 0) {
        // the compact representation can never be 0, so we can erase the previous value
        sampler_lookup.erase(info->value);
    }

    sampler_queue.set_as_mru(info);
    sampler_lookup[compact_repr] = info;

    info->value = compact_repr;
    configure_sampler(info->index, gxm_texture, force_nearest);
    last_bound_sampler_index = info->index;
    return last_bound_sampler_index;
}

} // namespace renderer
