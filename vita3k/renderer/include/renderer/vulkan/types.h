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

#include <renderer/texture_cache.h>

#include <chrono>
#include <deque>
#include <renderer/types.h>
#include <shader/uniform_block.h>
#include <unordered_map>
#include <utility>
#include <vkutil/objects.h>

struct MemState;

namespace renderer::vulkan {

struct VKState;
struct VKRenderTarget;

constexpr int MAX_FRAMES_RENDERING = 3;
constexpr int NB_TEXTURE_STAGING_BUFFERS = 16;

constexpr bool is_frame_timestamp_in_flight(const uint64_t frame_timestamp, const uint64_t current_frame_timestamp) {
    return frame_timestamp != ~uint64_t{ 0 }
    && frame_timestamp <= current_frame_timestamp
        && current_frame_timestamp - frame_timestamp < MAX_FRAMES_RENDERING;
}

struct TextureStagingBuffer {
    vkutil::Buffer buffer;
    uint32_t used_so_far = 0;
    uint64_t scene_timestamp = ~0;
    uint64_t frame_timestamp = ~0;
    vk::Fence waiting_fence;
};

struct TextureCacheEntry {
    vkutil::Image texture;
    bool is_cube;
    uint16_t mip_count;
    uint32_t memory_needed;
    vk::DeviceSize image_bytes = 0;
};

struct VKTextureCache : public TextureCache {
    VKState &state;

    uint64_t release_all_cached_textures();
    uint64_t release_idle_textures();
    uint64_t release_unused_textures(uint64_t min_age, uint32_t max_count, const char *why);

    vk::DeviceSize memory_budget = 0;
    // the budget the memory pressure check grows back to
    vk::DeviceSize default_budget = 0;
    vk::DeviceSize cached_bytes = 0;
    vk::DeviceSize budget_floor = 0;
    std::chrono::steady_clock::time_point next_memory_check{};
    void release_image(TextureCacheEntry &entry);
    void create_image(const vk::ImageCreateInfo &image_info);
    void evict_entry(TextureCacheInfo &info, TextureCacheEntry &entry, bool gpu_idle = false);
    // evicts the least recently used images until the cached bytes plus incoming fit the budget, returns how many and their bytes
    std::pair<uint32_t, vk::DeviceSize> evict_to_budget(vk::DeviceSize incoming, uint64_t min_age, bool gpu_idle = false);
    std::array<uint64_t, TextureCacheSize> last_use_timestamp{};
    uint64_t eviction_batches = 0;
    uint32_t batch_in_flight = 0;
    // evict down to three quarters of what is cached lower the budget to it and free what earlier frames released
    void recover_texture_memory();
    // once a second shrink the budget when the system's available memory is under an eighth of its RAM
    // and while the system moves memory to its swap drop the textures that were not used for 10 seconds
    void relieve_memory_pressure();
    std::array<uint64_t, 10> frame_of_second{};
    uint32_t seconds_seen = 0;
    uint64_t swap_used_kib = 0;
    std::chrono::steady_clock::time_point swapping_until{};
    uint64_t unused_frames() const;

    TextureStagingBuffer staging_buffers[NB_TEXTURE_STAGING_BUFFERS];
    uint32_t staging_idx = 0;
    uint64_t last_waited_scene = 0;
    uint64_t current_scene_timestamp;

    std::array<TextureCacheEntry, TextureCacheSize> textures;
    std::vector<vk::Sampler> samplers;

    TextureCacheEntry *current_texture = nullptr;
    const SceGxmTexture *gxm_texture = nullptr;
    vk::CommandBuffer cmd_buffer = nullptr;
    bool is_texture_transfer_ready = false;

    VKTextureCache(VKState &state);
    // get an available staging buffer, wait for one if all are busy
    void prepare_staging_buffer(bool is_configure = false);

    bool init(const bool hashless_texture_cache, const fs::path &texture_folder, const std::string_view game_id);
    void select(size_t index, const SceGxmTexture &texture) override;
    void configure_texture(const SceGxmTexture &texture) override;
    void upload_texture_impl(SceGxmTextureBaseFormat base_format, uint32_t width, uint32_t height, uint32_t mip_index, const void *pixels, int face, uint32_t pixels_per_stride) override;
    void upload_done() override;
    void configure_sampler(size_t index, const SceGxmTexture &texture, bool no_linear) override;

    bool format_supports_linear_filter(vk::Format format);
    bool texture_supports_linear_filter() override;
    std::unordered_map<VkFormat, bool> linear_filter_support_cache;

    bool format_supports_sampled_image(vk::Format format);
    std::unordered_map<VkFormat, bool> sampled_image_support_cache;

    void import_configure_impl(SceGxmTextureBaseFormat base_format, uint32_t width, uint32_t height, bool is_srgb, uint16_t nb_components, uint16_t mipcount, bool swap_rb) override;

    vk::Sampler get_retrieved_sampler() const {
        return samplers[last_bound_sampler_index];
    }

    void cleanup();
};

struct FrameDescriptor {
    std::vector<vk::DescriptorSet> sets;
    int descriptors_idx = 0;
};

struct FrameObject {
    vk::CommandPool render_pool;
    // we need to have a specific prerender pool because prerender command buffer
    // can be reset if we use too many new textures at once
    vk::CommandPool prerender_pool;

    std::vector<vk::Fence> rendered_fences;
    // equals to state.frame_timestamp when the frame object is used
    uint64_t frame_timestamp;

    // there are at most 16 different textures for a given stage
    // stage_descriptor[i] is the descriptor when using (i+1) textures
    FrameDescriptor vert_descriptors[16];
    FrameDescriptor frag_descriptors[16];

    // descriptor for the color surface
    FrameDescriptor color_descriptor;

    // destroy gpu objects MAX_FRAMES_RENDERING frames later to make sure they are no longer being used
    vkutil::DestroyQueue destroy_queue;
};

struct MappedMemoryBuffer {
    vk::DeviceMemory memory;
    vk::Buffer buffer;
};

struct ExternalBuffer {
    vk::DeviceMemory memory;
    void *extra;
};

struct MappedMemory {
    Address address;
    std::variant<ExternalBuffer, vkutil::Buffer> buffer_impl;
    vk::Buffer buffer;
    uint32_t size;
    uint64_t buffer_address;
    uint32_t gpu_offset = 0;
    uint64_t last_gpu_use = 0;
};

enum struct BufferType {
    Storage,
    Vertex,
    Index16,
    Index32
};

struct TrappedBuffer {
    uint32_t size = 0;
    // used by the index buffer to keep the max index
    uint32_t extra = ~0u;
    // no need for it to be atomic
    bool dirty = false;
};

// structure to track which buffer were trapped and if they have been modified
// this is used for: storage buffers, index buffers and vertex buffers
struct BufferTrapping {
    std::map<Address, TrappedBuffer> trapped_buffers;
    // Used when no buffer trapping is applied
    TrappedBuffer temp_buffer;

    VKState &state;

    BufferTrapping(VKState &state);
    TrappedBuffer *access_buffer(Address addr, uint32_t size, MemState &mem, bool always_trap = false, bool cover_everything = false);
    TrappedBuffer *copy_untrapped(Address addr, uint32_t size, MemState &mem);
    void remove_range(Address start, Address end);
};

// Use vulkan queries to implement visibility buffer
struct VisibilityBuffer {
    Address address;
    vk::Buffer gpu_buffer;
    uint64_t buffer_offset;
    uint32_t size;
    vk::QueryPool query_pool;
    std::vector<bool> queries_used; // the queries that were used in the current scene
};

struct FenceWaitRequest {
    vk::Fence fence;
    uint64_t serial = 0;
};

// request to trigger a notification after the previous fences have been waited for
struct NotificationRequest {
    SceGxmNotification notifications[2];
};

struct FrameDoneRequest {
    uint64_t frame_timestamp;
};

struct SyncSignalRequest {
    SceGxmSyncObject *sync;
    uint32_t timestamp;
};
struct ColorSurfaceCacheInfo;

struct PostSurfaceSyncRequest {
    // snapshots the surface when the write-back is queued since the surface can be destroyed before it runs
    explicit PostSurfaceSyncRequest(ColorSurfaceCacheInfo &surface);

    ColorSurfaceCacheInfo *cache_info;
    uint32_t generation;
    // the part of the surface the copy wrote
    int32_t x0;
    int32_t y0;
    uint32_t width;
    uint32_t height;
};

using CallbackRequestFunction = std::function<void()>;
struct CallbackRequest {
    // use a pointer so the size is similar to other elements of WaitThreadRequest
    // and not to have to mess with move semantics
    CallbackRequestFunction *callback;
    // when true, the wait thread drains all pending GPU fences before firing the callback
    bool wait_for_gpu = false;
};

// only used with the DoubleBuffer Method
// copy the range [location, location+size] from the GPU buffer to the CPU buffer
struct BufferSyncRequest {
    Address location;
    uint32_t size;
    uint32_t row_stride = 0;
    uint32_t row_bytes = 0;
    uint32_t row_count = 0;
    // the same bytes are in this surface's cached_copy (null: only in the GPU buffer)
    const ColorSurfaceCacheInfo *cached_in = nullptr;
    uint32_t generation = 0;
    uint32_t cached_offset = 0;
};

// A parallel thread is handling these request and telling other waiting threads
// when they are done
// only used if memory mapping is enabled
typedef std::variant<
    FenceWaitRequest,
    NotificationRequest,
    FrameDoneRequest,
    BufferSyncRequest,
    PostSurfaceSyncRequest,
    SyncSignalRequest,
    CallbackRequest>
    WaitThreadRequest;

enum MacrotileFallback : int {
    MACROTILE_FALLBACK_SPLIT,
    MACROTILE_FALLBACK_OPCODE,
    MACROTILE_FALLBACK_VISIBILITY,
    MACROTILE_FALLBACK_STALE,
    MACROTILE_FALLBACK_QUERY,
    MACROTILE_FALLBACK_MSAA,
    MACROTILE_FALLBACK_DOWNSCALE,
    MACROTILE_FALLBACK_GRID,
    MACROTILE_FALLBACK_NO_COLOR,
    MACROTILE_FALLBACK_COUNT
};

struct VKContext : public renderer::Context {
    // GXM Context Info
    VKState &state;

    MemState &mem;

    uint64_t scene_timestamp = 1;
    std::vector<vk::CommandBuffer> cmdbuffers_to_submit = {};

    bool scene_wrote_depth = false;
    bool scene_has_drawn = false;
    bool gxmscene_viewport_logged = false;
    float surface_downscale = 1.0f;
    bool scene_macroblock_flushed = false;

    uint32_t current_fb_width = 0;
    uint32_t current_fb_height = 0;

    vk::ImageView current_color_raw_view = nullptr;
    vkutil::Image *current_color_raw_image = nullptr;

    vkutil::HostRingBuffer vertex_stream_ring_buffer;
    vkutil::HostRingBuffer index_stream_ring_buffer;
    vkutil::HostRingBuffer vertex_uniform_stream_ring_buffer;
    vkutil::HostRingBuffer fragment_uniform_stream_ring_buffer;
    vkutil::HostRingBuffer vertex_info_uniform_buffer;
    vkutil::HostRingBuffer fragment_info_uniform_buffer;

    vk::DescriptorImageInfo vertex_textures[SCE_GXM_MAX_TEXTURE_UNITS] = {};
    vk::DescriptorImageInfo fragment_textures[SCE_GXM_MAX_TEXTURE_UNITS] = {};

    bool vertex_uniform_storage_allocated = false;
    bool fragment_uniform_storage_allocated = false;

    vk::Buffer vertex_stream_buffers[SCE_GXM_MAX_VERTEX_STREAMS];
    vk::DeviceSize vertex_stream_offsets[SCE_GXM_MAX_VERTEX_STREAMS] = {};

    struct VertexRingMark {
        uint64_t end;
        vk::Fence fence;
        uint64_t frame;
    };
    std::deque<VertexRingMark> vertex_ring_marks;
    uint64_t vertex_ring_free = 0;
    std::vector<vkutil::Buffer> vertex_ring_retired;

    shader::RenderVertUniformBlock prev_vert_ublock;
    shader::RenderFragUniformBlock prev_frag_ublock;

    shader::RenderVertUniformBlockExtended curr_vert_ublock;
    shader::RenderFragUniformBlockExtended curr_frag_ublock;
    std::array<Address, SCE_GXM_REAL_MAX_UNIFORM_BUFFER> frag_buffer_addresses{};

    // scratch memory to contain the constructed render info uniform before copying it
    uint8_t shader_info_temp[std::max(shader::RenderVertUniformBlockExtended::get_max_size(), shader::RenderFragUniformBlockExtended::get_max_size())];

    // used to implement the Visibility Buffer
    std::map<Address, VisibilityBuffer> visibility_buffers;
    VisibilityBuffer *current_visibility_buffer = nullptr;
    int visibility_max_used_idx = -1;
    bool is_in_query = false;
    int current_query_idx = -1;
    bool is_query_op_increment = false;

    // descriptor pool for dynamic uniforms (allocated once for the whole game)
    vk::DescriptorPool global_descriptor_pool;
    // we will use this descriptor set for all the draws
    vk::DescriptorSet global_set;
    // descriptor set when using 0 textures
    vk::DescriptorSet empty_set;

    // descriptor set used to store the mask and the color attachment
    vk::DescriptorSet rendertarget_set;

    uint16_t last_vert_texture_count = ~0;
    vk::DescriptorSet last_vert_texture_descriptor;
    uint16_t last_frag_texture_count = ~0;
    vk::DescriptorSet last_frag_texture_descriptor;

    VKRenderTarget *render_target = nullptr;
    vk::Viewport viewport;
    vk::Rect2D scissor;
    SceGxmPrimitiveType last_primitive;

    vk::RenderPass current_render_pass;
    vk::RenderPass current_shader_interlock_pass = nullptr;
    vk::Pipeline current_pipeline;

    vk::Framebuffer current_framebuffer;
    vk::Framebuffer current_shader_interlock_framebuffer = nullptr;
    // we need the format or image for some cases
    vkutil::Image *current_color_base_image;
    vk::Format current_color_format;
    vk::ImageView current_color_view;
    vk::ImageView current_color_storage_view;
    vk::ImageView current_ds_view;
    vkutil::Image *current_ds_image = nullptr;

    vkutil::Buffer depth_mirror;
    bool depth_mirror_stale = true;

    bool is_recording = false;
    bool in_renderpass = false;
    bool refresh_pipeline = false;
    bool pipeline_stops_lrz_write = false;
    bool stencil_compare_mask_zeroed = false;
    struct DynamicDepthStencil {
        uint32_t cull_mode = 0;
        uint32_t depth_write = 0;
        uint32_t depth_compare = 0;
        std::array<uint32_t, 8> stencil_ops{};
        bool operator==(const DynamicDepthStencil &) const = default;
    };
    DynamicDepthStencil dynamic_depth_stencil;
    bool dynamic_depth_stencil_set = false;
    bool is_first_scene_draw = false;
    uint32_t vertex_store_draws = 0;
    uint64_t pass_vertices = 0;
    bool pass_has_fetch = false;
    vk::Pipeline vertex_store_pipeline;
    // pipeline of the previous draw kept across render passes
    vk::Pipeline last_draw_pipeline = nullptr;
    // command buffer used to record the current scene
    vk::CommandBuffer render_cmd{};
    // command buffer used for commands that need to be executed before render_cmd (mostly because they can't be done during a render pass)
    vk::CommandBuffer prerender_cmd{};
    // next fence to be used to wait for the current scene
    vk::Fence next_fence{};
    VKRenderTarget *cmd_target = nullptr;

    // used for macroblock sync emulation
    uint16_t last_macroblock_x = ~0;
    uint16_t last_macroblock_y = ~0;
    // special case where we can't determine the current macroblock
    bool ignore_macroblock = false;
    struct TextureUnitRange {
        uint32_t begin = 0;
        uint32_t end = 0;
    };
    std::array<TextureUnitRange, 32> texture_unit_ranges{};

    struct MacrotileReplay {
        bool active = false;
        uint16_t grid_x = 0;
        uint16_t grid_y = 0;
        uint16_t pass_x = 0;
        uint16_t pass_y = 0;
        uint32_t pass_index = 0;
        GxmRecordState record;
        shader::Hints hints;
        vk::Viewport viewport;
        vk::Rect2D scissor;
        shader::RenderVertUniformBlockExtended vert_ublock;
        shader::RenderFragUniformBlockExtended frag_ublock;
        std::array<vk::DescriptorImageInfo, SCE_GXM_MAX_TEXTURE_UNITS> vertex_textures{};
        std::array<vk::DescriptorImageInfo, SCE_GXM_MAX_TEXTURE_UNITS> fragment_textures{};
        std::array<TextureUnitRange, 32> texture_unit_ranges{};
        vk::RenderPass render_pass;
        bool vertex_uniform_storage_allocated = false;
        bool fragment_uniform_storage_allocated = false;
        vkutil::Image pre_scene;
        vkutil::Image pre_scene_raw;
        bool pre_scene_valid = false;
        bool pre_scene_raw_valid = false;
        vk::ImageView pre_scene_alt_view = nullptr;
        vk::Format pre_scene_alt_format = vk::Format::eUndefined;
        vk::ComponentMapping pre_scene_alt_mapping{};
        // VKSurfaceCache::block_clock when the replay began and when each block was last drawn into
        uint64_t begin_clock = 0;
        std::array<uint64_t, 16> block_drawn{};
    };
    MacrotileReplay macrotile_replay;

    uint64_t recording_serial = 0;

    // used to clamp perform_surface_sync for macrotile targets so that only the rendered macroblocks are written back to guest memory
    int32_t rendered_rect_x0 = INT32_MAX;
    int32_t rendered_rect_y0 = INT32_MAX;
    int32_t rendered_rect_x1 = 0;
    int32_t rendered_rect_y1 = 0;

    // union of scissor x viewport of every draw in the scene (scaled coords): the only region the GPU can have written
    int32_t draw_rect_x0 = INT32_MAX;
    int32_t draw_rect_y0 = INT32_MAX;
    int32_t draw_rect_x1 = 0;
    int32_t draw_rect_y1 = 0;
    // viewport of the last draw (scaled), empty if it does not start at the origin
    vk::Extent2D last_viewport;
    // the one most draws of the scene use
    vk::Extent2D main_viewport;
    int32_t main_viewport_lead = 0;

    // image lines an upscaled viewport starting inside the first native pixel leaves unrasterized
    uint32_t half_pixel_fill_cols = 0;
    uint32_t half_pixel_fill_rows = 0;
    int32_t half_pixel_col_y0 = INT32_MAX;
    int32_t half_pixel_col_y1 = 0;
    int32_t half_pixel_row_x0 = INT32_MAX;
    int32_t half_pixel_row_x1 = 0;

    // used if necessary to restart easily the render pass
    vk::RenderPassBeginInfo curr_renderpass_info;
    // only useful if shader interlock is enabled, to know if we need to transition
    bool last_draw_was_framebuffer_fetch;
    bool last_draw_fetched_without_lock = false;

    explicit VKContext(VKState &state, MemState &mem);
    // TODO: properly destroy the context
    ~VKContext() override;

    void start_recording(bool first_in_scene = false);
    void start_render_pass(bool create_descriptor_set = true);
    void stop_render_pass();
    void write_rendertarget_set();
    void resize_depth_mirror(vk::DeviceSize size);
    void refresh_depth_mirror();
    void stop_recording(const SceGxmNotification &notif1, const SceGxmNotification &notif2, bool submit = true);

    // check (when the render target has macroblock set) if we are drawing to another block
    void check_for_macroblock_change(bool is_draw, bool draw_reads_target = true);
    // whether a texture unit the current programs use overlaps the render target's colour or depth memory
    void find_render_target_reads(bool &reads_color, bool &reads_depth) const;
    // whether a draw that reads its render target needs the recording restarted first
    bool read_needs_restart(bool reads_color, bool reads_depth) const;

    int macrotile_replay_check(uint16_t &grid_x, uint16_t &grid_y) const;
    void macrotile_replay_begin(uint16_t grid_x, uint16_t grid_y);
    void macrotile_replay_pass(uint32_t pass);
    void macrotile_replay_pass_end();
    void macrotile_replay_end();
    bool macrotile_replay_reads_pre_scene(uint32_t x, uint32_t y, uint32_t width, uint32_t height);
    vk::ImageView macrotile_pre_scene_view(vk::Format format, const vk::ComponentMapping &mapping);

    // waits for the GPU until size bytes can be copied without overwriting what a submission still reads
    void vertex_ring_make_room(uint32_t size);

    void note_half_pixel_origin(int32_t x0, int32_t y0, int32_t x1, int32_t y1);
    void fill_half_pixel_strips();
};

struct VKRenderTarget : public renderer::RenderTarget {
    vk::Device device;
    uint16_t width;
    uint16_t height;
    uint16_t base_width;
    uint16_t base_height;
    vkutil::Image color;
    vkutil::Image depthstencil;

    uint64_t last_used_frame = 0;

    // sync objects
    std::vector<vk::Fence> fences;
    // the current fence we're at
    int fence_idx = 0;

    std::array<std::vector<vk::CommandBuffer>, MAX_FRAMES_RENDERING> cmd_buffers;
    // command buffers used for the pre-render, can be reset
    std::array<std::vector<vk::CommandBuffer>, MAX_FRAMES_RENDERING> pre_cmd_buffers;
    // the command buffer index we're at in a frame
    int cmd_buffer_idx = 0;

    VKRenderTarget(VKState &state, const SceGxmRenderTargetParams &params);
    ~VKRenderTarget() override;
};

struct VKFragmentProgram : public renderer::FragmentProgram {
    vk::PipelineColorBlendAttachmentState blending;
    uint64_t blending_hash;
    bool depth_mirror = false;
    bool fetches_without_lock = false;
};
} // namespace renderer::vulkan
