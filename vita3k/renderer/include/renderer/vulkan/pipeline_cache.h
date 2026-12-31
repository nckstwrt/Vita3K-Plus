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

#include <blockingconcurrentqueue.h>
#include <util/containers.h>
#include <vkutil/vkutil.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SceGxmProgram;
struct SceGxmFragmentProgram;
struct SceGxmVertexProgram;
struct SceGxmColorSurface;
enum SceGxmPrimitiveType : uint32_t;
enum SceGxmTextureFormat : uint32_t;
enum SceGxmColorFormat : uint32_t;
struct MemState;

using Sha256Hash = std::array<uint8_t, 32>;

namespace shader {
struct Hints;
}

namespace renderer {

struct GxmRecordState;
struct ProgramBinding;

namespace vulkan {
struct VKState;
struct VKContext;
struct CompileRequest;
struct PipelineParts;
class RegisteredPairs;
class PreparedShaders;

using PipelineCompileQueue = moodycamel::BlockingConcurrentQueue<CompileRequest *>;

struct VertexStreamLayout {
    static constexpr uint32_t MAX_ATTRIBUTES = 32;
    struct Copy {
        uint32_t src;
        uint32_t dst;
        uint32_t size;
    };
    bool repack = false;
    uint32_t stride = 0;
    uint32_t record_size = 0;
    std::array<uint32_t, MAX_ATTRIBUTES> offsets{};
    std::array<Copy, MAX_ATTRIBUTES> copies{};
    uint32_t copy_count = 0;
};

class PipelineCache {
    friend struct VKState;

private:
    VKState &state;

    // are we performing pipeline compilation on a parallel thread?
    bool use_async_compilation = false;
    // how many threads are used in case async compilation is enabled
    int nb_worker_threads = 0;

    // does the GPU support vertex attributes with 3 components (like R16G16B16_UNORM), some (like AMD GPUs) don't
    // this is needed when creating the input state
    std::set<vk::Format> unsupported_rgb_vertex_attribute_formats{};
    // does the GPU support SCALED vertex attribute formats (like R8G8_USCALED), some Android GPUs don't
    // we need this information both while creating the pipeline and generating the shader
    bool support_scaled_vertex_attribute;
    // does the GPU support rasterized color attachment (i.e coherent texture fetch)
    // this is needed to properly emulate frag color access in a way similar to opengl framebuffer fetch
    bool support_coherent_framebuffer_fetch;

    // how much time should we wait after the last shader compilation
    // to update the disk-saved shader cache (in seconds)
    static constexpr int pipeline_cache_save_delay = 15;

    vk::PipelineCache pipeline_cache;
    vk::ShaderModule vertex_store_fragment_module;

    // first index: 0 if color is backed by memory, 1 otherwise
    // second index: 1 if the depth aspect is loaded at scene start, 0 if cleared
    // third index: 1 if the stencil aspect is loaded at scene start, 0 if cleared
    // fourth index: 1 if depth-stencil is force stored, 0 otherwise
    std::map<vk::Format, vk::RenderPass> render_passes[2][2][2][2];
    // variants carrying the raw u16 attachment
    std::map<vk::Format, vk::RenderPass> render_passes_with_raw[2][2][2];
    // render passes used along shader interlock
    std::map<vk::Format, vk::RenderPass> shader_interlock_pass;
    // the warm threads also retrieve render passes, for the scene of a first draw
    std::mutex render_pass_mutex;

    // only used when accessing the shaders map
    std::mutex shaders_mutex;
    // because of multithreading, we want the pointers to remain stable
    unordered_map_stable<Sha256Hash, vk::ShaderModule> shaders;
    unordered_map_stable<uint64_t, vk::Pipeline> pipelines;
    std::unordered_set<uint64_t> raw_pipeline_keys_seen;

    // the driver can hand over a pipeline from its cache without compiling it (VK_EXT_pipeline_creation_cache_control)
    bool support_cache_only_creation = false;

    // graphics pipeline libraries (VK_EXT_graphics_pipeline_library)
    bool use_pipeline_libraries = false;
    enum LibraryPart : uint32_t {
        LIBRARY_VERTEX_INPUT,
        LIBRARY_PRE_RASTERIZATION,
        LIBRARY_FRAGMENT_SHADER,
        LIBRARY_FRAGMENT_OUTPUT,
        LIBRARY_PART_COUNT
    };
    std::mutex library_mutex;
    std::condition_variable library_built;
    std::array<unordered_map_stable<uint64_t, vk::Pipeline>, LIBRARY_PART_COUNT> libraries;
    std::array<vk::PipelineLayout, 17> vertex_library_layouts{};
    std::array<vk::PipelineLayout, 17> fragment_library_layouts{};
    std::mutex render_pass_class_mutex;
    std::map<uint64_t, uint64_t> render_pass_classes;
    struct OptimizeRequest {
        uint64_t key;
        vk::Pipeline fast;
        std::array<vk::Pipeline, LIBRARY_PART_COUNT> parts;
        vk::PipelineLayout layout;
        vk::RenderPass render_pass;
        std::array<vk::DynamicState, 11> dynamic_states;
        uint32_t dynamic_state_count;
        Sha256Hash vertex_hash;
        Sha256Hash fragment_hash;
    };
    moodycamel::BlockingConcurrentQueue<OptimizeRequest *> optimize_queue;
    std::thread optimize_thread;
    std::atomic<bool> optimize_stopping{ false };
    struct OptimizedPipeline {
        uint64_t key = 0;
        vk::Pipeline fast;
        vk::Pipeline optimized;
    };
    moodycamel::ConcurrentQueue<OptimizedPipeline> optimized_ready;
    std::vector<vk::Pipeline> retired_pipelines;

    vk::Pipeline link_pipeline(uint64_t key, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem);
    bool library_parts_ready(SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem);
    std::array<uint64_t, LIBRARY_PART_COUNT> library_part_keys(const PipelineParts &parts, uint64_t pass_class);
    bool build_library_parts(PipelineParts &parts, std::array<vk::Pipeline, LIBRARY_PART_COUNT> &part_pipelines, MemState &mem, bool from_warm, bool vertex_only, bool urgent = false);
    vk::Pipeline library_part(LibraryPart part, uint64_t key, PipelineParts &parts, MemState &mem);
    bool library_present(LibraryPart part, uint64_t key);
    int library_state(LibraryPart part, uint64_t key);
    uint64_t fragment_key_of(const PipelineParts &parts, uint64_t pass_class);
    vk::Pipeline create_library_part(LibraryPart part, PipelineParts &parts, MemState &mem);
    uint64_t render_pass_class(vk::RenderPass render_pass);
    void optimize_thread_main();
    void stop_optimize_thread();
    void apply_optimized_pipelines();
    std::atomic<int64_t> last_new_pipeline_ms{ 0 };

    // background compiles of the vertex/fragment pairs a game creates, so the driver cache already holds their
    // shaders when the first draw needs a pipeline.
    struct WarmRequest;
    moodycamel::ConcurrentQueue<WarmRequest *> warm_first_draws;
    moodycamel::ConcurrentQueue<WarmRequest *> warm_created;
    moodycamel::ConcurrentQueue<WarmRequest *> warm_versions;
    moodycamel::BlockingConcurrentQueue<uint8_t> warm_signal;
    // without pipeline libraries the first draws have threads of their own
    moodycamel::BlockingConcurrentQueue<uint8_t> first_draw_signal;
    void queue_warm(moodycamel::ConcurrentQueue<WarmRequest *> &queue, WarmRequest *request);
    std::vector<std::thread> warm_threads;
    std::atomic<bool> warm_enabled{ false };
    std::atomic<bool> warm_stopping{ false };
    std::mutex warm_mutex;
    std::unordered_set<uint64_t> warm_pairs_requested;
    // pairs a draw created a pipeline for before their warm compile started
    std::unordered_set<uint64_t> pairs_drawn;
    // pairs a first draw queued a request for
    std::unordered_set<uint64_t> first_draw_pairs;
    vk::RenderPass warm_render_pass;
    vk::RenderPass warm_interlock_render_pass;

    // the draw state that changes what the driver compiles for a shader pair: the surface format, the raw F16
    // attachment, surface casts and the near plane test. The warm threads use the states draws use most, learned while the game runs.
    struct WarmState {
        uint32_t color_format = 0;
        bool raw = false;
        bool casts = false;
        bool near_clip_test = true;
        bool gamma = false; // without pipeline libraries
        vk::RenderPass render_pass;
        vk::RenderPass interlock_render_pass;
        uint64_t key() const {
            return (static_cast<uint64_t>(color_format) << 4) | (gamma ? 8 : 0) | (near_clip_test ? 4 : 0) | (raw ? 2 : 0) | (casts ? 1 : 0);
        }
    };
    // every pipeline the render thread creates counts its draw state (render thread only)
    std::map<uint64_t, std::pair<WarmState, uint32_t>> draw_states;
    uint32_t draw_states_total = 0;
    // the states the warm threads use, guarded by warm_mutex
    std::vector<WarmState> warm_states;
    std::map<uint64_t, std::pair<std::vector<uint8_t>, uint32_t>> draw_record_counts;
    uint32_t warm_record_count = 0;
    std::vector<uint8_t> warm_record;
    void note_draw_record(const GxmRecordState &record);
    void note_draw_state(const WarmState &draw_state);
    WarmState first_draw_state(const WarmRequest &request);
    void warm_thread(MemState &mem, bool first_draws);
    void warm_pair(const WarmRequest &request, MemState &mem);
    void stop_warm_threads();

    // what a pipeline is built with in place of the cached shaders and the driver cache of the game
    struct BuildWith {
        vk::ShaderModule vertex;
        vk::ShaderModule fragment;
        vk::PipelineCache cache;
        bool translate; // a cache-only request translates the shaders that are not ready
    };
    enum class Ahead {
        BUILT,
        KNOWN, // from an earlier session
        NOT_BUILT,
    };

    // without pipeline libraries the warm threads build whole pipelines: those in progress and the thread at work, guarded by warm_mutex
    std::unordered_map<uint64_t, int> builds_ahead;
    std::unordered_set<uint64_t> built_ahead;
    std::condition_variable build_ahead_done;
    Ahead build_ahead(const WarmRequest &request, MemState &mem);
    void wait_for_build_ahead(const std::array<uint64_t, 2> &keys, bool draw);

    // without pipeline libraries the shader pairs a game registers while it loads a level are built then, long before it draws them,
    // each into a driver cache of its own that is kept in a file
    struct Registration {
        int thread;
        uint32_t address;
        std::vector<uint8_t> gxp; // empty when the game unregisters it
    };
    std::atomic<bool> build_registered{ false };
    std::unique_ptr<RegisteredPairs> registered_pairs;
    std::unique_ptr<PreparedShaders> prepared;
    std::vector<std::thread> registered_threads;
    int registered_threads_for_draws = 1;
    int normal_nice = 0; // of the thread that draws
    std::atomic<int> free_first_draw_threads{ 0 };
    std::mutex registration_mutex;
    std::condition_variable registered_work;
    std::vector<Registration> registrations;
    int64_t last_registration_ms = 0;
    uint32_t registered_changes = 0;
    bool registered_stopping = false;
    std::mutex intake_mutex;
    struct RegisteredProgram {
        std::shared_ptr<const std::vector<uint8_t>> gxp;
        Sha256Hash hash;
    };
    std::unordered_map<uint32_t, Sha256Hash> registered_hashes;
    std::unordered_map<int, RegisteredProgram> last_vertex_programs;
    std::atomic<uint32_t> registered_reused{ 0 };
    std::atomic<uint32_t> registered_compiled_again{ 0 };
    void registered_thread(MemState &mem, int index);
    void stop_registered_threads();
    void wake_registered_threads();
    bool first_draws_queued() const { return warm_first_draws.size_approx() > static_cast<size_t>(std::max(free_first_draw_threads.load(), 0)); }
    void take_registrations();
    // a loading screen uses few pipelines
    std::atomic<uint32_t> pipelines_in_picture{ 0 };
    std::atomic<int64_t> last_picture_ms{ 0 };
    uint64_t counted_frame = 0;
    uint32_t counted_pipelines = 0;
    bool in_play() const;
    bool build_pair(const WarmRequest &request, PipelineParts &parts, vk::RenderPass render_pass, const GxmRecordState &record, bool has_color_surface_data, uint64_t pair_state, uint64_t signature, MemState &mem);
    vk::Pipeline build_from_registration(uint64_t pair_state, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool translate, vk::ShaderModule fragment = {});
    bool vertex_ignores_draw(const ProgramBinding &vertex) const;
    std::vector<uint32_t> translated_code(const ProgramBinding &binding, const Sha256Hash &base_hash, const Sha256Hash &shader_key, uint64_t signature, const shader::Hints &hints);
    vk::ShaderModule prepared_module(const Sha256Hash &shader_key, uint64_t signature);

    bool codegen_ignores_draw_hints(const SceGxmProgram &program, bool is_vertex, const shader::Hints &hints);
    bool shader_available(const SceGxmProgram &program, const Sha256Hash &base_hash, bool is_vertex, const shader::Hints &hints);

    struct FormatVersions {
        int32_t units = -1;
        bool analysing = false;
        std::set<uint64_t> queued_states;
        std::map<uint64_t, vk::ShaderModule> modules;
    };
    std::mutex versions_mutex;
    std::condition_variable versions_analysed;
    std::map<Sha256Hash, FormatVersions> format_versions;
    std::array<std::array<std::atomic<uint32_t>, 2>, 16> unit_class_counts{};
    std::set<Sha256Hash> format_independent;
    std::array<SceGxmTextureFormat, 16> likely_formats() const;
    void learn_unit_formats(const ProgramBinding &fragment, const shader::Hints &hints);
    bool fragment_codegen_independent(const SceGxmProgram &program, const Sha256Hash &base_hash, const shader::Hints &hints);
    void queue_format_analysis(const WarmRequest &request, const PipelineParts &parts, const WarmState &warm_state);
    void analyse_format_versions(const WarmRequest &request, MemState &mem);
    void build_format_version(const WarmRequest &request, MemState &mem);
    void write_adopted_shader(const WarmRequest &request);
    bool warm_parts(PipelineParts &parts, const WarmRequest &request, const SceGxmTextureFormat *formats, MemState &mem);
    int32_t format_units(const ProgramBinding &fragment, const Sha256Hash &shader_key, const shader::Hints &hints);
    vk::ShaderModule version_module(const ProgramBinding &fragment, const Sha256Hash &shader_key, uint64_t signature, const shader::Hints &hints);
    void build_version_part(const ProgramBinding &fragment, PipelineParts &parts, uint64_t signature, MemState &mem);
    void adopt_format_version(PipelineParts &parts, uint64_t pass_class, uint64_t real_key, MemState &mem, bool wait);
    bool adopt_version_code(const Sha256Hash &shader_key, uint64_t signature, const PipelineParts &parts, bool is_vertex = false);

    // the periodic save runs on its own thread
    std::thread save_thread;
    std::atomic<bool> save_running{ false };
    void write_pipeline_cache(const std::vector<uint64_t> &keys);
    void wait_for_background_save();

    // --- diagnostics -------------------------------------------------------------------------
    // Everything below only exists so that a single run produces enough information to explain a
    // pipeline creation failure without having to rebuild and ask for another log.

    // human readable description of every render pass we have created, keyed by the handle, so a
    // failing pipeline can report the exact subpass it was being created against
    std::map<uint64_t, std::string> render_pass_descriptions;
    std::mutex diagnostics_mutex;
    std::atomic<uint32_t> pipelines_created{ 0 };
    std::atomic<uint32_t> pipelines_failed{ 0 };
    // the full state dump and the knockout bisect are expensive, only do them for the first few
    std::atomic<uint32_t> failures_dumped{ 0 };
    static constexpr uint32_t max_failures_dumped = 3;

    // reads the module back off disk and summarises it; only called when a pipeline is refused, so
    // that shader creation itself carries no diagnostic cost
    std::string describe_shader(const Sha256Hash &hash);
    // retries the failing pipeline with one piece of state neutralised at a time and logs which
    // variant the driver accepts. This is what turns "ErrorOutOfHostMemory" into an actual answer.
    void bisect_pipeline_failure(const vk::GraphicsPipelineCreateInfo &failing_info);

    // ready_only: return an empty stage instead of loading or translating a shader that has no module yet
    vk::PipelineShaderStageCreateInfo retrieve_shader(const SceGxmProgram *program, const Sha256Hash &hash, bool is_vertex, bool maskupdate, MemState &mem, const shader::Hints &hints, bool is_srgb = false, bool has_casts = false, bool ready_only = false);
    vk::PipelineVertexInputStateCreateInfo get_vertex_input_state(const ProgramBinding &vertex_program);

    // queue containing request sent by the main thread to the compile threads
    PipelineCompileQueue pipeline_compile_queue;
    moodycamel::ProducerToken pipeline_compile_queue_token;
    std::vector<std::thread> worker_threads;
    std::atomic<bool> drain_compile_workers{ false };
    void stop_compile_workers(bool drain);

    // each pipeline compiler thread uses this function as its entrypoint
    void compiler_thread(MemState &mem);
    void compile_queued(CompileRequest *request, MemState &mem);

    // fills everything a pipeline is created from false when a cache-only request finds a shader not translated yet
    bool build_pipeline_parts(PipelineParts &parts, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool cache_only, bool retrieve_modules, const BuildWith &with = {});
    // cache_only: return the pipeline only if the driver has it cached
    vk::Pipeline compile_pipeline(SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool cache_only = false, const BuildWith &with = {});

public:
    size_t pipeline_key_count() const { return pipelines.size(); }

    // if not 0, next time the pipeline cache should be saved (in seconds since epoch)
    uint64_t next_pipeline_cache_save = std::numeric_limits<uint64_t>::max();

    // modified by the surface cache, estimates if it is safe to use async pipeline compilation
    // (i.e that it does not causes permanent graphical issues)
    bool can_use_deferred_compilation;

    vk::DescriptorSetLayout uniforms_layout;
    // used for the mask, color attachment
    vk::DescriptorSetLayout attachments_layout;
    std::array<vk::DescriptorSetLayout, 17> vertex_textures_layout;
    std::array<vk::DescriptorSetLayout, 17> fragment_textures_layout;

    // there are at most 16 different textures in the fragment shader, and 16 in the vertex shader
    // first index is vertex, second is fragment
    vk::PipelineLayout pipeline_layouts[17][17] = {};

    PipelineCache(VKState &state);
    ~PipelineCache();
    void init(bool support_rasterized_order_access);
    void cleanup();

    void read_pipeline_cache();
    void save_pipeline_cache();
    // the periodic save written by a background thread
    void save_pipeline_cache_async();
    // queue a background compile of a vertex/fragment pair the game has just created
    void warm_program_pair(const std::shared_ptr<ProgramBinding> &vertex, const std::shared_ptr<ProgramBinding> &fragment);
    // when the game has just issued the first draw of a vertex/fragment program pair
    void prefetch_first_draw(const std::shared_ptr<ProgramBinding> &vertex, const std::shared_ptr<ProgramBinding> &fragment, const SceGxmTextureFormat *fragment_formats, const SceGxmColorSurface *color_surface, const GxmRecordState &draw);
    // program: null when the game unregisters it
    void program_registered(int thread, uint32_t address, const SceGxmProgram *program);
    void color_surface_created(SceGxmColorFormat format, uint32_t width, uint32_t height);

    vk::RenderPass retrieve_render_pass(vk::Format format, bool depth_load, bool stencil_load, bool force_store, bool is_color_transient, bool no_color = false, bool has_raw_attachment = false);
    vk::Pipeline retrieve_pipeline(VKContext &context, SceGxmPrimitiveType &type, bool consider_for_async, MemState &mem, bool vertex_store_pass = false);

    vk::ShaderModule precompile_shader(const Sha256Hash &hash, bool search_first = true);

    // true when an attribute offset is past maxVertexInputAttributeOffset
    bool needs_attribute_bindings(const ProgramBinding &vertex_program) const;
    // the binding stride and attribute offsets of a stream, repacked when an attribute address would not be a multiple of its component size
    VertexStreamLayout vertex_stream_layout(const ProgramBinding &vertex_program, uint32_t stream_index) const;

    void set_async_compilation(bool enable);
};
} // namespace vulkan
} // namespace renderer
