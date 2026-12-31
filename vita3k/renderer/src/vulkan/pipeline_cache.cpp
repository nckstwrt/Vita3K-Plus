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

#include <renderer/vulkan/pipeline_cache.h>

#include <renderer/vulkan/prepared_shaders.h>
#include <renderer/vulkan/registered_pairs.h>

#include <renderer/functions.h>
#include <renderer/vulkan/functions.h>
#include <renderer/vulkan/gxm_to_vulkan.h>
#include <renderer/vulkan/state.h>
#include <renderer/vulkan/types.h>

#include <gxm/functions.h>
#include <gxm/types.h>
#include <renderer/shaders.h>
#include <shader/gxp_parser.h>
#include <shader/spirv_recompiler.h>

#include <util/fs.h>
#include <util/hash.h>
#include <util/log.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>

#include <SDL3/SDL_cpuinfo.h>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifndef _WIN32
#include <dlfcn.h>
#endif

// don't use the dispatch version, because we always hash a small amount
// with a known size
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace renderer::vulkan {

namespace {
int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t now_s() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

uint64_t warm_pair_key(const Sha256Hash &vertex, const Sha256Hash &fragment, SceGxmOutputRegisterFormat output_format) {
    std::array<uint8_t, 68> data;
    memcpy(data.data(), vertex.data(), 32);
    memcpy(data.data() + 32, fragment.data(), 32);
    const uint32_t format = static_cast<uint32_t>(output_format);
    memcpy(data.data() + 64, &format, sizeof(format));
    return XXH3_64bits(data.data(), data.size());
}

// signature: of the texture formats the fragment shader was translated for, 0 for the cached shader
uint64_t build_ahead_key(uint64_t pair, uint64_t draw_state, uint64_t signature) {
    const std::array<uint64_t, 3> parts{ pair, draw_state, signature };
    return XXH3_64bits(parts.data(), sizeof(parts));
}

#if defined(__linux__)
// a little core compiles a pipeline 2 to 5 times slower than a fast one
struct CompileCores {
    cpu_set_t fast;
    cpu_set_t all;
    bool enough_fast = false;

    CompileCores() {
        CPU_ZERO(&fast);
        CPU_ZERO(&all);
        std::vector<int> capacities(std::clamp<long>(sysconf(_SC_NPROCESSORS_CONF), 1, CPU_SETSIZE));
        for (size_t cpu = 0; cpu < capacities.size(); cpu++) {
            CPU_SET(cpu, &all);
            std::ifstream(fmt::format("/sys/devices/system/cpu/cpu{}/cpu_capacity", cpu)) >> capacities[cpu];
        }
        const int fastest = *std::max_element(capacities.begin(), capacities.end());
        for (size_t cpu = 0; cpu < capacities.size(); cpu++)
            if (capacities[cpu] * 2 > fastest)
                CPU_SET(cpu, &fast);
        enough_fast = CPU_COUNT(&fast) >= 4;
    }
};
#endif

int current_thread() {
#if defined(__linux__)
    return static_cast<int>(syscall(SYS_gettid));
#else
    return 0;
#endif
}

int current_nice() {
#if defined(__linux__)
    return getpriority(PRIO_PROCESS, 0);
#else
    return 0;
#endif
}

#if defined(__linux__)
const CompileCores &compile_cores() {
    static const CompileCores cores;
    return cores;
}
#endif

#if defined(__linux__)
void place_thread(int thread, int nice, bool fast_cores) {
    setpriority(PRIO_PROCESS, static_cast<id_t>(thread), nice);
    if (compile_cores().enough_fast)
        sched_setaffinity(thread, sizeof(cpu_set_t), fast_cores ? &compile_cores().fast : &compile_cores().all);
}

// The Mali driver does most of a compile in a thread of its own, which it starts with the first one.
// That thread follows the most urgent of the running compiles.
class DriverCompileThread {
public:
    void restart(int nice, bool is_mali) {
        std::lock_guard<std::mutex> guard(mutex);
        normal = { nice, false };
        placed.reset();
        running.clear();
        threads.clear();
        searches_left = is_mali ? 16 : 0;
    }
    void started(int thread, int nice, bool fast_cores) {
        std::lock_guard<std::mutex> guard(mutex);
        running[thread] = { nice, fast_cores };
        place();
    }
    void finished(int thread) {
        std::lock_guard<std::mutex> guard(mutex);
        running.erase(thread);
        if (searches_left > 0) {
            searches_left--;
            find();
        }
        place();
    }

private:
    struct Placement {
        int nice = 0;
        bool fast_cores = false;
        bool operator==(const Placement &) const = default;
    };

    void find() {
        boost::system::error_code error;
        std::set<int> found;
        for (fs::directory_iterator task("/proc/self/task", error), end; !error && task != end; task.increment(error)) {
            std::string name;
            if (fs::ifstream(task->path() / "comm") >> name && name == "mali-compiler")
                found.insert(std::stoi(task->path().filename().string()));
        }
        if (found != threads) {
            threads = std::move(found);
            placed.reset();
        }
    }
    void place() {
        Placement wanted = normal;
        if (!running.empty()) {
            wanted = running.begin()->second;
            for (const auto &[thread, placement] : running) {
                wanted.nice = std::min(wanted.nice, placement.nice);
                wanted.fast_cores |= placement.fast_cores;
            }
        }
        if (placed == wanted)
            return;
        placed = wanted;
        for (const int thread : threads)
            place_thread(thread, wanted.nice, wanted.fast_cores);
    }

    std::mutex mutex;
    std::unordered_map<int, Placement> running;
    std::set<int> threads;
    Placement normal;
    std::optional<Placement> placed;
    int searches_left = 0;
};
DriverCompileThread driver_compile_thread;
#endif

// driver_nice: for the part the driver does in its own thread
void set_compile_urgency([[maybe_unused]] int thread, [[maybe_unused]] int nice, [[maybe_unused]] bool urgent, [[maybe_unused]] int driver_nice) {
#if defined(__linux__)
    place_thread(thread, nice, urgent);
    driver_compile_thread.started(thread, driver_nice, urgent);
#endif
}

void compile_finished([[maybe_unused]] int thread) {
#if defined(__linux__)
    driver_compile_thread.finished(thread);
#endif
}

class OnFastCores {
public:
    explicit OnFastCores([[maybe_unused]] bool wanted) {
#if defined(__linux__)
        if (!wanted)
            return;
        thread = current_thread();
        driver_compile_thread.started(thread, current_nice(), true);
        moved = compile_cores().enough_fast && sched_getaffinity(0, sizeof(cpu_set_t), &before) == 0
            && sched_setaffinity(0, sizeof(cpu_set_t), &compile_cores().fast) == 0;
#endif
    }
    ~OnFastCores() {
#if defined(__linux__)
        if (moved)
            sched_setaffinity(0, sizeof(cpu_set_t), &before);
        if (thread)
            driver_compile_thread.finished(thread);
#endif
    }
    OnFastCores(const OnFastCores &) = delete;
    OnFastCores &operator=(const OnFastCores &) = delete;

private:
#if defined(__linux__)
    cpu_set_t before;
    bool moved = false;
    int thread = 0;
#endif
};

bool is_pipeline_handle(vk::Pipeline pipeline) {
    const uint64_t value = std::bit_cast<uint64_t>(pipeline);
    return value != 0 && value != ~0ULL && value != ~1ULL;
}

class PartKey {
public:
    template <typename T>
    PartKey &add(const T &value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto *bytes = reinterpret_cast<const uint8_t *>(&value);
        data.insert(data.end(), bytes, bytes + sizeof(T));
        return *this;
    }
    PartKey &add_bytes(const void *bytes, size_t size) {
        const auto *begin = static_cast<const uint8_t *>(bytes);
        data.insert(data.end(), begin, begin + size);
        return *this;
    }
    uint64_t hash() const {
        return XXH3_64bits(data.data(), data.size());
    }

private:
    std::vector<uint8_t> data;
};

const char *const part_names[] = { "vertex input", "vertex", "fragment", "colour output" };

uint32_t texture_class(SceGxmTextureFormat format) {
    const uint32_t x8u24 = gxm::get_base_format(format) == SCE_GXM_TEXTURE_BASE_FORMAT_X8U24 ? 1 : 0;
    return (x8u24 << 16) | (static_cast<uint32_t>(shader::get_texture_component_type(format)) << 8) | shader::get_texture_component_count(format);
}

const SceGxmTextureFormat four_channel_u8 = SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
const SceGxmTextureFormat one_channel_u8 = SCE_GXM_TEXTURE_FORMAT_U8_R;

uint64_t format_signature(uint32_t units, const SceGxmTextureFormat *formats) {
    uint64_t signature = 0x6A09E667F3BCC909ull;
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++) {
        if (!(units & (1u << unit)))
            continue;
        const uint64_t value = (static_cast<uint64_t>(unit) << 32) | texture_class(formats[unit]);
        signature = XXH3_64bits_withSeed(&value, sizeof(value), signature);
    }
    return signature | 1;
}

uint64_t full_signature(uint32_t textures_used, const SceGxmTextureFormat *formats) {
    return format_signature(textures_used, formats) ^ 0xF1257D8A3C4B9E06ull;
}
} // namespace

// Size of the record containing what is needed for the pipeline construction (what is after is dynamic state)
constexpr size_t record_pipeline_len = offsetof(GxmRecordState, vertex_streams);

static uint64_t hash_pipeline_record(const GxmRecordState &record) {
    alignas(8) uint8_t block[record_pipeline_len];
    memcpy(block, &record, record_pipeline_len);
    const auto zero = [&](const auto &field) {
        const size_t off = reinterpret_cast<const uint8_t *>(&field) - reinterpret_cast<const uint8_t *>(&record);
        memset(block + off, 0, sizeof(field));
    };
    zero(record.region_clip_mode);
    zero(record.back_polygon_mode);
    zero(record.back_depth_func);
    zero(record.back_depth_write_mode);
    zero(record.back_side_fragment_program_mode);
    if (record.two_sided != SCE_GXM_TWO_SIDED_ENABLED)
        zero(record.back_stencil_state_op);
    if (record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
        zero(record.fragment_program_hash);
    return XXH3_64bits(block, record_pipeline_len);
}

// structure containing everything needed to compile a pipeline
struct CompileRequest {
    // iterator to the pipeline location
    vk::Pipeline *pipeline;

    // this is everything we need to compile the shader on another thread (as the original data will change)
    SceGxmPrimitiveType type;
    vk::RenderPass render_pass;
    std::shared_ptr<ProgramBinding> vertex_program_binding;
    std::shared_ptr<ProgramBinding> fragment_program_binding;
    bool has_color_surface_data;
    shader::Hints hints;
    bool has_casts;
    bool link = false;
    uint64_t key = 0;
    std::array<uint64_t, 2> ahead_keys{};

    // the content of the record useful for the pipeline creation
    alignas(8) uint8_t record_data[record_pipeline_len];

    const GxmRecordState *get_record() {
        // note: this object is only half defined, but we are only looking at the part that's defined
        return reinterpret_cast<const GxmRecordState *>(record_data);
    }
};

// everything a pipeline is created from built once for a whole compile or shared by the parts of a linked pipeline
struct PipelineParts {
    const SceGxmProgram *vertex_gxp = nullptr;
    const SceGxmProgram *fragment_gxp = nullptr;
    Sha256Hash vertex_hash{};
    Sha256Hash fragment_hash{};
    shader::Hints hints;
    shader::Hints fragment_hints;
    bool maskupdate = false;
    bool is_gamma_corrected = false;
    bool has_casts = false;
    bool vertex_stores = false;
    bool use_shader_interlock = false;
    bool with_raw_attachment = false;
    bool is_fragment_disabled = false;

    std::vector<vk::VertexInputBindingDescription> bindings;
    std::vector<vk::VertexInputAttributeDescription> attributes;
    vk::PipelineVertexInputStateCreateInfo vertex_input;
    vk::PipelineInputAssemblyStateCreateInfo input_assembly;
    vk::PipelineViewportStateCreateInfo viewport;
    vk::PipelineRasterizationStateCreateInfo rasterizer;
    vk::PipelineMultisampleStateCreateInfo multisampling;
    vk::PipelineDepthStencilStateCreateInfo ds_info;
    std::array<vk::PipelineColorBlendAttachmentState, 2> blend_attachments;
    vk::PipelineColorBlendStateCreateInfo color_blending;
    std::array<vk::DynamicState, 11> dynamic_states;
    vk::PipelineDynamicStateCreateInfo dynamic_info;
    std::array<vk::PipelineShaderStageCreateInfo, 2> shader_stages;
    uint32_t shader_stage_count = 2;
    uint32_t fragment_textures_used = 0;
    uint64_t fragment_signature = 0;
    vk::ShaderModule fragment_module;
    const vk::SpecializationInfo *fragment_spec = nullptr;
    std::array<uint32_t, 4> mirror_spec_data{};
    vk::SpecializationInfo mirror_spec_info;
    uint32_t vertex_texture_count = 0;
    uint32_t fragment_texture_count = 0;
    vk::PipelineLayout layout;
    vk::RenderPass render_pass;

    PipelineParts() = default;
    PipelineParts(const PipelineParts &) = delete;
    PipelineParts &operator=(const PipelineParts &) = delete;
};

// a request for the warm threads
struct PipelineCache::WarmRequest {
    enum Kind : uint8_t {
        PAIR,
        FIRST_DRAW,
        ANALYSE,
        VERSION,
        REGISTERED,
        CACHE_FILE,
    };
    Kind kind = PAIR;
    std::shared_ptr<ProgramBinding> vertex;
    std::shared_ptr<ProgramBinding> fragment;
    uint64_t pair_key = 0;
    bool scene_known = false;
    uint32_t color_format = 0;
    bool color_gamma = false;
    bool color_data = false;
    bool near_clip_test = true;
    std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> formats{};
    WarmState warm_state{};
    Sha256Hash shader_key{};
    // CACHE_FILE: the program and the hints of the draw
    std::vector<uint8_t> gxp;
    Sha256Hash base_hash{};
    bool maskupdate = false;
    shader::Hints hints{};
    std::vector<SceGxmVertexAttribute> attributes;
};

namespace {
int64_t steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// what the driver took for the last pipeline this thread compiled
thread_local double compile_driver_ms = 0;
} // namespace

PipelineCache::PipelineCache(VKState &state)
    : state(state)
    , registered_pairs(std::make_unique<RegisteredPairs>())
    , prepared(std::make_unique<PreparedShaders>())
    , pipeline_compile_queue_token(pipeline_compile_queue) {
}

PipelineCache::~PipelineCache() = default;

void PipelineCache::init(bool support_rasterized_order_access) {
    vk::PipelineCacheCreateInfo pipeline_info{};
    pipeline_cache = state.device.createPipelineCache(pipeline_info);

    if (state.features.vertex_store_slots > 0) {
        const shader::usse::SpirvCode code = shader::generate_vertex_store_fragment_shader(state.features.vertex_store_slots);
        vertex_store_fragment_module = state.device.createShaderModule(vk::ShaderModuleCreateInfo{ .codeSize = code.size() * sizeof(uint32_t), .pCode = code.data() });
    }

    // the layout for uniforms buffer can be made here as it will always be the same
    {
        std::array<vk::DescriptorSetLayoutBinding, 4> layout_bindings;
        // Our vertex uniform (GXMRenderVertUniformBlock)
        layout_bindings[0] = vk::DescriptorSetLayoutBinding{
            .binding = 0,
            .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eVertex,
        };
        // Our fragment uniform (GXMRenderFragUniformBlock)
        layout_bindings[1] = vk::DescriptorSetLayoutBinding{
            .binding = 1,
            .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eFragment,
        };
        // GXM vertex uniform (if no memory mapping)
        layout_bindings[2] = vk::DescriptorSetLayoutBinding{
            .binding = 2,
            .descriptorType = vk::DescriptorType::eStorageBufferDynamic,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eVertex,
        };
        // GXM Fragment uniform (if no memory mapping)
        layout_bindings[3] = vk::DescriptorSetLayoutBinding{
            .binding = 3,
            .descriptorType = vk::DescriptorType::eStorageBufferDynamic,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eFragment,
        };

        vk::DescriptorSetLayoutCreateInfo descriptor_info{
            .bindingCount = state.features.enable_memory_mapping ? 2U : 4U,
            .pBindings = layout_bindings.data()
        };
        uniforms_layout = state.device.createDescriptorSetLayout(descriptor_info);
    }

    {
        // layout for the mask, color attachment as input, being an input attachment or a storage image
        // depending on whether or not we are using shader interlock
        std::array<vk::DescriptorSetLayoutBinding, 4> layout_binding;
        const vk::DescriptorType intput_image_descriptor = state.features.support_shader_interlock
            ? vk::DescriptorType::eStorageImage
            : vk::DescriptorType::eInputAttachment;
        uint32_t binding_count = 0;
        layout_binding[binding_count++] = vk::DescriptorSetLayoutBinding{
            .binding = 0,
            .descriptorType = intput_image_descriptor,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eFragment
        };
        if (state.features.use_mask_bit)
            layout_binding[binding_count++] = vk::DescriptorSetLayoutBinding{
                .binding = 1,
                .descriptorType = vk::DescriptorType::eStorageImage,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment
            };
        if (state.features.preserve_f16_nan_as_u16)
            // raw u16x4 alias of the color attachment (set 1, binding 2 in the shaders)
            layout_binding[binding_count++] = vk::DescriptorSetLayoutBinding{
                .binding = 2,
                .descriptorType = intput_image_descriptor,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment
            };
        if (state.features.support_shader_interlock)
            layout_binding[binding_count++] = vk::DescriptorSetLayoutBinding{
                .binding = 3,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eFragment
            };

        vk::DescriptorSetLayoutCreateInfo descriptor_info{
            .bindingCount = binding_count,
            .pBindings = layout_binding.data()
        };
        attachments_layout = state.device.createDescriptorSetLayout(descriptor_info);
    }

    {
        // texture layout

        // empty descriptor
        {
            vk::DescriptorSetLayoutCreateInfo empty_info{};
            vertex_textures_layout[0] = state.device.createDescriptorSetLayout(empty_info);
            fragment_textures_layout[0] = vertex_textures_layout[0];
        }

        // first vertex
        std::array<vk::DescriptorSetLayoutBinding, 16> layout_bindings;
        for (uint32_t i = 0; i < 16; i++) {
            layout_bindings[i] = {
                .binding = i,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .descriptorCount = 1,
                .stageFlags = vk::ShaderStageFlagBits::eVertex
            };
        }
        for (uint32_t i = 1; i <= 16; i++) {
            vk::DescriptorSetLayoutCreateInfo descriptor_info{
                .bindingCount = i,
                .pBindings = layout_bindings.data()
            };
            vertex_textures_layout[i] = state.device.createDescriptorSetLayout(descriptor_info);
        }

        // then fragment
        for (uint32_t i = 0; i < 16; i++) {
            layout_bindings[i].stageFlags = vk::ShaderStageFlagBits::eFragment;
        }
        for (uint32_t i = 1; i <= 16; i++) {
            vk::DescriptorSetLayoutCreateInfo descriptor_info{
                .bindingCount = i,
                .pBindings = layout_bindings.data()
            };
            fragment_textures_layout[i] = state.device.createDescriptorSetLayout(descriptor_info);
        }
    }

    use_pipeline_libraries = state.support_graphics_pipeline_library;
    const vk::PipelineLayoutCreateFlags layout_flags = use_pipeline_libraries ? vk::PipelineLayoutCreateFlags(vk::PipelineLayoutCreateFlagBits::eIndependentSetsEXT) : vk::PipelineLayoutCreateFlags();

    // compute all possible pipeline layouts
    for (uint32_t vert_texture_count = 0; vert_texture_count <= 16; vert_texture_count++) {
        for (uint32_t frag_texture_count = 0; frag_texture_count <= 16; frag_texture_count++) {
            vk::PipelineLayoutCreateInfo layout_info{ .flags = layout_flags };
            vk::DescriptorSetLayout set_layouts[] = { uniforms_layout, attachments_layout, vertex_textures_layout[vert_texture_count], fragment_textures_layout[frag_texture_count] };
            layout_info.setSetLayouts(set_layouts);
            pipeline_layouts[vert_texture_count][frag_texture_count] = state.device.createPipelineLayout(layout_info);
        }
    }

    if (use_pipeline_libraries) {
        for (uint32_t texture_count = 0; texture_count <= 16; texture_count++) {
            const vk::DescriptorSetLayout vertex_sets[] = { uniforms_layout, nullptr, vertex_textures_layout[texture_count] };
            vk::PipelineLayoutCreateInfo vertex_info{ .flags = layout_flags };
            vertex_info.setSetLayouts(vertex_sets);
            vertex_library_layouts[texture_count] = state.device.createPipelineLayout(vertex_info);
            const vk::DescriptorSetLayout fragment_sets[] = { uniforms_layout, attachments_layout, nullptr, fragment_textures_layout[texture_count] };
            vk::PipelineLayoutCreateInfo fragment_info{ .flags = layout_flags };
            fragment_info.setSetLayouts(fragment_sets);
            fragment_library_layouts[texture_count] = state.device.createPipelineLayout(fragment_info);
        }
    }

    {
        // look for rgb vertex attribute support
        // we need to look at each format because it is not the same for all usual 3-component formats (checked on AMD Radeon HD 7800)
        // no need to test for 32-bit types, they are always supported
        vk::Format formats[] = {
            vk::Format::eR16G16B16Unorm, vk::Format::eR16G16B16Snorm,
            vk::Format::eR16G16B16Uscaled, vk::Format::eR16G16B16Sscaled,
            vk::Format::eR16G16B16Uint, vk::Format::eR16G16B16Sint,
            vk::Format::eR16G16B16Sfloat,
            vk::Format::eR8G8B8Unorm, vk::Format::eR8G8B8Snorm,
            vk::Format::eR8G8B8Uscaled, vk::Format::eR8G8B8Sscaled,
            vk::Format::eR8G8B8Uint, vk::Format::eR8G8B8Sint
        };
        for (auto fmt : formats) {
            vk::FormatProperties rgb_property = state.physical_device.getFormatProperties(fmt);
            if (!(rgb_property.bufferFeatures & vk::FormatFeatureFlagBits::eVertexBuffer)) {
                unsupported_rgb_vertex_attribute_formats.emplace(fmt);
            }
        }

        // same for scaled formats
        const vk::FormatProperties scaled_property = state.physical_device.getFormatProperties(vk::Format::eR8G8B8A8Uscaled);
        support_scaled_vertex_attribute = static_cast<bool>(scaled_property.bufferFeatures & vk::FormatFeatureFlagBits::eVertexBuffer);
        state.features.support_scaled_attribute_formats = support_scaled_vertex_attribute;

        // handle interactions between these 2 properties, the scaled support will be applied before the 3-component support
        if (!support_scaled_vertex_attribute) {
            vk::Format scaled_fmt[] = { vk::Format::eR16G16B16Uscaled, vk::Format::eR16G16B16Sscaled, vk::Format::eR8G8B8Uscaled, vk::Format::eR8G8B8Sscaled };
            for (auto fmt : scaled_fmt)
                unsupported_rgb_vertex_attribute_formats.erase(fmt);
        }

        state.features.support_rgb_attributes = unsupported_rgb_vertex_attribute_formats.empty();
    }

    support_coherent_framebuffer_fetch = support_rasterized_order_access;

    const int nb_logical_threads = SDL_GetNumLogicalCPUCores();
    // took this from RPCS3 (slightly modified)
    if (nb_logical_threads > 12)
        nb_worker_threads = 6;
    else if (nb_logical_threads > 8)
        nb_worker_threads = 4;
    else if (nb_logical_threads >= 8)
        nb_worker_threads = 3;
    else if (nb_logical_threads >= 6)
        nb_worker_threads = 2;
    else
        nb_worker_threads = 1;

    if (use_async_compilation) {
        // we could not initialize the worker threads previously
        use_async_compilation = false;
        set_async_compilation(true);
    }

    support_cache_only_creation = state.support_pipeline_cache_control;
    warm_render_pass = retrieve_render_pass(vk::Format::eR8G8B8A8Unorm, true, true, true, false);
    if (state.features.support_shader_interlock)
        warm_interlock_render_pass = retrieve_render_pass(vk::Format::eR8G8B8A8Unorm, true, true, true, false, true);
    // they compile what the game has just created before its first draw needs it (as many as the CPU allows)
    // whole pipelines take long to compile: only a few threads guess, the others wait for the first draws
    normal_nice = current_nice();
#if defined(__linux__)
    driver_compile_thread.restart(normal_nice, state.physical_device_properties.vendorID == 0x13B5);
#endif
    const int warm_thread_count = use_pipeline_libraries ? std::clamp(nb_logical_threads - 2, 2, 16) : 2;
    const int first_draw_thread_count = use_pipeline_libraries ? 0 : std::clamp((nb_logical_threads - 2) / 2, 1, 4);
    warm_threads.reserve(warm_thread_count + first_draw_thread_count);
    for (int i = 0; i < warm_thread_count + first_draw_thread_count; i++)
        warm_threads.emplace_back(&PipelineCache::warm_thread, this, std::ref(*state.mem), i >= warm_thread_count);
    warm_enabled = true;

    if (use_pipeline_libraries) {
        optimize_thread = std::thread(&PipelineCache::optimize_thread_main, this);
        LOG_INFO("Pipelines are linked from parts compiled once each (graphics pipeline libraries, fast linking {}, cull and depth/stencil state {}), {} warm threads",
            state.graphics_pipeline_library_fast_linking ? "supported" : "not supported", state.dynamic_depth_stencil ? "set at the draw" : "built into the parts", warm_thread_count);
    } else {
        LOG_INFO("Pipelines are compiled whole: the driver has no graphics pipeline libraries, {} warm threads and {} for first draws", warm_thread_count, first_draw_thread_count);
#ifndef __APPLE__ // MoltenVK's cache holds no compiled shaders
        // the stock Adreno compiler can crash on a shader so it only gets those that are drawn
        if (!state.is_adreno_stock) {
            // half the cores, the game needs the others, and at most one per GB of memory: the driver needs some for every pipeline in the works
            const int registered_thread_count = std::clamp(std::min(nb_logical_threads / 2, SDL_GetSystemRAM() / 1000), 1, 7);
            registered_threads_for_draws = std::max(nb_logical_threads - first_draw_thread_count, 1);
            registered_pairs->set_default_state({ .near_clip_test = state.features.support_clip_distance });
            registered_stopping = false;
            for (int i = 0; i < registered_thread_count; i++)
                registered_threads.emplace_back(&PipelineCache::registered_thread, this, std::ref(*state.mem), i);
            build_registered = true;
            LOG_INFO("Shaders are built when the game registers them: {} threads while it loads, 1 later", registered_thread_count);
        }
#endif
    }
}

void PipelineCache::set_async_compilation(bool enable) {
    if (enable == use_async_compilation)
        return;

    use_async_compilation = enable;
    if (nb_worker_threads == 0)
        // not ingame yet
        return;

    if (enable) {
        LOG_INFO("Enabling asynchronous pipeline compilation with {} threads", nb_worker_threads);
        worker_threads.reserve(nb_worker_threads);
        for (int i = 0; i < nb_worker_threads; i++) {
            worker_threads.emplace_back(&PipelineCache::compiler_thread, this, std::ref(*state.mem));
        }
    } else {
        LOG_INFO("Asynchronous pipeline compilation is now disabled");
        stop_compile_workers(true);
    }
}

void PipelineCache::stop_compile_workers(bool drain) {
    if (drain) {
        drain_compile_workers = true;
    } else {
        for (size_t i = 0; i < worker_threads.size(); i++)
            // if a thread receives nullptr, it exits
            pipeline_compile_queue.enqueue(nullptr);
    }

    for (auto &thread : worker_threads) {
        if (thread.joinable())
            thread.join();
    }
    worker_threads.clear();
    drain_compile_workers = false;
}

// magic number put at the beginning of the pipeline cache file
constexpr uint32_t pipeline_cache_magic = 0xBEEF4321;

static bool renderdoc_attached() {
    static const bool attached = [] {
#ifdef _WIN32
        return GetModuleHandleW(L"renderdoc.dll") != nullptr;
#else
#ifdef __ANDROID__
        void *handle = dlopen("libVkLayer_GLES_RenderDoc.so", RTLD_NOW | RTLD_NOLOAD);
#else
        void *handle = dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
#endif
        if (handle)
            dlclose(handle);
        return handle != nullptr;
#endif
    }();
    return attached;
}

void PipelineCache::read_pipeline_cache() {
    if (renderdoc_attached()) {
        LOG_INFO("RenderDoc is attached: the pipeline cache file is not loaded or saved this session, so its captures can be opened");
        return;
    }

    const std::string pipeline_cache_name = fmt::format("pipeline-cache-vk{}.dat", shader::CURRENT_VERSION);
    const fs::path path = state.shaders_path / pipeline_cache_name;

    fs::ifstream pipeline_cache_file(path, std::ios::in | std::ios::binary);
    if (!pipeline_cache_file.is_open())
        return;

    LOG_INFO("Found pipeline cache, reading...");

    pipeline_cache_file.seekg(0, fs::ifstream::end);
    size_t pipeline_size = pipeline_cache_file.tellg();
    pipeline_cache_file.seekg(0);

    if (pipeline_size < sizeof(uint32_t) + sizeof(size_t))
        return;

    // read the hashes
    auto read_integer = [&]<typename T>(T &val) {
        pipeline_cache_file.read(reinterpret_cast<char *>(&val), sizeof(T));
    };
    uint32_t magic_number;
    read_integer(magic_number);
    size_t nb_hashes;
    read_integer(nb_hashes);
    // safety check
    size_t hashes_size = sizeof(magic_number) + sizeof(nb_hashes) + nb_hashes * sizeof(uint64_t);
    if (magic_number != pipeline_cache_magic || nb_hashes > pipeline_size / sizeof(uint64_t) || pipeline_size < hashes_size) {
        LOG_WARN("Pipeline cache is corrupted, ignoring it.");
        pipeline_cache_file.close();
        return;
    }
    pipeline_size -= hashes_size;

    std::vector<uint64_t> hashes(nb_hashes);
    for (uint64_t &hash : hashes)
        read_integer(hash);

    std::vector<char> pipeline_data(pipeline_size);
    pipeline_cache_file.read(pipeline_data.data(), pipeline_size);
    pipeline_cache_file.close();

    VkPipelineCacheHeaderVersionOne header{};
    if (pipeline_size >= sizeof(header))
        std::memcpy(&header, pipeline_data.data(), sizeof(header));
    const vk::PhysicalDeviceProperties &props = state.physical_device_properties;
    if (pipeline_size < sizeof(header) || header.headerSize < sizeof(header) || header.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE
        || header.vendorID != props.vendorID || header.deviceID != props.deviceID
        || std::memcmp(header.pipelineCacheUUID, props.pipelineCacheUUID.data(), VK_UUID_SIZE) != 0) {
        LOG_WARN("Pipeline cache was written for another GPU or driver, ignoring it");
        return;
    }

    // insert hashes with null pipeline
    for (const uint64_t hash : hashes)
        pipelines[hash] = nullptr;

    vk::PipelineCacheCreateInfo cache_info{
        .initialDataSize = pipeline_size,
        .pInitialData = pipeline_data.data()
    };

    state.device.destroyPipelineCache(pipeline_cache);
    pipeline_cache = state.device.createPipelineCache(cache_info);
    LOG_INFO("Pipeline cache read and loaded");
}

void PipelineCache::save_pipeline_cache() {
    wait_for_background_save();
    std::vector<uint64_t> keys;
    keys.reserve(pipelines.size());
    for (const auto &[hash, _] : pipelines)
        keys.push_back(hash);
    write_pipeline_cache(keys);
}

void PipelineCache::save_pipeline_cache_async() {
    if (save_running) {
        // the previous save is still writing, try again shortly
        next_pipeline_cache_save = now_s() + 2;
        return;
    }
    wait_for_background_save();
    std::vector<uint64_t> keys;
    keys.reserve(pipelines.size());
    for (const auto &[hash, _] : pipelines)
        keys.push_back(hash);
    save_running = true;
    save_thread = std::thread([this, keys = std::move(keys)]() {
        try {
            write_pipeline_cache(keys);
        } catch (const std::exception &error) {
            LOG_ERROR("Could not save the pipeline cache: {}", error.what());
        }
        save_running = false;
    });
}

void PipelineCache::wait_for_background_save() {
    if (save_thread.joinable())
        save_thread.join();
}

void PipelineCache::write_pipeline_cache(const std::vector<uint64_t> &keys) {
    // first save the shader hashes
    // do a copy for thread safety
    std::vector<ShadersHash> shader_cache_copy;
    {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        shader_cache_copy = state.shaders_cache_hashs;
    }
    renderer::save_shaders_cache_hashs(state, shader_cache_copy);

    if (renderdoc_attached())
        return;

    const std::vector<uint8_t> pipeline_data = state.device.getPipelineCacheData(pipeline_cache);
    if (pipeline_data.empty())
        // No pipeline was created
        return;

    const std::string pipeline_cache_name = fmt::format("pipeline-cache-vk{}.dat", shader::CURRENT_VERSION);
    const fs::path path = state.shaders_path / pipeline_cache_name;

    fs::ofstream pipeline_cache_file(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!pipeline_cache_file.is_open())
        return;

    LOG_INFO("Saving pipeline cache...");

    // first save the hashes of all pipelines
    auto write_integer = [&]<typename T>(T val) {
        pipeline_cache_file.write(reinterpret_cast<const char *>(&val), sizeof(T));
    };
    write_integer(pipeline_cache_magic);
    write_integer(keys.size());
    for (const uint64_t hash : keys) {
        write_integer(hash);
    }

    // then save the cache
    pipeline_cache_file.write(reinterpret_cast<const char *>(pipeline_data.data()), pipeline_data.size());
    pipeline_cache_file.close();
    LOG_INFO("Pipeline cache saved");
}

void PipelineCache::cleanup() {
    stop_warm_threads();
    stop_registered_threads();
    stop_optimize_thread();
    wait_for_background_save();
    warm_render_pass = nullptr;
    warm_interlock_render_pass = nullptr;
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        warm_pairs_requested.clear();
        pairs_drawn.clear();
        builds_ahead.clear();
        built_ahead.clear();
        warm_states.clear();
        warm_record.clear();
    }
    draw_states.clear();
    draw_states_total = 0;
    draw_record_counts.clear();
    warm_record_count = 0;
    last_new_pipeline_ms = 0;

    // stop threads (queued requests are abandoned at shutdown)
    if (use_async_compilation) {
        use_async_compilation = false;
        stop_compile_workers(false);
    }

    {
        OptimizedPipeline done;
        while (optimized_ready.try_dequeue(done))
            state.device.destroy(done.optimized);
    }
    for (auto &[hash, pipeline] : pipelines)
        if (is_pipeline_handle(pipeline))
            state.device.destroy(pipeline);
    pipelines.clear();
    for (vk::Pipeline pipeline : retired_pipelines)
        state.device.destroy(pipeline);
    retired_pipelines.clear();
    std::unordered_set<uint64_t> destroyed_parts;
    for (auto &part_map : libraries) {
        for (auto &[key, part] : part_map)
            if (is_pipeline_handle(part) && destroyed_parts.insert(std::bit_cast<uint64_t>(part)).second)
                state.device.destroy(part);
        part_map.clear();
    }

    {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        for (auto &[hash, shader] : shaders)
            state.device.destroy(shader);
        shaders.clear();
    }
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        for (auto &[key, versions] : format_versions)
            for (auto &[signature, module] : versions.modules)
                state.device.destroy(module);
        format_versions.clear();
    }
    for (auto &unit : unit_class_counts)
        for (auto &count : unit)
            count = 0;
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        first_draw_pairs.clear();
    }
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        format_independent.clear();
    }

    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++)
                for (int l = 0; l < 2; l++) {
                    for (auto &[fmt, pass] : render_passes[i][j][k][l])
                        state.device.destroy(pass);
                    render_passes[i][j][k][l].clear();
                }

    for (auto &[fmt, pass] : shader_interlock_pass)
        state.device.destroy(pass);
    shader_interlock_pass.clear();

    for (int i = 0; i < 17; i++)
        for (int j = 0; j < 17; j++) {
            state.device.destroy(pipeline_layouts[i][j]);
            pipeline_layouts[i][j] = nullptr;
        }
    for (int i = 0; i < 17; i++) {
        state.device.destroy(vertex_library_layouts[i]);
        vertex_library_layouts[i] = nullptr;
        state.device.destroy(fragment_library_layouts[i]);
        fragment_library_layouts[i] = nullptr;
    }
    {
        std::lock_guard<std::mutex> guard(render_pass_class_mutex);
        render_pass_classes.clear();
    }
    use_pipeline_libraries = false;

    state.device.destroy(vertex_store_fragment_module);
    vertex_store_fragment_module = nullptr;
    state.device.destroy(uniforms_layout);
    uniforms_layout = nullptr;
    state.device.destroy(attachments_layout);
    attachments_layout = nullptr;

    state.device.destroy(vertex_textures_layout[0]);
    vertex_textures_layout[0] = nullptr;
    fragment_textures_layout[0] = nullptr;

    for (int i = 1; i <= 16; i++) {
        state.device.destroy(vertex_textures_layout[i]);
        vertex_textures_layout[i] = nullptr;
        state.device.destroy(fragment_textures_layout[i]);
        fragment_textures_layout[i] = nullptr;
    }

    state.device.destroy(pipeline_cache);
    pipeline_cache = nullptr;

    next_pipeline_cache_save = std::numeric_limits<uint64_t>::max();
    nb_worker_threads = 0;
}

// Vulkan structs used to specify the fragment specialization constants
// Also, booleans in SPIRV are 32bit wide
static const vk::SpecializationMapEntry frag_spec_entries[] = {
    { .constantID = shader::GAMMA_CORRECTION_SPECIALIZATION_ID, .offset = 0, .size = sizeof(uint32_t) },
    { .constantID = shader::SURFACE_CAST_SPECIALIZATION_ID, .offset = sizeof(uint32_t), .size = sizeof(uint32_t) },
    { .constantID = shader::NEAR_CLIP_TEST_SPECIALIZATION_ID, .offset = 2 * sizeof(uint32_t), .size = sizeof(uint32_t) },
};

// indexed by (is_srgb << 1) | has_casts
static const uint32_t frag_spec_data[4][3] = {
    { vk::False, vk::False, vk::False },
    { vk::False, vk::True, vk::False },
    { vk::True, vk::False, vk::False },
    { vk::True, vk::True, vk::False },
};

// the same index, and 4 more for the draws that leave the near plane test out
static const std::array<vk::SpecializationInfo, 8> frag_spec_infos = [] {
    std::array<vk::SpecializationInfo, 8> infos;
    for (uint32_t i = 0; i < infos.size(); i++) {
        const uint32_t constants = i < 4 ? 2 : 3;
        infos[i] = vk::SpecializationInfo{ .mapEntryCount = constants, .pMapEntries = frag_spec_entries, .dataSize = constants * sizeof(uint32_t), .pData = frag_spec_data[i % 4] };
    }
    return infos;
}();

static const vk::SpecializationMapEntry frag_mirror_spec_entries[] = {
    { .constantID = shader::GAMMA_CORRECTION_SPECIALIZATION_ID, .offset = 0, .size = sizeof(uint32_t) },
    { .constantID = shader::SURFACE_CAST_SPECIALIZATION_ID, .offset = sizeof(uint32_t), .size = sizeof(uint32_t) },
    { .constantID = shader::DEPTH_MIRROR_FUNC_SPECIALIZATION_ID, .offset = 2 * sizeof(uint32_t), .size = sizeof(uint32_t) },
    { .constantID = shader::DEPTH_MIRROR_WRITE_SPECIALIZATION_ID, .offset = 3 * sizeof(uint32_t), .size = sizeof(uint32_t) },
};

// entries for constants a module does not declare are ignored and is_srgb is only declared along shader interlock
static const vk::SpecializationInfo *fragment_spec_info(const SceGxmProgram *program, bool is_srgb, bool has_casts, const FeatureState &features, NearClip near_clip = NearClip::FragmentTest) {
    const bool srgb = is_srgb && features.should_use_shader_interlock() && program->is_frag_color_used();
    return &frag_spec_infos[(near_clip != NearClip::FragmentTest ? 4 : 0) | (srgb ? 2 : 0) | (has_casts ? 1 : 0)];
}

static Sha256Hash shader_cache_key(const SceGxmProgram *program, const Sha256Hash &base_hash, bool is_vertex, const shader::Hints &hints, const FeatureState &features, std::string &version_suffix) {
    // A one-channel surface moves a different component into the stored channel, so it needs its own cache entry
    const int one_channel_source = is_vertex ? -1 : gxm::one_channel_source_component(hints.color_format);
    Sha256Hash hash = base_hash;
    if (one_channel_source > 0) {
        hash[0] ^= static_cast<uint8_t>(0xC0 + one_channel_source);
        version_suffix = fmt::format("c{}", one_channel_source);
    }
    if (!is_vertex && program->is_native_color() && hints.output_register_format != SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED) {
        hash[1] ^= static_cast<uint8_t>(0x80 + hints.output_register_format);
        version_suffix += fmt::format("r{}", static_cast<int>(hints.output_register_format));
    }
    const SceGxmColorBaseFormat surface_base = gxm::get_base_format(hints.color_format);
    if (!is_vertex && (program->is_frag_color_used() || surface_base == SCE_GXM_COLOR_BASE_FORMAT_F32F32)) {
        for (int i = 0; i < 4; i++)
            hash[2 + i] ^= static_cast<uint8_t>(static_cast<uint32_t>(surface_base) >> (8 * i));
        version_suffix += fmt::format("s{:X}", static_cast<uint32_t>(surface_base));
    }
    if (!is_vertex && hints.raw_color_attachment_input) {
        hash[6] ^= 0x75;
        version_suffix += "u";
    }
    if (!is_vertex && shader::usse::derives_depth_from_memory(*program)) {
        hash[8] ^= 0xD7;
        version_suffix += "d";
    }
    if (is_vertex && shader::emulates_vertex_stores(*program, features)) {
        hash[7] ^= hints.vertex_store_pass ? 0x5E : 0x4E;
        version_suffix += hints.vertex_store_pass ? fmt::format("w{}", features.vertex_store_slots) : std::string("n");
    }
    return hash;
}

vk::PipelineShaderStageCreateInfo PipelineCache::retrieve_shader(const SceGxmProgram *program, const Sha256Hash &base_hash, bool is_vertex, bool maskupdate, MemState &mem, const shader::Hints &hints, bool is_srgb, bool has_casts, bool ready_only) {
    if (maskupdate)
        LOG_WARN_ONCE("Mask not implemented in the vulkan renderer!");

    std::string version_suffix;
    const Sha256Hash hash = shader_cache_key(program, base_hash, is_vertex, hints, state.features, version_suffix);

    const vk::ShaderModule shader_compiling = std::bit_cast<vk::ShaderModule>(~0ULL);

    const vk::SpecializationInfo *spec_info = is_vertex ? nullptr : fragment_spec_info(program, is_srgb, has_casts, state.features);

    if (ready_only) {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        const auto found = shaders.find(hash);
        if (found == shaders.end() || found->second == nullptr || found->second == shader_compiling)
            return {};
        return vk::PipelineShaderStageCreateInfo{
            .stage = is_vertex ? vk::ShaderStageFlagBits::eVertex : vk::ShaderStageFlagBits::eFragment,
            .module = found->second,
            .pName = is_vertex ? "main_vs" : "main_fs",
            .pSpecializationInfo = spec_info,
        };
    }

    vk::ShaderModule *shader_module;
    {
        // look if it is in the cache
        std::unique_lock<std::mutex> lock(shaders_mutex);
        shader_module = &shaders.insert({ hash, nullptr }).first->second;
        if (*shader_module == shader_compiling) {
            // another thread is compiling the same exact shader at the same time
            // it's no use re-compiling it, so just wait for the other thread being done
            lock.unlock();

            // we shouldn't need atomics and the compiler shouldn't be able to optimize this
            while (*shader_module == shader_compiling)
                std::this_thread::yield();
        }

        if (*shader_module == nullptr)
            // now mark the shader as compiling so that other threads accessing it won't try to compile it a second time
            *shader_module = shader_compiling;
    }

    if (*shader_module == shader_compiling) {
        precompile_shader(hash, false);
    }

    if (*shader_module != shader_compiling) {
        vk::PipelineShaderStageCreateInfo shader_stage_info{
            .stage = is_vertex ? vk::ShaderStageFlagBits::eVertex : vk::ShaderStageFlagBits::eFragment,
            .module = *shader_module,
            .pName = is_vertex ? "main_vs" : "main_fs",
            .pSpecializationInfo = spec_info,
        };
        return shader_stage_info;
    }

    const std::string hash_text = hex_string(hash);

    LOG_DEBUG("Generating vulkan spv shader {}", hash_text);
    const std::string shader_version = fmt::format("vk{}{}", shader::CURRENT_VERSION, version_suffix);

    // anything thrown here has to hand the slot back first or every thread waiting on this shader spins forever
    try {
        shader::usse::SpirvCode source = load_spirv_shader(*program, state.features, true, hints, maskupdate, state.shaders_path, state.shaders_log_path, shader_version, true);
        if (source.empty())
            throw std::runtime_error("shader translation produced no SPIR-V");

        vk::ShaderModuleCreateInfo shader_info{
            .codeSize = sizeof(uint32_t) * source.size(),
            .pCode = source.data()
        };

        *shader_module = state.device.createShaderModule(shader_info);
    } catch (...) {
        {
            std::lock_guard<std::mutex> guard(shaders_mutex);
            *shader_module = nullptr;
        }
        throw;
    }
    {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        // Save shader cache hashes
        // vertex and fragment shaders are not linked together so no need to associate them
        Sha256Hash empty_hash{};
        if (is_vertex) {
            state.shaders_cache_hashs.push_back({ hash, empty_hash });
        } else {
            state.shaders_cache_hashs.push_back({ empty_hash, hash });
        }
    }

    vk::PipelineShaderStageCreateInfo shader_stage_info{
        .stage = is_vertex ? vk::ShaderStageFlagBits::eVertex : vk::ShaderStageFlagBits::eFragment,
        .module = *shader_module,
        .pName = is_vertex ? "main_vs" : "main_fs",
        .pSpecializationInfo = spec_info,
    };

    return shader_stage_info;
}

vk::RenderPass PipelineCache::retrieve_render_pass(vk::Format format, bool depth_load, bool stencil_load, bool force_store, bool is_color_transient, bool no_color, bool has_raw_attachment) {
    std::lock_guard<std::mutex> render_pass_guard(render_pass_mutex);
    const bool with_raw_attachment = has_raw_attachment && !no_color && !is_color_transient && state.features.preserve_f16_nan_as_u16 && format == vk::Format::eR16G16B16A16Sfloat;

    auto &render_passes_map = no_color
        ? shader_interlock_pass
        : (with_raw_attachment
                  ? render_passes_with_raw[depth_load][stencil_load][force_store]
                  : render_passes[is_color_transient][depth_load][stencil_load][force_store]);

    auto it = render_passes_map.find(format);

    if (it != render_passes_map.end())
        return it->second;

    // create a new render pass for this format

    vk::AttachmentReference color_refs[2] = {
        { .attachment = 0, .layout = vk::ImageLayout::eGeneral },
        { .attachment = 1, .layout = vk::ImageLayout::eGeneral }
    };
    vk::AttachmentReference ds_ref{
        .attachment = no_color ? 0U : (with_raw_attachment ? 2U : 1U),
        .layout = vk::ImageLayout::eDepthStencilAttachmentOptimal
    };
    vk::SubpassDescription subpass{
        .pipelineBindPoint = vk::PipelineBindPoint::eGraphics
    };

    subpass.setPDepthStencilAttachment(&ds_ref);
    if (!no_color) {
        if (support_coherent_framebuffer_fetch)
            subpass.flags = vk::SubpassDescriptionFlagBits::eRasterizationOrderAttachmentColorAccessEXT;

        subpass.colorAttachmentCount = with_raw_attachment ? 2 : 1;
        subpass.pColorAttachments = color_refs;
        subpass.inputAttachmentCount = (with_raw_attachment && state.features.direct_fragcolor) ? 2 : 1;
        subpass.pInputAttachments = color_refs;
    }

    vk::AttachmentDescription color_attachment{
        .format = format,
        .samples = vk::SampleCountFlagBits::e1,
        .loadOp = is_color_transient ? vk::AttachmentLoadOp::eDontCare : vk::AttachmentLoadOp::eLoad,
        .storeOp = is_color_transient ? vk::AttachmentStoreOp::eDontCare : vk::AttachmentStoreOp::eStore,
        .initialLayout = is_color_transient ? vk::ImageLayout::eUndefined : vk::ImageLayout::eGeneral,
        .finalLayout = vk::ImageLayout::eGeneral
    };

    vk::AttachmentDescription raw_attachment{
        .format = vk::Format::eR16G16B16A16Uint,
        .samples = vk::SampleCountFlagBits::e1,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .initialLayout = vk::ImageLayout::eGeneral,
        .finalLayout = vk::ImageLayout::eGeneral
    };

    vk::AttachmentStoreOp store_op = force_store ? vk::AttachmentStoreOp::eStore : vk::AttachmentStoreOp::eDontCare;
    vk::AttachmentDescription ds_attachment{
        .format = state.deep_stencil_use,
        .samples = vk::SampleCountFlagBits::e1,
        .loadOp = depth_load ? vk::AttachmentLoadOp::eLoad : vk::AttachmentLoadOp::eClear,
        .storeOp = store_op,
        .stencilLoadOp = stencil_load ? vk::AttachmentLoadOp::eLoad : vk::AttachmentLoadOp::eClear,
        .stencilStoreOp = store_op,
        // eUndefined would allow discarding a loaded aspect, so use it only when neither aspect is loaded
        .initialLayout = (depth_load || stencil_load) ? vk::ImageLayout::eDepthStencilReadOnlyOptimal : vk::ImageLayout::eUndefined,
        .finalLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal
    };

    std::array<vk::SubpassDependency, 4> dependencies;

    // external dependency
    // we want the previous render pass to be done when we reach the fragment stage / stencil*depth testing
    dependencies[0] = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests | vk::PipelineStageFlagBits::eLateFragmentTests,
        .dstStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests | vk::PipelineStageFlagBits::eFragmentShader,
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite,
        .dstAccessMask = vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentRead | vk::AccessFlagBits::eDepthStencilAttachmentWrite
            | vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eInputAttachmentRead
    };

    // BUG: This is dead code (as immediately overwritten below)
    if (state.features.support_shader_interlock && no_color) {
        // we must wait for the previous shaders to be done
        dependencies[1].dstStageMask = vk::PipelineStageFlagBits::eFragmentShader;
        dependencies[1].dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
    }

    // if an attachment is sampled from, we want it to be done before the next render pass fragment shader
    dependencies[1] = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eFragmentShader,
        .dstStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eLateFragmentTests,
        .srcAccessMask = vk::AccessFlagBits::eShaderRead,
        .dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite
    };

    if (state.features.support_shader_interlock && !no_color) {
        // we must wait for the shader interlock shader to be done
        dependencies[1].srcAccessMask |= vk::AccessFlagBits::eShaderWrite;
    }

    // self-dependency
    // this allows us to use a pipeline barrier in the render pass for programmable blending
    dependencies[2] = {
        .srcSubpass = 0,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput,
        .dstStageMask = vk::PipelineStageFlagBits::eFragmentShader,
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
        .dstAccessMask = vk::AccessFlagBits::eInputAttachmentRead,
        .dependencyFlags = vk::DependencyFlagBits::eByRegion
    };

    // mid-scene flush
    // unity games use it to write to a buffer in a vertex shader then use it as the vertex input in the next draw
    dependencies[3] = {
        .srcSubpass = 0,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eVertexShader,
        .dstStageMask = vk::PipelineStageFlagBits::eVertexInput,
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eVertexAttributeRead
    };

    vk::RenderPassCreateInfo pass_info{};
    vk::AttachmentDescription attachments[] = { color_attachment, with_raw_attachment ? raw_attachment : ds_attachment, ds_attachment };
    pass_info.setAttachments(attachments);
    pass_info.attachmentCount = with_raw_attachment ? 3 : 2;
    pass_info.setSubpasses(subpass);
    pass_info.setDependencies(dependencies);
    if (no_color) {
        // only add the ds attachment
        pass_info.pAttachments = &attachments[2];
        pass_info.attachmentCount = 1;
        // no need for the self-dependency
        pass_info.setDependencyCount(2);
    }

    render_passes_map[format] = state.device.createRenderPass(pass_info);
    {
        // the attachments decide compatibility (the load and store operations do not)
        std::lock_guard<std::mutex> guard(render_pass_class_mutex);
        render_pass_classes[std::bit_cast<uint64_t>(static_cast<VkRenderPass>(render_passes_map[format]))] = (1ULL << 63) | (static_cast<uint64_t>(format) << 2) | (no_color ? 2 : 0) | (with_raw_attachment ? 1 : 0);
    }

    {
        // Remember exactly how this render pass was built. A pipeline is only ever rejected
        // *relative to* its subpass, so a failure report is close to useless without this.
        std::string desc = fmt::format(
            "format={} attachments={} no_color={} raw={} transient={} depth_load={} stencil_load={} force_store={}"
            " subpass_flags=0x{:X} color_att={} input_att={} ds_att={}",
            vk::to_string(format), pass_info.attachmentCount, no_color, with_raw_attachment, is_color_transient,
            depth_load, stencil_load, force_store, static_cast<uint32_t>(static_cast<VkSubpassDescriptionFlags>(subpass.flags)),
            subpass.colorAttachmentCount, subpass.inputAttachmentCount, ds_ref.attachment);
        std::lock_guard<std::mutex> guard(diagnostics_mutex);
        render_pass_descriptions[std::bit_cast<uint64_t>(static_cast<VkRenderPass>(render_passes_map[format]))] = std::move(desc);
    }

    return render_passes_map[format];
}

// --- SPIR-V introspection ---------------------------------------------------------------------
// Just enough of a walker to answer the questions a rejected pipeline raises: what capabilities
// does the module need, and what does its interface look like? A driver that refuses a module
// nearly always does so because of one of those two things.
static const char *spirv_capability_name(uint32_t cap) {
    switch (cap) {
    case 0: return "Matrix";
    case 1: return "Shader";
    case 9: return "Float16";
    case 10: return "Float64";
    case 11: return "Int64";
    case 22: return "Int16";
    case 25: return "ImageGatherExtended";
    case 32: return "ClipDistance";
    case 33: return "CullDistance";
    case 34: return "ImageCubeArray";
    case 35: return "SampleRateShading";
    case 39: return "Int8";
    case 40: return "InputAttachment";
    case 42: return "MinLod";
    case 43: return "Sampled1D";
    case 44: return "Image1D";
    case 45: return "SampledCubeArray";
    case 46: return "SampledBuffer";
    case 47: return "ImageBuffer";
    case 49: return "StorageImageExtendedFormats";
    case 50: return "ImageQuery";
    case 51: return "DerivativeControl";
    case 55: return "StorageImageReadWithoutFormat";
    case 56: return "StorageImageWriteWithoutFormat";
    case 61: return "GroupNonUniform";
    case 4427: return "DrawParameters";
    case 4433: return "StorageBuffer16BitAccess";
    case 4434: return "UniformAndStorageBuffer16BitAccess";
    case 4436: return "StorageInputOutput16";
    case 4448: return "StorageBuffer8BitAccess";
    case 4449: return "UniformAndStorageBuffer8BitAccess";
    case 5301: return "ShaderNonUniform";
    case 5302: return "RuntimeDescriptorArray";
    case 5345: return "VulkanMemoryModel";
    case 5347: return "PhysicalStorageBufferAddresses";
    case 5363: return "FragmentShaderSampleInterlockEXT";
    case 5372: return "FragmentShaderShadingRateInterlockEXT";
    case 5378: return "FragmentShaderPixelInterlockEXT";
    case 5379: return "DemoteToHelperInvocation";
    default: return nullptr;
    }
}

static std::string spirv_literal_string(const uint32_t *words, size_t max_words) {
    std::string out;
    for (size_t i = 0; i < max_words; i++) {
        for (int b = 0; b < 4; b++) {
            const char c = static_cast<char>((words[i] >> (8 * b)) & 0xFF);
            if (c == '\0')
                return out;
            out.push_back(c);
        }
    }
    return out;
}

static std::string describe_spirv_module(const uint32_t *code, size_t word_count) {
    if (word_count < 5 || code[0] != 0x07230203)
        return "<not a valid SPIR-V module>";

    std::vector<std::string> capabilities;
    std::vector<std::string> extensions;
    std::string entry_point;
    uint32_t interface_count = 0;
    std::map<uint32_t, uint32_t> var_storage_class; // variable id -> storage class
    std::map<uint32_t, uint32_t> var_location; // variable/target id -> Location decoration
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> var_set_binding; // id -> (set, binding)
    std::map<uint32_t, uint32_t> var_builtin;
    std::map<uint32_t, std::string> var_name;
    std::vector<uint32_t> spec_const_ids;

    size_t i = 5;
    while (i < word_count) {
        const uint32_t instr = code[i];
        const uint16_t op = instr & 0xFFFF;
        const uint16_t len = instr >> 16;
        if (len == 0 || i + len > word_count)
            break;
        const uint32_t *w = &code[i];

        switch (op) {
        case 17: // OpCapability
            if (len >= 2) {
                const char *name = spirv_capability_name(w[1]);
                capabilities.push_back(name ? name : fmt::format("Cap{}", w[1]));
            }
            break;
        case 10: // OpExtension
            if (len >= 2)
                extensions.push_back(spirv_literal_string(&w[1], len - 1));
            break;
        case 15: // OpEntryPoint: model, id, name..., interface ids
            if (len >= 4) {
                const std::string name = spirv_literal_string(&w[3], len - 3);
                const size_t name_words = (name.size() / 4) + 1;
                interface_count = static_cast<uint32_t>(len - 3 - name_words);
                entry_point = fmt::format("{} (model {}) interface_vars={}", name, w[1], interface_count);
            }
            break;
        case 5: // OpName
            if (len >= 3)
                var_name[w[1]] = spirv_literal_string(&w[2], len - 2);
            break;
        case 71: // OpDecorate: target, decoration, operands...
            if (len >= 3) {
                const uint32_t target = w[1];
                const uint32_t decoration = w[2];
                if (decoration == 30 && len >= 4) // Location
                    var_location[target] = w[3];
                else if (decoration == 11 && len >= 4) // BuiltIn
                    var_builtin[target] = w[3];
                else if (decoration == 34 && len >= 4) // DescriptorSet
                    var_set_binding[target].first = w[3];
                else if (decoration == 33 && len >= 4) // Binding
                    var_set_binding[target].second = w[3];
                else if (decoration == 1 && len >= 4) // SpecId
                    spec_const_ids.push_back(w[3]);
            }
            break;
        case 59: // OpVariable: result type, result id, storage class
            if (len >= 4)
                var_storage_class[w[2]] = w[3];
            break;
        default:
            break;
        }
        i += len;
    }

    auto list_vars = [&](uint32_t storage_class) {
        std::string out;
        for (const auto &[id, sc] : var_storage_class) {
            if (sc != storage_class)
                continue;
            const auto loc = var_location.find(id);
            const auto bi = var_builtin.find(id);
            if (loc == var_location.end() && bi == var_builtin.end())
                continue; // unlocated / unnamed globals are not interesting here
            const auto nm = var_name.find(id);
            if (!out.empty())
                out += ", ";
            if (bi != var_builtin.end())
                out += fmt::format("{}=builtin{}", nm != var_name.end() ? nm->second : fmt::format("%{}", id), bi->second);
            else
                out += fmt::format("{}@loc{}", nm != var_name.end() ? nm->second : fmt::format("%{}", id), loc->second);
        }
        return out.empty() ? std::string("none") : out;
    };

    std::string descriptors;
    for (const auto &[id, sb] : var_set_binding) {
        const auto nm = var_name.find(id);
        if (!descriptors.empty())
            descriptors += ", ";
        descriptors += fmt::format("{}=set{}.binding{}", nm != var_name.end() ? nm->second : fmt::format("%{}", id), sb.first, sb.second);
    }

    auto join = [](const std::vector<std::string> &items) {
        std::string out;
        for (const std::string &item : items)
            out += (out.empty() ? "" : ", ") + item;
        return out.empty() ? std::string("none") : out;
    };
    std::vector<std::string> spec_ids;
    for (uint32_t id : spec_const_ids)
        spec_ids.push_back(std::to_string(id));

    return fmt::format(
        "words={} entry=[{}]\n"
        "      capabilities: {}\n"
        "      extensions: {}\n"
        "      inputs: {}\n"
        "      outputs: {}\n"
        "      uniform_constants: {}\n"
        "      spec_constant_ids: {}",
        word_count, entry_point,
        join(capabilities),
        join(extensions),
        list_vars(1), // Input
        list_vars(3), // Output
        descriptors.empty() ? std::string("none") : descriptors,
        join(spec_ids));
}

std::string PipelineCache::describe_shader(const Sha256Hash &hash) {
    const std::string file_name = fmt::format("vk{}-{}.spv", shader::CURRENT_VERSION, hex_string(hash));
    const std::vector<uint32_t> source = renderer::pre_load_shader_spirv(state.shaders_path / file_name);
    if (source.empty())
        return fmt::format("<could not read {} back from the shader cache>", file_name);

    return describe_spirv_module(source.data(), source.size());
}

namespace {
struct AttributeFetch {
    vk::Format format;
    // TODO: add support for matrix input for non-regformated attributes
    uint32_t array_size = 1;
    uint32_t array_element_size = 0;
    uint32_t component_size = 0;
    uint32_t size = 0;
};

AttributeFetch attribute_fetch(const SceGxmVertexAttribute &attribute, shader::usse::AttributeInformation info, const bool support_scaled_vertex_attribute, const std::set<vk::Format> &unsupported_rgb_vertex_attribute_formats) {
    AttributeFetch fetch{};
    SceGxmAttributeFormat attribute_format = attribute.format;
    uint8_t component_count = attribute.componentCount;
    if (info.regformat) {
        component_count = info.component_count;
        switch (info.gxm_type) {
        case SCE_GXM_PARAMETER_TYPE_U8:
        case SCE_GXM_PARAMETER_TYPE_S8:
        case SCE_GXM_PARAMETER_TYPE_C10:
            attribute_format = SCE_GXM_ATTRIBUTE_FORMAT_U8;
            break;
        case SCE_GXM_PARAMETER_TYPE_U16:
        case SCE_GXM_PARAMETER_TYPE_S16:
        case SCE_GXM_PARAMETER_TYPE_F16:
            attribute_format = SCE_GXM_ATTRIBUTE_FORMAT_U16;
            break;
        default:
            // U32 format
            attribute_format = SCE_GXM_ATTRIBUTE_FORMAT_UNTYPED;
            break;
        }

        if (info.gxm_type == SCE_GXM_PARAMETER_TYPE_C10)
            component_count = (component_count * 10 + 7) / 8;

        if (component_count > 4) {
            fetch.array_size = (component_count + 3) / 4;
            fetch.array_element_size = 4 * gxm::attribute_format_size(attribute_format);
            component_count = 4;
        }

        fetch.format = translate_attribute_format(attribute_format, component_count, true, false);
        if (component_count == 3 && unsupported_rgb_vertex_attribute_formats.contains(fetch.format)) {
            component_count = 4;
            fetch.format = translate_attribute_format(attribute_format, component_count, true, false);
        }
    } else {
        // some Android GPUs do not support scaled attributes (so do the conversion in the GPU instead)
        if (!support_scaled_vertex_attribute)
            info.is_integer = true;

        // some AMD GPUs do not seem to support rgb vertex attributes
        fetch.format = translate_attribute_format(attribute_format, component_count, info.is_integer, info.is_signed);
        if (component_count == 3 && unsupported_rgb_vertex_attribute_formats.contains(fetch.format)) {
            component_count = 4;
            fetch.format = translate_attribute_format(attribute_format, component_count, info.is_integer, info.is_signed);
        }
    }

    fetch.component_size = gxm::attribute_format_size(attribute_format);
    fetch.size = (fetch.array_size - 1) * fetch.array_element_size + component_count * fetch.component_size;
    return fetch;
}
} // namespace

vk::PipelineVertexInputStateCreateInfo PipelineCache::get_vertex_input_state(const ProgramBinding &vertex_program) {
    // pointer to these objects are returned (so it needs to be static)
    // and each thread needs one (hence the thread_local)
    static thread_local std::vector<vk::VertexInputBindingDescription> binding_descr;
    static thread_local std::vector<vk::VertexInputAttributeDescription> attr_descr;
    binding_descr.clear();
    attr_descr.clear();

    // Vertex attributes.
    VertexProgram *vkvert = vertex_program.vertex_program.get();

    uint32_t used_streams = 0;
    for (const SceGxmVertexAttribute &attribute : vertex_program.attributes) {
        if (vkvert->attribute_infos.contains(attribute.regIndex))
            used_streams |= (1 << attribute.streamIndex);
    }
    std::array<VertexStreamLayout, SCE_GXM_MAX_VERTEX_STREAMS> layouts;
    for (uint32_t stream_index = 0; stream_index < SCE_GXM_MAX_VERTEX_STREAMS; stream_index++) {
        if (used_streams & (1 << stream_index))
            layouts[stream_index] = vertex_stream_layout(vertex_program, stream_index);
    }

    const bool attribute_bindings = needs_attribute_bindings(vertex_program);
    const auto add_binding = [&](uint32_t binding, uint32_t stream_index) {
        const SceGxmVertexStream &stream = vertex_program.streams[stream_index];
        const bool is_instanced = gxm::is_stream_instancing(static_cast<SceGxmIndexSource>(stream.indexSource));
        binding_descr.push_back(vk::VertexInputBindingDescription{
            .binding = binding,
            .stride = layouts[stream_index].stride,
            .inputRate = is_instanced ? vk::VertexInputRate::eInstance : vk::VertexInputRate::eVertex });
    };

    for (size_t a = 0; a < vertex_program.attributes.size(); a++) {
        const SceGxmVertexAttribute &attribute = vertex_program.attributes[a];
        if (!vkvert->attribute_infos.contains(attribute.regIndex))
            continue;

        const shader::usse::AttributeInformation &info = vkvert->attribute_infos.at(attribute.regIndex);
        const AttributeFetch fetch = attribute_fetch(attribute, info, support_scaled_vertex_attribute, unsupported_rgb_vertex_attribute_formats);

        uint32_t binding = attribute.streamIndex;
        if (attribute_bindings) {
            binding = static_cast<uint32_t>(binding_descr.size());
            add_binding(binding, attribute.streamIndex);
        }

        const uint32_t offset = a < VertexStreamLayout::MAX_ATTRIBUTES ? layouts[attribute.streamIndex].offsets[a] : attribute.offset;
        for (uint32_t i = 0; i < fetch.array_size; i++) {
            attr_descr.push_back(vk::VertexInputAttributeDescription{
                .location = info.location + i,
                .binding = binding,
                .format = fetch.format,
                .offset = (attribute_bindings ? 0 : offset) + i * fetch.array_element_size });
        }
    }

    if (!attribute_bindings) {
        for (unsigned int stream_index = 0; stream_index < SCE_GXM_MAX_VERTEX_STREAMS; stream_index++) {
            if (used_streams & (1 << stream_index))
                add_binding(stream_index, stream_index);
        }
    }

    vk::PipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.setVertexBindingDescriptions(binding_descr);
    vertex_input.setVertexAttributeDescriptions(attr_descr);
    return vertex_input;
}

bool PipelineCache::needs_attribute_bindings(const ProgramBinding &vertex_program) const {
    const VertexProgram *vkvert = vertex_program.vertex_program.get();
    const uint32_t max_offset = state.physical_device_properties.limits.maxVertexInputAttributeOffset;
    for (const SceGxmVertexAttribute &attribute : vertex_program.attributes) {
        const auto it = vkvert->attribute_infos.find(attribute.regIndex);
        if (it == vkvert->attribute_infos.end())
            continue;

        const shader::usse::AttributeInformation &info = it->second;
        // a matrix attribute is an array of vec4, the last one furthest along
        const uint32_t array_offset = info.regformat && info.component_count > 4 ? ((info.component_count - 1) / 4) * 16 : 0;
        if (attribute.offset + array_offset > max_offset)
            return true;
    }
    return false;
}

VertexStreamLayout PipelineCache::vertex_stream_layout(const ProgramBinding &vertex_program, const uint32_t stream_index) const {
    VertexStreamLayout layout;
    const uint32_t stride = vertex_program.streams[stream_index].stride;
    layout.stride = stride;

    struct Item {
        uint32_t index;
        uint32_t offset;
        uint32_t size;
        uint32_t align;
    };
    std::array<Item, VertexStreamLayout::MAX_ATTRIBUTES> items;
    uint32_t count = 0;
#ifdef __APPLE__
    // Metal only takes a stride that is a multiple of 4
    bool unaligned = stride % 4 != 0;
#else
    bool unaligned = false;
#endif
    const VertexProgram *vkvert = vertex_program.vertex_program.get();
    for (size_t a = 0; a < vertex_program.attributes.size() && a < VertexStreamLayout::MAX_ATTRIBUTES; a++) {
        const SceGxmVertexAttribute &attribute = vertex_program.attributes[a];
        layout.offsets[a] = attribute.offset;
        if (attribute.streamIndex != stream_index)
            continue;

        const auto it = vkvert->attribute_infos.find(attribute.regIndex);
        if (it == vkvert->attribute_infos.end())
            continue;

        const AttributeFetch fetch = attribute_fetch(attribute, it->second, support_scaled_vertex_attribute, unsupported_rgb_vertex_attribute_formats);
        items[count++] = { static_cast<uint32_t>(a), attribute.offset, fetch.size, fetch.component_size };
        unaligned |= attribute.offset % fetch.component_size != 0 || stride % fetch.component_size != 0;
    }
    if (!unaligned)
        return layout;

    std::sort(items.begin(), items.begin() + count, [](const Item &l, const Item &r) { return l.offset != r.offset ? l.offset < r.offset : l.size > r.size; });
    VertexStreamLayout::Copy block{};
    uint32_t delta = 0;
    for (uint32_t k = 0; k < count; k++) {
        const Item &item = items[k];
        if (k > 0 && (item.offset + delta) % item.align == 0) {
            block.size = std::max(block.size, item.offset + item.size - block.src);
        } else {
            if (k > 0)
                layout.copies[layout.copy_count++] = block;
            const uint32_t dst = align(std::max(layout.record_size, static_cast<uint32_t>(item.offset)), item.align);
            delta = dst - item.offset;
            block = { item.offset, dst, item.size };
        }
        layout.offsets[item.index] = item.offset + delta;
        layout.record_size = std::max(layout.record_size, block.dst + block.size);
    }
    if (count > 0)
        layout.copies[layout.copy_count++] = block;
    layout.stride = stride == 0 ? 0 : align(std::max(layout.record_size, stride), 4);
    layout.repack = true;
    return layout;
}

void PipelineCache::compiler_thread(MemState &mem) {
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
#endif
    moodycamel::ConsumerToken consumer_token(pipeline_compile_queue);

    // just a single loop, waiting for a pipeline compile request and compiling it
    CompileRequest *request;
    while (true) {
        if (!pipeline_compile_queue.wait_dequeue_timed(consumer_token, request, std::chrono::milliseconds(100))) {
            if (drain_compile_workers)
                break;
            continue;
        }

        if (request == nullptr)
            // use this as an instruction to stop the thread
            break;

        if (drain_compile_workers) {
            *request->pipeline = nullptr;
            delete request;
            continue;
        }

        compile_queued(request, mem);
    }
}

void PipelineCache::compile_queued(CompileRequest *request, MemState &mem) {
    const vk::Pipeline pipeline_compiling = std::bit_cast<vk::Pipeline, uint64_t>(~0ULL);

    if (request->link && *request->pipeline != pipeline_compiling) {
        delete request;
        return;
    }

    wait_for_build_ahead(request->ahead_keys, false);
    vk::Pipeline pipeline;
    if (request->link)
        pipeline = link_pipeline(request->key, request->type, request->render_pass, *request->vertex_program_binding, *request->fragment_program_binding, *request->get_record(), request->has_color_surface_data, request->hints, request->has_casts, mem);
    if (!pipeline)
        pipeline = build_from_registration(request->ahead_keys[0], request->type, request->render_pass, *request->vertex_program_binding, *request->fragment_program_binding, *request->get_record(), request->has_color_surface_data, request->hints, request->has_casts, mem, true);
    if (!pipeline)
        pipeline = compile_pipeline(request->type, request->render_pass, *request->vertex_program_binding, *request->fragment_program_binding, *request->get_record(), request->has_color_surface_data, request->hints, request->has_casts, mem);
    if (request->link && *request->pipeline != pipeline_compiling) {
        if (pipeline)
            state.device.destroy(pipeline);
    } else {
        // mark a refused pipeline as failed rather than leaving it null which would make every
        // later draw queue the same doomed compilation again
        *request->pipeline = pipeline ? pipeline : std::bit_cast<vk::Pipeline, uint64_t>(~1ULL);

        const auto time_s = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        next_pipeline_cache_save = time_s + pipeline_cache_save_delay;

        state.shaders_count_compiled++;
    }

    delete request;
}

static vk::PipelineColorBlendAttachmentState one_channel_blending(vk::PipelineColorBlendAttachmentState blending, const SceGxmColorFormat format) {
    const int source = gxm::one_channel_source_component(format);
    if (source <= 0)
        return blending;
    blending.colorWriteMask = vk::ColorComponentFlags(gxm::one_channel_write_mask(static_cast<VkColorComponentFlags>(blending.colorWriteMask), format));
    if (source == 3) {
        const auto stored_alpha = [](const vk::BlendFactor factor) {
            if (factor == vk::BlendFactor::eDstAlpha)
                return vk::BlendFactor::eDstColor;
            if (factor == vk::BlendFactor::eOneMinusDstAlpha)
                return vk::BlendFactor::eOneMinusDstColor;
            return factor;
        };
        blending.srcColorBlendFactor = stored_alpha(blending.srcAlphaBlendFactor);
        blending.dstColorBlendFactor = stored_alpha(blending.dstAlphaBlendFactor);
        blending.colorBlendOp = blending.alphaBlendOp;
    }
    return blending;
}

bool PipelineCache::build_pipeline_parts(PipelineParts &parts, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool cache_only, bool retrieve_modules, const BuildWith &with) {
    const VertexProgram &vertex_program = *vertex_program_binding.vertex_program;
    const SceGxmProgram *gxm_fragment_shader = fragment_program_binding.program();
    const VKFragmentProgram &fragment_program = *reinterpret_cast<VKFragmentProgram *>(
        fragment_program_binding.fragment_program.get());

    // the vertex input state must be computed before shader are retrieved in case symbols are stripped
    const vk::PipelineVertexInputStateCreateInfo vertex_input = get_vertex_input_state(vertex_program_binding);
    parts.bindings.assign(vertex_input.pVertexBindingDescriptions, vertex_input.pVertexBindingDescriptions + vertex_input.vertexBindingDescriptionCount);
    parts.attributes.assign(vertex_input.pVertexAttributeDescriptions, vertex_input.pVertexAttributeDescriptions + vertex_input.vertexAttributeDescriptionCount);
    parts.vertex_input = vk::PipelineVertexInputStateCreateInfo{};
    parts.vertex_input.setVertexBindingDescriptions(parts.bindings);
    parts.vertex_input.setVertexAttributeDescriptions(parts.attributes);

    parts.use_shader_interlock = state.features.support_shader_interlock && gxm_fragment_shader->is_frag_color_used();
    parts.with_raw_attachment = state.features.preserve_f16_nan_as_u16 && !parts.use_shader_interlock && record.color_base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16 && has_color_surface_data;

    parts.hints = hints;
    parts.fragment_hints = hints;
    parts.fragment_hints.raw_color_attachment_input = parts.with_raw_attachment && state.features.direct_fragcolor && gxm_fragment_shader->is_frag_color_used();

    parts.vertex_gxp = vertex_program_binding.program();
    parts.fragment_gxp = gxm_fragment_shader;
    parts.vertex_hash = vertex_program.hash;
    parts.fragment_hash = fragment_program.hash;
    parts.fragment_textures_used = static_cast<uint32_t>(fragment_program_binding.fragment_program->textures_used.to_ulong());
    parts.maskupdate = fragment_program_binding.is_maskupdate;
    parts.is_gamma_corrected = record.is_gamma_corrected;
    parts.has_casts = has_casts;
    parts.vertex_stores = hints.vertex_store_pass && shader::emulates_vertex_stores(*vertex_program_binding.program(), state.features);
    const vk::SpecializationInfo *fragment_spec = parts.vertex_stores ? nullptr : fragment_spec_info(gxm_fragment_shader, record.is_gamma_corrected, has_casts, state.features, record.near_clip);

    if (retrieve_modules) {
        const bool ready_only = cache_only && !with.translate;
        // the shaders another thread has translated for this draw
        if (!use_pipeline_libraries && !parts.vertex_stores) {
            std::string suffix;
            if (!with.vertex && build_registered)
                adopt_version_code(shader_cache_key(parts.vertex_gxp, vertex_program.hash, true, hints, state.features, suffix), 0, parts, true);
            if (!with.fragment)
                adopt_version_code(shader_cache_key(gxm_fragment_shader, fragment_program.hash, false, parts.fragment_hints, state.features, suffix), full_signature(parts.fragment_textures_used, parts.fragment_hints.fragment_textures), parts);
        }
        const vk::PipelineShaderStageCreateInfo vertex_shader = with.vertex
            ? vk::PipelineShaderStageCreateInfo{ .stage = vk::ShaderStageFlagBits::eVertex, .module = with.vertex, .pName = "main_vs" }
            : retrieve_shader(parts.vertex_gxp, vertex_program.hash, true, parts.maskupdate, mem, hints, false, false, ready_only);
        const vk::PipelineShaderStageCreateInfo fragment_shader = parts.vertex_stores || with.fragment || with.vertex
            ? vk::PipelineShaderStageCreateInfo{ .stage = vk::ShaderStageFlagBits::eFragment, .module = parts.vertex_stores ? vertex_store_fragment_module : with.fragment, .pName = "main_fs" }
            : retrieve_shader(gxm_fragment_shader, fragment_program.hash, false, parts.maskupdate, mem, parts.fragment_hints, record.is_gamma_corrected, has_casts, ready_only);
        if (cache_only && (!vertex_shader.module || !fragment_shader.module))
            return false;
        parts.shader_stages = { vertex_shader, fragment_shader };
    }
    // disable the fragment shader if gxm asks us to
    parts.is_fragment_disabled = !parts.vertex_stores && (record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED || gxm_fragment_shader->has_no_effect());
    parts.shader_stage_count = parts.is_fragment_disabled ? 1U : 2U;

    parts.input_assembly = vk::PipelineInputAssemblyStateCreateInfo{
        .topology = parts.vertex_stores ? vk::PrimitiveTopology::ePointList : translate_primitive(type)
    };

    parts.rasterizer = vk::PipelineRasterizationStateCreateInfo{
        .depthClampEnable = (enable_depth_clamp && state.physical_device_features.depthClamp && record.near_clip != NearClip::Gpu) ? VK_TRUE : VK_FALSE,
        .polygonMode = parts.vertex_stores ? vk::PolygonMode::eFill : translate_polygon_mode(record.front_polygon_mode),
        .cullMode = parts.vertex_stores ? vk::CullModeFlags() : translate_cull_mode(record.cull_mode),
        // front face is always counter clockwise
        .frontFace = vk::FrontFace::eCounterClockwise,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f
    };
    parts.multisampling = vk::PipelineMultisampleStateCreateInfo{
        .rasterizationSamples = vk::SampleCountFlagBits::e1
    };
    parts.ds_info = draw_depth_stencil_state(state, record, *gxm_fragment_shader);
    if (parts.vertex_stores)
        parts.ds_info = vk::PipelineDepthStencilStateCreateInfo{};

    parts.fragment_spec = fragment_spec;
    if (fragment_program.depth_mirror && !parts.vertex_stores && fragment_spec) {
        memcpy(parts.mirror_spec_data.data(), fragment_spec->pData, 2 * sizeof(uint32_t));
        parts.mirror_spec_data[2] = static_cast<uint32_t>(parts.ds_info.depthCompareOp);
        parts.mirror_spec_data[3] = parts.ds_info.depthWriteEnable;
        parts.mirror_spec_info = vk::SpecializationInfo{
            .mapEntryCount = static_cast<uint32_t>(std::size(frag_mirror_spec_entries)),
            .pMapEntries = frag_mirror_spec_entries,
            .dataSize = sizeof(parts.mirror_spec_data),
            .pData = parts.mirror_spec_data.data()
        };
        parts.fragment_spec = &parts.mirror_spec_info;
    }
    if (retrieve_modules && !parts.vertex_stores)
        parts.shader_stages[1].pSpecializationInfo = parts.fragment_spec;

    parts.color_blending = vk::PipelineColorBlendStateCreateInfo{};
    if (support_coherent_framebuffer_fetch)
        parts.color_blending.flags = vk::PipelineColorBlendStateCreateFlagBits::eRasterizationOrderAttachmentAccessEXT;

    const bool frag_has_no_output = gxm_fragment_shader->has_no_color_output();
    std::array<vk::PipelineColorBlendAttachmentState, 2> &blend_attachments = parts.blend_attachments;
    blend_attachments[1] = vk::PipelineColorBlendAttachmentState{
        .blendEnable = VK_FALSE,
        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA
    };
    if (parts.is_fragment_disabled || frag_has_no_output || parts.use_shader_interlock || parts.vertex_stores) {
        // The write mask must be empty as the lack of a fragment shader results in undefined values
        blend_attachments[0] = vk::PipelineColorBlendAttachmentState{
            .blendEnable = VK_FALSE,
            .colorWriteMask = vk::ColorComponentFlags()
        };
        blend_attachments[1].colorWriteMask = vk::ColorComponentFlags();
    } else {
        blend_attachments[0] = one_channel_blending(fragment_program.blending, hints.color_format);
    }
    // the stock Adreno driver drops a fragment program's buffer stores when the colour write mask is empty
    if (state.is_adreno_stock && !parts.is_fragment_disabled && !parts.vertex_stores && (gxm_fragment_shader->program_flags & SCE_GXM_PROGRAM_FLAG_BUFFER_STORE) && !blend_attachments[0].colorWriteMask) {
        const vk::Format store_draw_format = color::translate_format(record.color_base_format);
        if (state.physical_device.getFormatProperties(store_draw_format).optimalTilingFeatures & vk::FormatFeatureFlagBits::eColorAttachmentBlend) {
            blend_attachments[0] = vk::PipelineColorBlendAttachmentState{
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = vk::BlendFactor::eZero,
                .dstColorBlendFactor = vk::BlendFactor::eOne,
                .colorBlendOp = vk::BlendOp::eAdd,
                .srcAlphaBlendFactor = vk::BlendFactor::eZero,
                .dstAlphaBlendFactor = vk::BlendFactor::eOne,
                .alphaBlendOp = vk::BlendOp::eAdd,
                .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA
            };
        } else {
            LOG_WARN_ONCE("A program that stores to memory with colour writes off draws to a {} target: not supported on the stock Adreno driver, its stores are lost", vk::to_string(store_draw_format));
        }
    }
    parts.color_blending.attachmentCount = parts.with_raw_attachment ? 2 : 1;
    parts.color_blending.pAttachments = blend_attachments.data();

    parts.vertex_texture_count = vertex_program.texture_count;
    // the set of the pixel program's textures is the last one: draws may bind one the pipeline does not know
    parts.fragment_texture_count = parts.is_fragment_disabled || parts.vertex_stores ? 0 : fragment_program.texture_count;
    parts.layout = pipeline_layouts[vertex_program.texture_count][parts.fragment_texture_count];

    // all of these can be changed at any time using the vita graphics api (like opengl)
    // Because each one can take a lot of different values, it's better to set them as dynamic
    uint32_t dynamic_count = 0;
    for (const vk::DynamicState dynamic : { vk::DynamicState::eViewport, vk::DynamicState::eScissor, vk::DynamicState::eStencilCompareMask,
             vk::DynamicState::eStencilReference, vk::DynamicState::eStencilWriteMask, vk::DynamicState::eDepthBias })
        parts.dynamic_states[dynamic_count++] = dynamic;
    if (state.physical_device_features.wideLines)
        parts.dynamic_states[dynamic_count++] = vk::DynamicState::eLineWidth;
    // with pipeline libraries the cull and depth/stencil state is set at the draw so the parts do not depend on it
    if (state.dynamic_depth_stencil)
        for (const vk::DynamicState dynamic : { vk::DynamicState::eCullModeEXT, vk::DynamicState::eDepthWriteEnableEXT, vk::DynamicState::eDepthCompareOpEXT, vk::DynamicState::eStencilOpEXT })
            parts.dynamic_states[dynamic_count++] = dynamic;
    parts.dynamic_info = vk::PipelineDynamicStateCreateInfo{
        .dynamicStateCount = dynamic_count,
        .pDynamicStates = parts.dynamic_states.data()
    };

    // we still need to specify the viewport and scissor count even though they are dynamic
    parts.viewport = vk::PipelineViewportStateCreateInfo{
        .viewportCount = 1,
        .scissorCount = 1
    };
    parts.render_pass = render_pass;
    return true;
}

vk::Pipeline PipelineCache::compile_pipeline(SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool cache_only, const BuildWith &with) try {
    PipelineParts parts;
    compile_driver_ms = 0;
    if (!build_pipeline_parts(parts, type, render_pass, vertex_program_binding, fragment_program_binding, record, has_color_surface_data, hints, has_casts, mem, cache_only, true, with))
        return nullptr;
    const int64_t driver_start = steady_us();
    const VertexProgram &vertex_program = *vertex_program_binding.vertex_program;
    const VKFragmentProgram &fragment_program = *reinterpret_cast<VKFragmentProgram *>(
        fragment_program_binding.fragment_program.get());
    const vk::PipelineShaderStageCreateInfo &vertex_shader = parts.shader_stages[0];
    const vk::PipelineShaderStageCreateInfo &fragment_shader = parts.shader_stages[1];
    const vk::PipelineVertexInputStateCreateInfo &vertex_input = parts.vertex_input;
    const vk::PipelineInputAssemblyStateCreateInfo &input_assembly = parts.input_assembly;
    const vk::PipelineRasterizationStateCreateInfo &rasterizer = parts.rasterizer;
    const vk::PipelineMultisampleStateCreateInfo &multisampling = parts.multisampling;
    const vk::PipelineDepthStencilStateCreateInfo &ds_info = parts.ds_info;
    const std::array<vk::PipelineColorBlendAttachmentState, 2> &blend_attachments = parts.blend_attachments;
    const vk::PipelineColorBlendStateCreateInfo &color_blending = parts.color_blending;
    const vk::PipelineDynamicStateCreateInfo &dynamic_info = parts.dynamic_info;
    const shader::Hints &fragment_hints = parts.fragment_hints;
    const uint32_t shader_stage_count = parts.shader_stage_count;
    const bool is_fragment_disabled = parts.is_fragment_disabled;
    const bool use_shader_interlock = parts.use_shader_interlock;
    const bool with_raw_attachment = parts.with_raw_attachment;

    vk::GraphicsPipelineCreateInfo pipeline_info{
        .stageCount = shader_stage_count,
        .pStages = parts.shader_stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &parts.viewport,
        .pRasterizationState = &rasterizer,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &ds_info,
        .pColorBlendState = &color_blending,
        .pDynamicState = &dynamic_info,
        .layout = parts.layout,
        .renderPass = render_pass,
        .subpass = 0
    };

    // The stock Adreno driver can SIGSEGV inside createGraphicsPipeline
    // If the log ends on this line this exact vert/frag pair killed the driver's compiler
    if (state.is_adreno_stock && !cache_only)
        LOG_INFO("[PIPE] stock-Adreno: compiling pipeline vert={} frag={} ({})", hex_string(vertex_program.hash),
            hex_string(fragment_program.hash), is_fragment_disabled ? "frag-disabled" : "frag-enabled");

    // vulkan.hpp THROWS on an error result here, so a driver refusing the pipeline used to take
    // the whole emulator down before the check below could run. Some drivers (notably Mesa/Turnip)
    // also report an internal shader-compiler rejection as ErrorOutOfHostMemory rather than a
    // specific error.
    if (cache_only)
        pipeline_info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequiredEXT;
    try {
        const auto result = state.device.createGraphicsPipeline(with.cache ? with.cache : pipeline_cache, pipeline_info);
        compile_driver_ms = (steady_us() - driver_start) / 1000.0;
        if (result.result == vk::Result::ePipelineCompileRequiredEXT)
            // not in the driver cache
            return nullptr;
        if (result.result != vk::Result::eSuccess) {
            LOG_CRITICAL("Failed to create pipeline: {}", vk::to_string(result.result));
            return nullptr;
        }

        pipelines_created++;
        {
            constexpr bool log_pipeline_keys = false; // ~700 lines per run
            static std::atomic<uint32_t> pipekey_lines{ 0 };
            const uint32_t n = pipekey_lines.fetch_add(1, std::memory_order_relaxed);
            if (log_pipeline_keys && n < 4000) {
                const auto &sf = record.front_stencil_state_op;
                const auto &sb = record.back_stencil_state_op;
                LOG_INFO("[PIPEKEY] #{} vert={} frag={} blend={:016x} layout={:016x} prim={} fmt=0x{:x} cull={} two={} poly={} dfunc={} dwrite={} stF={}/{}/{}/{} stB={}/{}/{}/{} fmode={} fdis={} mask={} gamma={} rp=0x{:x}",
                    n, hex_string(vertex_program.hash).substr(0, 10), hex_string(fragment_program.hash).substr(0, 10),
                    fragment_program.blending_hash, vertex_program_binding.key_hash, static_cast<int>(type),
                    static_cast<uint32_t>(record.color_base_format), static_cast<int>(record.cull_mode), static_cast<int>(record.two_sided),
                    static_cast<int>(record.front_polygon_mode), static_cast<int>(record.front_depth_func), static_cast<int>(record.front_depth_write_mode),
                    static_cast<int>(sf.func), static_cast<int>(sf.stencil_fail), static_cast<int>(sf.depth_fail), static_cast<int>(sf.depth_pass),
                    static_cast<int>(sb.func), static_cast<int>(sb.stencil_fail), static_cast<int>(sb.depth_fail), static_cast<int>(sb.depth_pass),
                    static_cast<int>(record.front_side_fragment_program_mode), is_fragment_disabled ? 1 : 0,
                    record.is_maskupdate ? 1 : 0, record.is_gamma_corrected ? 1 : 0,
                    std::bit_cast<uint64_t>(static_cast<VkRenderPass>(render_pass)));
            }
        }
        return result.value;
    } catch (const vk::SystemError &err) {
        const uint32_t failure_index = pipelines_failed++;
        LOG_CRITICAL("Failed to create pipeline #{} ({} succeeded so far): {}", failure_index,
            pipelines_created.load(), err.what());
        LOG_CRITICAL("  vert shader: {}", hex_string(vertex_program.hash));
        LOG_CRITICAL("  frag shader: {} (fragment {})", hex_string(fragment_program.hash),
            is_fragment_disabled ? "disabled" : "enabled");
        LOG_CRITICAL("  colour base format: 0x{:X} raw_attachment: {} raw_input: {} shader_interlock: {} blend: {} attachments: {}",
            static_cast<uint32_t>(record.color_base_format), with_raw_attachment, fragment_hints.raw_color_attachment_input, use_shader_interlock,
            static_cast<bool>(fragment_program.blending.blendEnable), color_blending.attachmentCount);

        // Dump absolutely everything for the first few failures. Anything less means another
        // round trip, and the state that gets left out is always the state that mattered.
        if (failures_dumped++ < max_failures_dumped) {
            std::string render_pass_desc;
            {
                std::lock_guard<std::mutex> guard(diagnostics_mutex);
                auto it = render_pass_descriptions.find(std::bit_cast<uint64_t>(static_cast<VkRenderPass>(render_pass)));
                render_pass_desc = (it == render_pass_descriptions.end()) ? "<unknown render pass>" : it->second;
            }

            LOG_CRITICAL("=== FULL PIPELINE DUMP (failure #{}) ===", failure_index);
            LOG_CRITICAL("  render pass: {}", render_pass_desc);
            LOG_CRITICAL("  support_coherent_framebuffer_fetch: {} colour blend flags: 0x{:X}",
                support_coherent_framebuffer_fetch,
                static_cast<uint32_t>(static_cast<VkPipelineColorBlendStateCreateFlags>(color_blending.flags)));
            LOG_CRITICAL("  stages: {} (vertex entry main_vs, fragment entry main_fs) vert_spec_info: {} frag_spec_info: {}",
                shader_stage_count, static_cast<bool>(vertex_shader.pSpecializationInfo),
                static_cast<bool>(fragment_shader.pSpecializationInfo));
            LOG_CRITICAL("  pipeline layout: vertex_textures={} fragment_textures={}",
                vertex_program.texture_count, fragment_program.texture_count);
            LOG_CRITICAL("  input assembly: topology={} primitive_restart={}",
                vk::to_string(input_assembly.topology), static_cast<bool>(input_assembly.primitiveRestartEnable));
            LOG_CRITICAL("  rasterizer: depth_clamp={} discard={} polygon={} cull={} front_face={} depth_bias={} line_width={}",
                static_cast<bool>(rasterizer.depthClampEnable), static_cast<bool>(rasterizer.rasterizerDiscardEnable),
                vk::to_string(rasterizer.polygonMode), vk::to_string(rasterizer.cullMode),
                vk::to_string(rasterizer.frontFace), static_cast<bool>(rasterizer.depthBiasEnable), rasterizer.lineWidth);
            LOG_CRITICAL("  multisample: samples={} sample_shading={}",
                vk::to_string(multisampling.rasterizationSamples), static_cast<bool>(multisampling.sampleShadingEnable));
            LOG_CRITICAL("  depth/stencil: test={} write={} compare={} stencil_test={} front(fail={} pass={} depth_fail={} cmp={}) back(fail={} pass={} depth_fail={} cmp={})",
                static_cast<bool>(ds_info.depthTestEnable), static_cast<bool>(ds_info.depthWriteEnable),
                vk::to_string(ds_info.depthCompareOp), static_cast<bool>(ds_info.stencilTestEnable),
                vk::to_string(ds_info.front.failOp), vk::to_string(ds_info.front.passOp),
                vk::to_string(ds_info.front.depthFailOp), vk::to_string(ds_info.front.compareOp),
                vk::to_string(ds_info.back.failOp), vk::to_string(ds_info.back.passOp),
                vk::to_string(ds_info.back.depthFailOp), vk::to_string(ds_info.back.compareOp));
            for (uint32_t att = 0; att < color_blending.attachmentCount; att++) {
                const auto &b = blend_attachments[att];
                LOG_CRITICAL("  blend[{}]: enable={} colour(src={} dst={} op={}) alpha(src={} dst={} op={}) write_mask=0x{:X}",
                    att, static_cast<bool>(b.blendEnable), vk::to_string(b.srcColorBlendFactor),
                    vk::to_string(b.dstColorBlendFactor), vk::to_string(b.colorBlendOp),
                    vk::to_string(b.srcAlphaBlendFactor), vk::to_string(b.dstAlphaBlendFactor),
                    vk::to_string(b.alphaBlendOp), static_cast<uint32_t>(static_cast<VkColorComponentFlags>(b.colorWriteMask)));
            }
            std::string dyn;
            for (uint32_t d = 0; d < dynamic_info.dynamicStateCount; d++)
                dyn += (dyn.empty() ? "" : ", ") + vk::to_string(dynamic_info.pDynamicStates[d]);
            LOG_CRITICAL("  dynamic states ({}): {}", dynamic_info.dynamicStateCount, dyn);
            LOG_CRITICAL("  vertex input: {} bindings, {} attributes",
                vertex_input.vertexBindingDescriptionCount, vertex_input.vertexAttributeDescriptionCount);
            for (uint32_t b = 0; b < vertex_input.vertexBindingDescriptionCount; b++) {
                const auto &bd = vertex_input.pVertexBindingDescriptions[b];
                LOG_CRITICAL("    binding {}: stride={} rate={}", bd.binding, bd.stride, vk::to_string(bd.inputRate));
            }
            for (uint32_t a = 0; a < vertex_input.vertexAttributeDescriptionCount; a++) {
                const auto &ad = vertex_input.pVertexAttributeDescriptions[a];
                LOG_CRITICAL("    attribute loc={} binding={} format={} offset={}", ad.location, ad.binding,
                    vk::to_string(ad.format), ad.offset);
            }
            LOG_CRITICAL("  VERTEX SHADER {}\n      {}", hex_string(vertex_program.hash), describe_shader(vertex_program.hash));
            LOG_CRITICAL("  FRAGMENT SHADER {}\n      {}", hex_string(fragment_program.hash), describe_shader(fragment_program.hash));
            LOG_CRITICAL("  spv files live in: {}", state.shaders_path.string());
            LOG_CRITICAL("=== END PIPELINE DUMP ===");

            // and now find out which single piece of state the driver is objecting to
            bisect_pipeline_failure(pipeline_info);
        }
        return nullptr;
    }
} catch (const std::exception &error) {
    LOG_ERROR("Failed to compile pipeline: {}", error.what());
    return nullptr;
}

// Recreate the same pipeline several times, each time with one aspect neutralised, and report
// which variants the driver accepts. Whatever change makes it succeed is the cause.
void PipelineCache::bisect_pipeline_failure(const vk::GraphicsPipelineCreateInfo &failing_info) {
    LOG_CRITICAL("=== PIPELINE KNOCKOUT BISECT: retrying with individual state neutralised ===");

    auto attempt = [&](const char *what, const vk::GraphicsPipelineCreateInfo &info) {
        try {
            const auto res = state.device.createGraphicsPipeline(pipeline_cache, info);
            if (res.result == vk::Result::eSuccess) {
                LOG_CRITICAL("  [OK  ] {}", what);
                state.device.destroyPipeline(res.value);
            } else {
                LOG_CRITICAL("  [FAIL] {} -> {}", what, vk::to_string(res.result));
            }
        } catch (const vk::SystemError &e) {
            LOG_CRITICAL("  [FAIL] {} -> {}", what, e.what());
        }
    };

    // 1. vertex stage only: isolates "is the vertex shader itself acceptable?"
    {
        vk::GraphicsPipelineCreateInfo info = failing_info;
        vk::PipelineRasterizationStateCreateInfo raster = *failing_info.pRasterizationState;
        raster.rasterizerDiscardEnable = VK_TRUE;
        info.stageCount = 1;
        info.pRasterizationState = &raster;
        attempt("vertex stage only (rasterizer discard)", info);
    }

    // 2. colour blend flags flipped: tests the rasterization-order-attachment-access match
    {
        vk::PipelineColorBlendStateCreateInfo blend = *failing_info.pColorBlendState;
        blend.flags ^= vk::PipelineColorBlendStateCreateFlagBits::eRasterizationOrderAttachmentAccessEXT;
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pColorBlendState = &blend;
        attempt(fmt::format("colour blend flags toggled to 0x{:X}",
                    static_cast<uint32_t>(static_cast<VkPipelineColorBlendStateCreateFlags>(blend.flags)))
                    .c_str(),
            info);
    }

    // 3. no blending at all, full write mask
    {
        vk::PipelineColorBlendAttachmentState plain{
            .blendEnable = VK_FALSE,
            .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG
                | vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA
        };
        std::array<vk::PipelineColorBlendAttachmentState, 2> plains{ plain, plain };
        vk::PipelineColorBlendStateCreateInfo blend = *failing_info.pColorBlendState;
        blend.pAttachments = plains.data();
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pColorBlendState = &blend;
        attempt("blending disabled", info);
    }

    // 4. default rasterization state
    {
        const vk::PipelineRasterizationStateCreateInfo raster{ .lineWidth = 1.0f };
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pRasterizationState = &raster;
        attempt("default rasterization state", info);
    }

    // 5. depth and stencil tests off
    {
        const vk::PipelineDepthStencilStateCreateInfo ds{};
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pDepthStencilState = &ds;
        attempt("depth/stencil tests disabled", info);
    }

    // 6. no dynamic state (static viewport and scissor instead)
    {
        const vk::Viewport vp{ .width = 1.0f, .height = 1.0f, .maxDepth = 1.0f };
        const vk::Rect2D sc{ .extent = { 1, 1 } };
        vk::PipelineViewportStateCreateInfo viewport{};
        viewport.setViewports(vp);
        viewport.setScissors(sc);
        vk::PipelineRasterizationStateCreateInfo raster = *failing_info.pRasterizationState;
        raster.depthBiasEnable = VK_FALSE;
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pDynamicState = nullptr;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        attempt("no dynamic state (static viewport/scissor, no depth bias)", info);
    }

    // 7. empty vertex input
    {
        const vk::PipelineVertexInputStateCreateInfo vertex_input{};
        vk::GraphicsPipelineCreateInfo info = failing_info;
        info.pVertexInputState = &vertex_input;
        attempt("empty vertex input state", info);
    }

    LOG_CRITICAL("=== END KNOCKOUT BISECT ===");
}

uint64_t PipelineCache::render_pass_class(vk::RenderPass render_pass) {
    std::lock_guard<std::mutex> guard(render_pass_class_mutex);
    const auto found = render_pass_classes.find(std::bit_cast<uint64_t>(static_cast<VkRenderPass>(render_pass)));
    return found == render_pass_classes.end() ? 0 : found->second;
}

vk::Pipeline PipelineCache::create_library_part(LibraryPart part, PipelineParts &parts, MemState &mem) {
    vk::GraphicsPipelineLibraryCreateInfoEXT library_info{};
    vk::GraphicsPipelineCreateInfo pipeline_info{
        .pNext = &library_info,
        .flags = vk::PipelineCreateFlagBits::eLibraryKHR | vk::PipelineCreateFlagBits::eRetainLinkTimeOptimizationInfoEXT,
        .pDynamicState = &parts.dynamic_info,
    };
    vk::PipelineShaderStageCreateInfo stage{};
    switch (part) {
    case LIBRARY_VERTEX_INPUT:
        library_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eVertexInputInterface;
        pipeline_info.pVertexInputState = &parts.vertex_input;
        pipeline_info.pInputAssemblyState = &parts.input_assembly;
        break;
    case LIBRARY_PRE_RASTERIZATION:
        stage = retrieve_shader(parts.vertex_gxp, parts.vertex_hash, true, parts.maskupdate, mem, parts.hints);
        if (!stage.module)
            return nullptr;
        // the stock Adreno driver can SIGSEGV while compiling so if the log ends on this line this shader killed it
        if (state.is_adreno_stock)
            LOG_INFO("[PIPE] stock-Adreno: compiling vertex part vert={}", hex_string(parts.vertex_hash));
        library_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;
        pipeline_info.stageCount = 1;
        pipeline_info.pStages = &stage;
        pipeline_info.pViewportState = &parts.viewport;
        pipeline_info.pRasterizationState = &parts.rasterizer;
        pipeline_info.layout = vertex_library_layouts[parts.vertex_texture_count];
        pipeline_info.renderPass = parts.render_pass;
        break;
    case LIBRARY_FRAGMENT_SHADER:
        if (!parts.is_fragment_disabled) {
            // a version of a format-dependent shader brings its own module
            stage = parts.fragment_module
                ? vk::PipelineShaderStageCreateInfo{ .stage = vk::ShaderStageFlagBits::eFragment, .module = parts.fragment_module, .pName = "main_fs" }
                : retrieve_shader(parts.fragment_gxp, parts.fragment_hash, false, parts.maskupdate, mem, parts.fragment_hints, parts.is_gamma_corrected, parts.has_casts);
            if (!stage.module)
                return nullptr;
            stage.pSpecializationInfo = parts.fragment_spec;
            pipeline_info.stageCount = 1;
            pipeline_info.pStages = &stage;
        }
        if (state.is_adreno_stock)
            LOG_INFO("[PIPE] stock-Adreno: compiling fragment part frag={} ({})", hex_string(parts.fragment_hash), parts.is_fragment_disabled ? "frag-disabled" : "frag-enabled");
        library_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader;
        pipeline_info.pMultisampleState = &parts.multisampling;
        pipeline_info.pDepthStencilState = &parts.ds_info;
        pipeline_info.layout = fragment_library_layouts[parts.fragment_texture_count];
        pipeline_info.renderPass = parts.render_pass;
        break;
    case LIBRARY_FRAGMENT_OUTPUT:
        library_info.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentOutputInterface;
        pipeline_info.pColorBlendState = &parts.color_blending;
        pipeline_info.pMultisampleState = &parts.multisampling;
        pipeline_info.renderPass = parts.render_pass;
        break;
    default:
        return nullptr;
    }
    const auto result = state.device.createGraphicsPipeline(pipeline_cache, pipeline_info);
    if (result.result != vk::Result::eSuccess) {
        LOG_ERROR("[GPL] the driver refused a {} part: {}", part_names[part], vk::to_string(result.result));
        return nullptr;
    }
    return result.value;
}

bool PipelineCache::library_present(LibraryPart part, uint64_t key) {
    std::lock_guard<std::mutex> guard(library_mutex);
    return libraries[part].find(key) != libraries[part].end();
}

int PipelineCache::library_state(LibraryPart part, uint64_t key) {
    std::lock_guard<std::mutex> guard(library_mutex);
    const auto found = libraries[part].find(key);
    if (found == libraries[part].end())
        return 0;
    return found->second == std::bit_cast<vk::Pipeline, uint64_t>(~0ULL) ? 1 : 2;
}

vk::Pipeline PipelineCache::library_part(LibraryPart part, uint64_t key, PipelineParts &parts, MemState &mem) {
    const vk::Pipeline part_building = std::bit_cast<vk::Pipeline, uint64_t>(~0ULL);
    const vk::Pipeline part_failed = std::bit_cast<vk::Pipeline, uint64_t>(~1ULL);
    vk::Pipeline *slot;
    {
        std::unique_lock<std::mutex> lock(library_mutex);
        auto [found, inserted] = libraries[part].insert({ key, part_building });
        slot = &found->second;
        if (!inserted) {
            // built already or is being built by another thread
            library_built.wait(lock, [&] { return *slot != part_building; });
            if (*slot == part_failed)
                return nullptr;
            return *slot;
        }
    }
    vk::Pipeline built;
    try {
        built = create_library_part(part, parts, mem);
    } catch (const std::exception &error) {
        LOG_ERROR("[GPL] could not build a {} part: {}", part_names[part], error.what());
    }
    {
        std::lock_guard<std::mutex> lock(library_mutex);
        *slot = built ? built : part_failed;
    }
    library_built.notify_all();
    return built;
}

std::array<uint64_t, PipelineCache::LIBRARY_PART_COUNT> PipelineCache::library_part_keys(const PipelineParts &parts, uint64_t pass_class) {
    std::string suffix;
    const Sha256Hash vertex_shader = shader_cache_key(parts.vertex_gxp, parts.vertex_hash, true, parts.hints, state.features, suffix);

    PartKey vertex_input_key;
    for (const vk::VertexInputBindingDescription &binding : parts.bindings)
        vertex_input_key.add(binding.binding).add(binding.stride).add(binding.inputRate);
    for (const vk::VertexInputAttributeDescription &attribute : parts.attributes)
        vertex_input_key.add(attribute.location).add(attribute.binding).add(attribute.format).add(attribute.offset);
    vertex_input_key.add(parts.input_assembly.topology).add(parts.input_assembly.primitiveRestartEnable);

    const bool state_is_dynamic = state.dynamic_depth_stencil;
    const vk::PipelineRasterizationStateCreateInfo &raster = parts.rasterizer;
    PartKey vertex_key;
    vertex_key.add(vertex_shader).add(raster.depthClampEnable).add(raster.rasterizerDiscardEnable).add(raster.polygonMode);
    vertex_key.add(state_is_dynamic ? 0U : static_cast<VkCullModeFlags>(raster.cullMode)).add(raster.frontFace).add(raster.depthBiasEnable).add(raster.lineWidth);
    vertex_key.add(parts.vertex_texture_count).add(pass_class);

    PartKey output_key;
    output_key.add(static_cast<VkPipelineColorBlendStateCreateFlags>(parts.color_blending.flags)).add(parts.color_blending.logicOpEnable).add(parts.color_blending.attachmentCount);
    for (uint32_t i = 0; i < parts.color_blending.attachmentCount; i++) {
        const vk::PipelineColorBlendAttachmentState &blend = parts.blend_attachments[i];
        output_key.add(blend.blendEnable).add(blend.srcColorBlendFactor).add(blend.dstColorBlendFactor).add(blend.colorBlendOp);
        output_key.add(blend.srcAlphaBlendFactor).add(blend.dstAlphaBlendFactor).add(blend.alphaBlendOp).add(static_cast<VkColorComponentFlags>(blend.colorWriteMask));
    }
    output_key.add(parts.multisampling.rasterizationSamples).add(pass_class);

    std::array<uint64_t, LIBRARY_PART_COUNT> keys{};
    keys[LIBRARY_VERTEX_INPUT] = vertex_input_key.hash();
    keys[LIBRARY_PRE_RASTERIZATION] = vertex_key.hash();
    keys[LIBRARY_FRAGMENT_SHADER] = fragment_key_of(parts, pass_class);
    keys[LIBRARY_FRAGMENT_OUTPUT] = output_key.hash();
    return keys;
}

bool PipelineCache::build_library_parts(PipelineParts &parts, std::array<vk::Pipeline, LIBRARY_PART_COUNT> &part_pipelines, MemState &mem, bool from_warm, bool vertex_only, bool urgent) {
    const uint64_t pass_class = render_pass_class(parts.render_pass);
    if (pass_class == 0)
        return false;
    const std::array<uint64_t, LIBRARY_PART_COUNT> keys = library_part_keys(parts, pass_class);

    // these two compile no shader
    part_pipelines[LIBRARY_VERTEX_INPUT] = library_part(LIBRARY_VERTEX_INPUT, keys[LIBRARY_VERTEX_INPUT], parts, mem);
    if (vertex_only) {
        part_pipelines[LIBRARY_PRE_RASTERIZATION] = library_part(LIBRARY_PRE_RASTERIZATION, keys[LIBRARY_PRE_RASTERIZATION], parts, mem);
        return static_cast<bool>(part_pipelines[LIBRARY_PRE_RASTERIZATION]);
    }
    part_pipelines[LIBRARY_FRAGMENT_OUTPUT] = library_part(LIBRARY_FRAGMENT_OUTPUT, keys[LIBRARY_FRAGMENT_OUTPUT], parts, mem);

    // a draw that needs both shader parts compiles them at the same time
    const uint64_t vertex_part_key = keys[LIBRARY_PRE_RASTERIZATION];
    const uint64_t fragment_part_key = keys[LIBRARY_FRAGMENT_SHADER];
    // the first draw of a fragment shader whose code depends on texture formats can take a version built beforehand
    if (!from_warm && !parts.is_fragment_disabled && !library_present(LIBRARY_FRAGMENT_SHADER, fragment_part_key))
        adopt_format_version(parts, pass_class, fragment_part_key, mem, true);
    // a draw, or the warm job of a draw the game has issued builds a missing fragment part while it waits for or builds the vertex part
    std::future<vk::Pipeline> fragment_part;
    if ((!from_warm || urgent) && library_state(LIBRARY_FRAGMENT_SHADER, fragment_part_key) == 0 && library_state(LIBRARY_PRE_RASTERIZATION, vertex_part_key) != 2)
        fragment_part = std::async(std::launch::async, [&] { return library_part(LIBRARY_FRAGMENT_SHADER, fragment_part_key, parts, mem); });
    part_pipelines[LIBRARY_PRE_RASTERIZATION] = library_part(LIBRARY_PRE_RASTERIZATION, vertex_part_key, parts, mem);
    part_pipelines[LIBRARY_FRAGMENT_SHADER] = fragment_part.valid() ? fragment_part.get() : library_part(LIBRARY_FRAGMENT_SHADER, fragment_part_key, parts, mem);

    return std::all_of(part_pipelines.begin(), part_pipelines.end(), [](vk::Pipeline built) { return static_cast<bool>(built); });
}

bool PipelineCache::library_parts_ready(SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem) try {
    PipelineParts parts;
    if (!build_pipeline_parts(parts, type, render_pass, vertex_program_binding, fragment_program_binding, record, has_color_surface_data, hints, has_casts, mem, false, false))
        return false;
    const uint64_t pass_class = render_pass_class(render_pass);
    if (pass_class == 0)
        return false;
    const std::array<uint64_t, LIBRARY_PART_COUNT> keys = library_part_keys(parts, pass_class);
    if (!parts.is_fragment_disabled && !library_present(LIBRARY_FRAGMENT_SHADER, keys[LIBRARY_FRAGMENT_SHADER]))
        adopt_format_version(parts, pass_class, keys[LIBRARY_FRAGMENT_SHADER], mem, false);
    for (uint32_t part = 0; part < LIBRARY_PART_COUNT; part++)
        if (library_state(static_cast<LibraryPart>(part), keys[part]) != 2)
            return false;
    return true;
} catch (const std::exception &error) {
    LOG_ERROR("[GPL] checking the parts of a pipeline failed: {}", error.what());
    return false;
}

vk::Pipeline PipelineCache::link_pipeline(uint64_t key, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem) try {
    PipelineParts parts;
    if (!build_pipeline_parts(parts, type, render_pass, vertex_program_binding, fragment_program_binding, record, has_color_surface_data, hints, has_casts, mem, false, false))
        return nullptr;
    std::array<vk::Pipeline, LIBRARY_PART_COUNT> part_pipelines{};
    if (!build_library_parts(parts, part_pipelines, mem, false, false))
        return nullptr;

    const vk::PipelineLibraryCreateInfoKHR link_info{
        .libraryCount = LIBRARY_PART_COUNT,
        .pLibraries = part_pipelines.data()
    };
    const vk::GraphicsPipelineCreateInfo pipeline_info{
        .pNext = &link_info,
        .pDynamicState = &parts.dynamic_info,
        .layout = parts.layout,
        .renderPass = render_pass,
        .subpass = 0
    };
    const auto result = state.device.createGraphicsPipeline(pipeline_cache, pipeline_info);
    if (result.result != vk::Result::eSuccess) {
        LOG_ERROR("[GPL] the driver refused to link a pipeline: {}", vk::to_string(result.result));
        return nullptr;
    }
    pipelines_created++;
    optimize_queue.enqueue(new OptimizeRequest{
        .key = key,
        .fast = result.value,
        .parts = part_pipelines,
        .layout = parts.layout,
        .render_pass = render_pass,
        .dynamic_states = parts.dynamic_states,
        .dynamic_state_count = parts.dynamic_info.dynamicStateCount,
        .vertex_hash = parts.vertex_hash,
        .fragment_hash = parts.fragment_hash,
    });
    return result.value;
} catch (const std::exception &error) {
    LOG_ERROR("[GPL] linking a pipeline failed: {}", error.what());
    return nullptr;
}

void PipelineCache::optimize_thread_main() {
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
#endif
    uint32_t failures = 0;
    while (true) {
        OptimizeRequest *request = nullptr;
        optimize_queue.wait_dequeue(request);
        if (!request)
            break;
        // the optimised link waits until no new pipeline has appeared for two seconds so it does not compete with a burst of compiles
        while (!optimize_stopping && steady_ms() - last_new_pipeline_ms.load() < 2000)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!optimize_stopping) {
            try {
                const vk::PipelineLibraryCreateInfoKHR link_info{
                    .libraryCount = LIBRARY_PART_COUNT,
                    .pLibraries = request->parts.data()
                };
                const vk::PipelineDynamicStateCreateInfo dynamic_info{
                    .dynamicStateCount = request->dynamic_state_count,
                    .pDynamicStates = request->dynamic_states.data()
                };
                const vk::GraphicsPipelineCreateInfo pipeline_info{
                    .pNext = &link_info,
                    .flags = vk::PipelineCreateFlagBits::eLinkTimeOptimizationEXT,
                    .pDynamicState = &dynamic_info,
                    .layout = request->layout,
                    .renderPass = request->render_pass,
                    .subpass = 0
                };
                if (state.is_adreno_stock)
                    LOG_INFO("[PIPE] stock-Adreno: optimising pipeline vert={} frag={}", hex_string(request->vertex_hash), hex_string(request->fragment_hash));
                const auto result = state.device.createGraphicsPipeline(pipeline_cache, pipeline_info);
                if (result.result == vk::Result::eSuccess) {
                    optimized_ready.enqueue(OptimizedPipeline{ request->key, request->fast, result.value });
                    next_pipeline_cache_save = now_s() + pipeline_cache_save_delay;
                }
            } catch (const std::exception &error) {
                if (failures++ < 8)
                    LOG_ERROR("[GPL] optimising a linked pipeline failed: {}", error.what());
            }
        }
        delete request;
    }
}

void PipelineCache::stop_optimize_thread() {
    if (!optimize_thread.joinable())
        return;
    optimize_stopping = true;
    optimize_queue.enqueue(nullptr);
    optimize_thread.join();
    OptimizeRequest *request;
    while (optimize_queue.try_dequeue(request))
        delete request;
    optimize_stopping = false;
}

void PipelineCache::apply_optimized_pipelines() {
    OptimizedPipeline done;
    while (optimized_ready.try_dequeue(done)) {
        auto found = pipelines.find(done.key);
        if (found != pipelines.end() && found->second == done.fast) {
            found->second = done.optimized;
            retired_pipelines.push_back(done.fast);
        } else {
            retired_pipelines.push_back(done.optimized);
        }
    }
}

void PipelineCache::note_draw_record(const GxmRecordState &record) {
    if (record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
        return;
    std::vector<uint8_t> data(record_pipeline_len);
    memcpy(data.data(), &record, record_pipeline_len);
    const auto zero = [&](const auto &field) {
        const size_t offset = reinterpret_cast<const uint8_t *>(&field) - reinterpret_cast<const uint8_t *>(&record);
        memset(data.data() + offset, 0, sizeof(field));
    };
    zero(record.vertex_program_hash);
    zero(record.fragment_program_hash);
    zero(record.color_base_format);
    const uint64_t state_hash = XXH3_64bits(data.data(), data.size());
    auto found = draw_record_counts.find(state_hash);
    if (found == draw_record_counts.end()) {
        if (draw_record_counts.size() >= 4096)
            return;
        found = draw_record_counts.emplace(state_hash, std::make_pair(std::move(data), 0U)).first;
    }
    if (++found->second.second > warm_record_count) {
        warm_record_count = found->second.second;
        std::lock_guard<std::mutex> guard(warm_mutex);
        warm_record = found->second.first;
    }
}

// the notice on the screen counts the shaders a picture had to wait for, and those it was drawn without
static void count_if_held_up(State &state, int64_t start_us) {
    if (steady_us() - start_us >= 5000)
        state.shaders_count_compiled++;
}

vk::Pipeline PipelineCache::retrieve_pipeline(VKContext &context, SceGxmPrimitiveType &type, bool consider_for_async, MemState &mem, bool vertex_store_pass) {
    const GxmRecordState &record = context.record;
    if (use_pipeline_libraries)
        apply_optimized_pipelines();
    if (counted_frame != state.frame_timestamp) {
        pipelines_in_picture = counted_pipelines;
        last_picture_ms = steady_ms();
        counted_frame = state.frame_timestamp;
        counted_pipelines = 0;
    }
    counted_pipelines++;
    uint64_t key = hash_pipeline_record(record);
    uint64_t raw_key = XXH3_64bits(&record, record_pipeline_len);

    // add the hash of the blending
    const std::shared_ptr<ProgramBinding> &fragment_program_binding = record.fragment_program_binding;
    const VKFragmentProgram &fragment_program = *reinterpret_cast<VKFragmentProgram *>(
        fragment_program_binding->fragment_program.get());
    const SceGxmProgram *key_fragment_gxp = fragment_program_binding->program();
    // without its pixel shader a draw takes only the render pass from the pixel program
    const bool no_pixel_shader = record.front_side_fragment_program_mode == SCE_GXM_FRAGMENT_PROGRAM_DISABLED;
    if (!no_pixel_shader)
        key ^= fragment_program.blending_hash;
    else if (key_fragment_gxp->is_frag_color_used())
        key ^= 0x94D049BB133111EBull;
    raw_key ^= fragment_program.blending_hash;

    // add the hash of the attribute and stream layout
    const std::shared_ptr<ProgramBinding> &vertex_program_binding = record.vertex_program_binding;
    key ^= vertex_program_binding->key_hash;
    raw_key ^= vertex_program_binding->key_hash;

    // and also add the primitive type
    key ^= static_cast<uint64_t>(type);
    raw_key ^= static_cast<uint64_t>(type);

    uint64_t variant_bits = 0;
    if (key_fragment_gxp && key_fragment_gxp->is_native_color() && fragment_program.output_register_format != SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED)
        variant_bits |= static_cast<uint64_t>(fragment_program.output_register_format) << 56;
    const int key_one_channel = gxm::one_channel_source_component(record.color_surface.colorFormat);
    if (key_one_channel > 0)
        variant_bits |= static_cast<uint64_t>(key_one_channel) << 48;
    if (!no_pixel_shader)
        key ^= variant_bits;
    raw_key ^= variant_bits;
    if (vertex_store_pass) {
        key ^= 0x9E3779B97F4A7C15ull;
        raw_key ^= 0x9E3779B97F4A7C15ull;
    }

    const uint32_t cast_units = context.curr_frag_ublock.cast_sampler_bits | context.curr_frag_ublock.cast_phase_bits | context.curr_frag_ublock.raw_cast_bits;
    const bool has_casts = (cast_units & fragment_program_binding->fragment_program->textures_used.to_ulong()) != 0;
    if (has_casts) {
        if (!no_pixel_shader)
            key ^= 0xC2B2AE3D27D4EB4Full;
        raw_key ^= 0xC2B2AE3D27D4EB4Full;
    }

    // can't use constexpr because of apple clang...
    const vk::Pipeline pipeline_compiling = std::bit_cast<vk::Pipeline, uint64_t>(~0ULL);
    // a pipeline the driver refused: remembered so we don't recompile (and re-log) it on every
    // single draw, which turns one rejected pipeline into a freeze and a gigabyte of log
    const vk::Pipeline pipeline_failed = std::bit_cast<vk::Pipeline, uint64_t>(~1ULL);
    // if the pipeline is in the pipeline cache, we can expect its creation time to be almost instantaneous
    bool already_in_cache = false;
    // a draw that cannot be skipped links a pipeline a worker has queued itself rather than wait behind the worker's queue
    bool took_over = false;

    auto it = pipelines.find(key);
    if (it != pipelines.end()) {
        if (it->second != nullptr) {
            if (it->second == pipeline_failed)
                return nullptr;
            if (raw_pipeline_keys_seen.insert(raw_key).second)
                state.pipelines_redundant_avoided++;
            if (it->second == pipeline_compiling) {
                // a worker is compiling it for an earlier draw
                if (!use_async_compilation || consider_for_async)
                    return nullptr;
                if (!use_pipeline_libraries || vertex_store_pass) {
                    while (it->second == pipeline_compiling)
                        std::this_thread::yield();
                    return it->second == pipeline_failed ? nullptr : it->second;
                }
                took_over = true;
            } else {
                return it->second;
            }
        } else {
            already_in_cache = true;
        }
    } else {
        // the pipeline hash was not in the cache;
        it = pipelines.insert({ key, pipeline_compiling }).first;
    }
    raw_pipeline_keys_seen.insert(raw_key);

    // get the correct renderpass here
    const SceGxmProgram *gxm_fragment_shader = fragment_program_binding->program();
    const bool use_shader_interlock = state.features.support_shader_interlock && gxm_fragment_shader->is_frag_color_used();
    const vk::RenderPass render_pass = use_shader_interlock ? context.current_shader_interlock_pass : context.current_render_pass;

    // the warm threads learn from it which draw states new pipelines use
    const WarmState draw_state{
        .color_format = static_cast<uint32_t>(record.color_surface.colorFormat),
        .raw = state.features.preserve_f16_nan_as_u16 && !use_shader_interlock && record.color_base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16 && static_cast<bool>(record.color_surface.data),
        .casts = has_casts,
        // the parts of a linked pipeline follow warm_record instead
        .near_clip_test = use_pipeline_libraries || record.near_clip == NearClip::FragmentTest,
        .gamma = !use_pipeline_libraries && record.is_gamma_corrected,
        .render_pass = context.current_render_pass,
        .interlock_render_pass = context.current_shader_interlock_pass,
    };
    note_draw_state(draw_state);
    const uint64_t draw_pair = warm_pair_key(vertex_program_binding->vertex_program->hash, fragment_program.hash, fragment_program.output_register_format);
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        pairs_drawn.insert(draw_pair);
    }
    // update the shader hints
    context.shader_hints.color_format = record.color_surface.colorFormat;
    context.shader_hints.attributes = &vertex_program_binding->attributes;
    context.shader_hints.vertex_store_pass = vertex_store_pass;
    context.shader_hints.output_register_format = fragment_program_binding->fragment_program
        ? fragment_program_binding->fragment_program->output_register_format
        : SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED;
    // what a warm thread may be building for this draw right now
    std::array<uint64_t, 2> ahead_keys{};
    if (!use_pipeline_libraries && !vertex_store_pass && record.front_side_fragment_program_mode != SCE_GXM_FRAGMENT_PROGRAM_DISABLED)
        ahead_keys = { build_ahead_key(draw_pair, draw_state.key(), 0),
            build_ahead_key(draw_pair, draw_state.key(), full_signature(static_cast<uint32_t>(fragment_program.textures_used.to_ulong()), context.shader_hints.fragment_textures)) };
    // a native-colour program's register format has to agree with the surface it is drawn to
    if (gxm::LOG_FRAGOUT && context.shader_hints.output_register_format != SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED) {
        static std::mutex fragout_mutex;
        static std::set<std::tuple<const SceGxmProgram *, uint32_t, int>> fragout_seen;
        const std::lock_guard<std::mutex> fragout_lock(fragout_mutex);
        if (fragout_seen.emplace(gxm_fragment_shader, static_cast<uint32_t>(record.color_surface.colorFormat), static_cast<int>(context.shader_hints.output_register_format)).second)
            LOG_INFO("[FRAGOUT] draw: fragment program {} register format {} on colour surface format 0x{:X} (msaa mode {}, native_color={})",
                hex_string(fragment_program_binding->fragment_program->hash).substr(0, 12), static_cast<int>(context.shader_hints.output_register_format),
                static_cast<uint32_t>(record.color_surface.colorFormat), static_cast<int>(fragment_program_binding->fragment_program->multisample_mode), gxm_fragment_shader->is_native_color());
    }

    constexpr bool log_texture_hint_changes = false; // costs a mutex + map lookup per draw
    if constexpr (log_texture_hint_changes) {
        static std::mutex texhint_mutex;
        static std::unordered_map<const SceGxmProgram *, std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS>> texhint_seen;
        static uint32_t texhint_stale_count = 0;
        std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> now{};
        for (uint32_t i = 0; i < SCE_GXM_MAX_TEXTURE_UNITS; i++)
            now[i] = context.shader_hints.fragment_textures[i];

        std::lock_guard<std::mutex> texhint_lock(texhint_mutex);
        auto [texhint_it, texhint_inserted] = texhint_seen.try_emplace(gxm_fragment_shader, now);
        if (texhint_inserted) {
            std::string fmts;
            for (uint32_t i = 0; i < SCE_GXM_MAX_TEXTURE_UNITS; i++)
                fmts += fmt::format(" [{}]=0x{:08X}", i, static_cast<uint32_t>(now[i]));
            LOG_INFO("[TEXHINT] first draw of fragment program {}:{}", fmt::ptr(gxm_fragment_shader), fmts);
        } else if (texhint_it->second != now) {
            texhint_stale_count++;
            if (texhint_stale_count <= 500) {
                std::string diff;
                for (uint32_t i = 0; i < SCE_GXM_MAX_TEXTURE_UNITS; i++)
                    if (texhint_it->second[i] != now[i])
                        diff += fmt::format(" [{}] 0x{:08X} -> 0x{:08X}", i,
                            static_cast<uint32_t>(texhint_it->second[i]), static_cast<uint32_t>(now[i]));
                LOG_WARN("[TEXHINT] STALE #{}: fragment program {} is being drawn with texture formats "
                         "different from the ones its cached shader was generated for:{}",
                    texhint_stale_count, fmt::ptr(gxm_fragment_shader), diff);
                if (texhint_stale_count == 500)
                    LOG_WARN("[TEXHINT] (further STALE lines suppressed)");
            }
            texhint_it->second = now;
        }
    }

    const bool compile_pipeline_async = !already_in_cache && use_async_compilation && consider_for_async;

    if (use_pipeline_libraries && !vertex_store_pass) {
        if (compile_pipeline_async && !library_parts_ready(type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem)) {
            CompileRequest *request = new CompileRequest;
            *request = {
                .pipeline = &it->second,
                .type = type,
                .render_pass = render_pass,
                .vertex_program_binding = vertex_program_binding,
                .fragment_program_binding = fragment_program_binding,
                .has_color_surface_data = static_cast<bool>(record.color_surface.data),
                .hints = context.shader_hints,
                .has_casts = has_casts,
                .link = true,
                .key = key,
            };
            memcpy(request->record_data, &record, record_pipeline_len);
            it->second = pipeline_compiling;

            pipeline_compile_queue.enqueue(pipeline_compile_queue_token, request);
            last_new_pipeline_ms = steady_ms();
            note_draw_record(record);
            return nullptr;
        }
        const int64_t draw_start = steady_us();
        vk::Pipeline result = link_pipeline(key, type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem);
        if (!result)
            result = compile_pipeline(type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem);
        last_new_pipeline_ms = steady_ms();
        note_draw_record(record);
        next_pipeline_cache_save = now_s() + pipeline_cache_save_delay;
        if (took_over && it->second != pipeline_compiling) {
            if (result)
                state.device.destroy(result);
            result = it->second == pipeline_failed ? vk::Pipeline() : it->second;
        } else {
            count_if_held_up(state, draw_start);
            it->second = result ? result : pipeline_failed;
        }
        return result;
    }

    if (compile_pipeline_async && support_cache_only_creation) {
        // the driver can already hold this pipeline, for example the same shaders with other render state, and then
        // hands it over without compiling
        const int64_t draw_start = steady_us();
        vk::Pipeline probed = build_from_registration(ahead_keys[0], type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem, false);
        if (!probed)
            probed = compile_pipeline(type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem, true);
        if (probed) {
            last_new_pipeline_ms = steady_ms();
            next_pipeline_cache_save = now_s() + pipeline_cache_save_delay;
            count_if_held_up(state, draw_start);
            it->second = probed;
            return probed;
        }
    }

    if (compile_pipeline_async) {
        // create the pipeline compile request
        CompileRequest *request = new CompileRequest;
        *request = {
            .pipeline = &it->second,
            .type = type,
            .render_pass = render_pass,
            .vertex_program_binding = vertex_program_binding,
            .fragment_program_binding = fragment_program_binding,
            .has_color_surface_data = static_cast<bool>(record.color_surface.data),
            .hints = context.shader_hints,
            .has_casts = has_casts,
            .ahead_keys = ahead_keys
        };
        memcpy(request->record_data, &record, record_pipeline_len);
        it->second = pipeline_compiling;

        pipeline_compile_queue.enqueue(pipeline_compile_queue_token, request);
        if (build_registered)
            wake_registered_threads();
        last_new_pipeline_ms = steady_ms();

        return nullptr;
    } else {
        // can't wait, compile it right now
        const int64_t draw_start = steady_us();
        wait_for_build_ahead(ahead_keys, true);
        vk::Pipeline result = build_from_registration(ahead_keys[0], type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem, true);
        if (!result && !use_pipeline_libraries && support_cache_only_creation)
            result = compile_pipeline(type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem, true);
        if (!result) {
            const OnFastCores on_fast_cores(!use_pipeline_libraries);
            result = compile_pipeline(type, render_pass, *vertex_program_binding, *fragment_program_binding, record, static_cast<bool>(record.color_surface.data), context.shader_hints, has_casts, mem);
        }
        last_new_pipeline_ms = steady_ms();

        const auto time_s = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        next_pipeline_cache_save = time_s + pipeline_cache_save_delay;

        count_if_held_up(state, draw_start);

        it->second = result ? result : pipeline_failed;

        return result;
    }
}

vk::ShaderModule PipelineCache::precompile_shader(const Sha256Hash &hash, bool search_first) try {
    if (search_first) {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        auto it = shaders.find(hash);
        if (it != shaders.end())
            return it->second;
    }

    if (!fs::exists(state.shaders_path) || fs::is_empty(state.shaders_path))
        return nullptr;

    Sha256Hash shader_hash;
    memcpy(shader_hash.data(), hash.data(), sizeof(Sha256Hash));
    const std::string shader_file_name = fmt::format("vk{}-{}.spv", shader::CURRENT_VERSION, hex_string(shader_hash));
    const std::vector<uint32_t> source = renderer::pre_load_shader_spirv(state.shaders_path / shader_file_name);

    if (source.empty())
        return nullptr;

    vk::ShaderModuleCreateInfo shader_info{
        .codeSize = sizeof(uint32_t) * source.size(),
        .pCode = source.data()
    };

    vk::ShaderModule shader = state.device.createShaderModule(shader_info);
    {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        shaders[hash] = shader;
    }

    return shader;
} catch (const std::exception &error) {
    LOG_ERROR("Could not load cached shader {}: {}", hex_string(hash), error.what());
    return nullptr;
}

void PipelineCache::warm_program_pair(const std::shared_ptr<ProgramBinding> &vertex, const std::shared_ptr<ProgramBinding> &fragment) {
    if (!warm_enabled || !vertex || !fragment || !vertex->vertex_program || !fragment->fragment_program || fragment->is_maskupdate)
        return;
    const uint64_t pair = warm_pair_key(vertex->vertex_program->hash, fragment->fragment_program->hash, fragment->fragment_program->output_register_format);
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        if (!warm_pairs_requested.insert(pair).second)
            return;
    }
    auto *request = new WarmRequest;
    request->vertex = vertex;
    request->fragment = fragment;
    request->pair_key = pair;
    queue_warm(warm_created, request);
}

void PipelineCache::queue_warm(moodycamel::ConcurrentQueue<WarmRequest *> &queue, WarmRequest *request) {
    if (!warm_enabled) {
        delete request;
        return;
    }
    queue.enqueue(request);
    (&queue == &warm_first_draws && !use_pipeline_libraries ? first_draw_signal : warm_signal).enqueue(0);
    if (&queue == &warm_first_draws && build_registered && first_draws_queued())
        wake_registered_threads();
}

void PipelineCache::prefetch_first_draw(const std::shared_ptr<ProgramBinding> &vertex, const std::shared_ptr<ProgramBinding> &fragment, const SceGxmTextureFormat *fragment_formats, const SceGxmColorSurface *color_surface, const GxmRecordState &draw) {
    if (!warm_enabled || !vertex || !fragment || !vertex->vertex_program || !fragment->fragment_program || fragment->is_maskupdate)
        return;
    const uint64_t pair = warm_pair_key(vertex->vertex_program->hash, fragment->fragment_program->hash, fragment->fragment_program->output_register_format);
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        // one request per pair, none once a draw has created its pipeline
        if (pairs_drawn.contains(pair) || !first_draw_pairs.insert(pair).second)
            return;
    }
    auto *request = new WarmRequest;
    request->kind = WarmRequest::FIRST_DRAW;
    request->vertex = vertex;
    request->fragment = fragment;
    request->pair_key = pair;
    std::copy_n(fragment_formats, SCE_GXM_MAX_TEXTURE_UNITS, request->formats.begin());
    if (color_surface) {
        request->scene_known = true;
        request->color_format = static_cast<uint32_t>(color_surface->colorFormat);
        request->color_gamma = color_surface->gamma != 0;
        request->color_data = color_surface->data.address() != 0;
    }
    request->near_clip_test = draw_near_clip(state, draw) == NearClip::FragmentTest;
    queue_warm(warm_first_draws, request);
}

void PipelineCache::warm_thread(MemState &mem, bool first_draws) {
    const int thread = current_thread();
    const int draw_nice = current_nice();
#if defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
#endif
    while (true) {
        uint8_t token = 0;
        if (first_draws)
            free_first_draw_threads++;
        (first_draws ? first_draw_signal : warm_signal).wait_dequeue(token);
        if (first_draws)
            free_first_draw_threads--;
        if (token)
            break;
        // the most urgent request there is
        WarmRequest *request = nullptr;
        bool found = (first_draws || use_pipeline_libraries) && warm_first_draws.try_dequeue(request);
        if (!first_draws)
            found = found || warm_created.try_dequeue(request) || warm_versions.try_dequeue(request);
        if (!found)
            continue;
        if (!use_pipeline_libraries) {
            const bool urgent = first_draws && !use_async_compilation;
            set_compile_urgency(thread, urgent ? draw_nice : 10, urgent, first_draws ? draw_nice : 10);
        }
        if (!warm_stopping && !use_pipeline_libraries && request->kind != WarmRequest::CACHE_FILE) {
            build_ahead(*request, mem);
        } else if (!warm_stopping) {
            switch (request->kind) {
            case WarmRequest::PAIR:
            case WarmRequest::FIRST_DRAW:
                warm_pair(*request, mem);
                break;
            case WarmRequest::ANALYSE:
                analyse_format_versions(*request, mem);
                break;
            case WarmRequest::VERSION:
                build_format_version(*request, mem);
                break;
            case WarmRequest::REGISTERED:
                break;
            case WarmRequest::CACHE_FILE:
                write_adopted_shader(*request);
                break;
            }
        }
        delete request;
        if (!use_pipeline_libraries)
            compile_finished(thread);
    }
}

void PipelineCache::stop_warm_threads() {
    warm_enabled = false;
    warm_stopping = true;
    for (size_t i = 0; i < warm_threads.size(); i++) {
        warm_signal.enqueue(1);
        first_draw_signal.enqueue(1);
    }
    for (auto &thread : warm_threads) {
        if (thread.joinable())
            thread.join();
    }
    warm_threads.clear();
    WarmRequest *request;
    for (auto *queue : { &warm_first_draws, &warm_created, &warm_versions })
        while (queue->try_dequeue(request))
            delete request;
    uint8_t token;
    while (warm_signal.try_dequeue(token) || first_draw_signal.try_dequeue(token)) {
    }
    warm_stopping = false;
}

bool PipelineCache::codegen_ignores_draw_hints(const SceGxmProgram &program, bool is_vertex, const shader::Hints &hints) {
    struct Variant {
        SceGxmTextureFormat texture;
        SceGxmColorFormat color;
        bool no_attributes;
    };
    static constexpr Variant variants[] = {
        { SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR, false },
        { SCE_GXM_TEXTURE_FORMAT_F32_R, SCE_GXM_COLOR_FORMAT_F16F16F16F16_ABGR, true },
        { SCE_GXM_TEXTURE_FORMAT_F16F16_GR, SCE_GXM_COLOR_FORMAT_U5U6U5_BGR, true },
        { SCE_GXM_TEXTURE_FORMAT_S16S16S16S16_ABGR, SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR, false },
    };
    static const std::vector<SceGxmVertexAttribute> no_attributes;
    const bool vary_color = !is_vertex && !program.is_frag_color_used();
    shader::usse::SpirvCode reference;
    for (const Variant &variant : variants) {
        shader::Hints variant_hints = hints;
        std::fill_n(is_vertex ? variant_hints.vertex_textures : variant_hints.fragment_textures, SCE_GXM_MAX_TEXTURE_UNITS, variant.texture);
        if (vary_color)
            variant_hints.color_format = variant.color;
        if (is_vertex && variant.no_attributes)
            variant_hints.attributes = &no_attributes;
        const shader::GeneratedShader generated = shader::convert_gxp(program, "warm", state.features, shader::Target::SpirVVulkan, variant_hints, false, false);
        if (generated.spirv.empty())
            return false;
        if (reference.empty())
            reference = generated.spirv;
        else if (generated.spirv != reference)
            return false;
    }
    return true;
}

bool PipelineCache::shader_available(const SceGxmProgram &program, const Sha256Hash &base_hash, bool is_vertex, const shader::Hints &hints) {
    std::string version_suffix;
    const Sha256Hash hash = shader_cache_key(&program, base_hash, is_vertex, hints, state.features, version_suffix);
    {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        const auto found = shaders.find(hash);
        if (found != shaders.end() && found->second != nullptr)
            return true;
    }
    return fs::exists(state.shaders_path / fmt::format("vk{}{}-{}.spv", shader::CURRENT_VERSION, version_suffix, hex_string(base_hash)));
}

void PipelineCache::warm_pair(const WarmRequest &request, MemState &mem) try {
    const ProgramBinding &vertex_binding = *request.vertex;
    const ProgramBinding &fragment_binding = *request.fragment;
    const SceGxmProgram &vertex_gxp = *vertex_binding.program();
    const SceGxmProgram &fragment_gxp = *fragment_binding.program();

    std::vector<WarmState> states;
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        // a draw already created a pipeline for it, so the driver cache holds that draw's state
        if (pairs_drawn.contains(request.pair_key))
            return;
        states = warm_states;
    }
    if (states.empty()) {
        // nothing drawn yet: an RGBA8 surface without casts
        states.push_back(WarmState{
            .color_format = static_cast<uint32_t>(SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR),
            .render_pass = warm_render_pass,
            .interlock_render_pass = warm_interlock_render_pass,
        });
    }
    // a first draw whose scene is known is built for the render passes of that scene only
    const bool scene_state = request.kind == WarmRequest::FIRST_DRAW && request.scene_known;
    if (scene_state)
        states = { first_draw_state(request) };

    shader::Hints hints{
        .attributes = &vertex_binding.attributes,
        .color_format = SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR,
    };
    std::fill_n(hints.vertex_textures, SCE_GXM_MAX_TEXTURE_UNITS, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR);
    std::fill_n(hints.fragment_textures, SCE_GXM_MAX_TEXTURE_UNITS, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR);
    // a first draw brings the formats of the textures it binds
    const bool first_draw = request.kind == WarmRequest::FIRST_DRAW;
    if (first_draw)
        std::copy(request.formats.begin(), request.formats.end(), hints.fragment_textures);
    hints.output_register_format = fragment_binding.fragment_program->output_register_format;

    // a stage with no cached module is only generated here when the draw would generate the same module
    if (!shader_available(vertex_gxp, vertex_binding.vertex_program->hash, true, hints) && !codegen_ignores_draw_hints(vertex_gxp, true, hints))
        return;

    const bool interlock = state.features.support_shader_interlock && fragment_gxp.is_frag_color_used();
    for (const WarmState &warm_state : states) {
        hints.color_format = static_cast<SceGxmColorFormat>(warm_state.color_format);
        const bool fragment_ready = shader_available(fragment_gxp, fragment_binding.fragment_program->hash, false, hints)
            || fragment_codegen_independent(fragment_gxp, fragment_binding.fragment_program->hash, hints);
        const vk::RenderPass render_pass = interlock ? warm_state.interlock_render_pass : warm_state.render_pass;
        if (!render_pass)
            continue;
        GxmRecordState record{};
        {
            std::lock_guard<std::mutex> guard(warm_mutex);
            if (warm_record.size() == record_pipeline_len)
                memcpy(static_cast<void *>(&record), warm_record.data(), record_pipeline_len);
        }
        record.color_base_format = gxm::get_base_format(hints.color_format);
        bool has_color_surface_data = warm_state.raw || record.color_base_format != SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
        if (scene_state) {
            record.is_gamma_corrected = request.color_gamma;
            has_color_surface_data = request.color_data;
            if (!request.color_data) {
                record.color_base_format = SCE_GXM_COLOR_BASE_FORMAT_U8U8U8U8;
                record.is_gamma_corrected = false;
            }
        }

        PipelineParts parts;
        std::array<vk::Pipeline, LIBRARY_PART_COUNT> part_pipelines{};
        if (!build_pipeline_parts(parts, SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, false, false))
            continue;
        if (!fragment_ready && !parts.is_fragment_disabled && first_draw) {
            auto version = std::async(std::launch::async, [&] {
                build_version_part(fragment_binding, parts, full_signature(parts.fragment_textures_used, parts.fragment_hints.fragment_textures), mem);
            });
            build_library_parts(parts, part_pipelines, mem, true, true);
            version.get();
            continue;
        }
        // a first draw's job builds its vertex and fragment parts at the same time
        build_library_parts(parts, part_pipelines, mem, true, !fragment_ready, first_draw);
        // the likely versions later
        if (!fragment_ready && !parts.is_fragment_disabled)
            queue_format_analysis(request, parts, warm_state);
    }
} catch (const std::exception &error) {
    LOG_WARN("[PIPEWARM] background compile failed: {}", error.what());
}

// drivers without pipeline libraries: puts the whole pipeline of a pair into the driver cache before a draw needs it
PipelineCache::Ahead PipelineCache::build_ahead(const WarmRequest &request, MemState &mem) try {
    const ProgramBinding &vertex_binding = *request.vertex;
    const ProgramBinding &fragment_binding = *request.fragment;
    const SceGxmProgram &vertex_gxp = *vertex_binding.program();
    const SceGxmProgram &fragment_gxp = *fragment_binding.program();
    const bool first_draw = request.kind == WarmRequest::FIRST_DRAW;
    const bool registered = request.kind == WarmRequest::REGISTERED;
    if (first_draw && build_registered) {
        const RegisteredPairs::State drawn{
            .color_format = static_cast<SceGxmColorFormat>(request.color_format),
            .color_gamma = request.color_gamma,
            .color_data = request.color_data,
            .near_clip_test = request.near_clip_test,
        };
        registered_pairs->drawn(vertex_binding.vertex_program->hash, fragment_binding.fragment_program->hash, request.scene_known ? &drawn : nullptr, request.formats.data(), fragment_binding.fragment_program->output_register_format);
        wake_registered_threads();
    }
    const auto superseded = [&] { return pairs_drawn.contains(request.pair_key) || (!first_draw && first_draw_pairs.contains(request.pair_key)); };

    std::vector<WarmState> states;
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        if (superseded())
            return Ahead::NOT_BUILT;
        states = warm_states;
    }
    if (states.empty()) {
        // nothing drawn yet: an RGBA8 surface without casts
        states.push_back(WarmState{
            .color_format = static_cast<uint32_t>(SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR),
            .near_clip_test = state.features.support_clip_distance,
            .render_pass = warm_render_pass,
            .interlock_render_pass = warm_interlock_render_pass,
        });
    }
    const bool scene_state = request.scene_known;
    if (scene_state)
        states = { first_draw_state(request) };

    shader::Hints hints{ .attributes = &vertex_binding.attributes };
    std::fill_n(hints.vertex_textures, SCE_GXM_MAX_TEXTURE_UNITS, four_channel_u8);
    const std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> formats = first_draw || registered ? request.formats : likely_formats();
    std::copy(formats.begin(), formats.end(), hints.fragment_textures);
    hints.output_register_format = fragment_binding.fragment_program->output_register_format;

    Ahead outcome = Ahead::NOT_BUILT;
    const bool interlock = state.features.support_shader_interlock && fragment_gxp.is_frag_color_used();
    for (const WarmState &warm_state : states) {
        const vk::RenderPass render_pass = interlock ? warm_state.interlock_render_pass : warm_state.render_pass;
        if (!render_pass)
            continue;
        hints.color_format = static_cast<SceGxmColorFormat>(warm_state.color_format);
        GxmRecordState record{};
        record.near_clip = warm_state.near_clip_test ? NearClip::FragmentTest : NearClip::Gpu;
        record.color_base_format = gxm::get_base_format(hints.color_format);
        bool has_color_surface_data = warm_state.raw || record.color_base_format != SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
        if (scene_state) {
            has_color_surface_data = request.color_data;
            record.is_gamma_corrected = request.color_data && request.color_gamma;
            if (!request.color_data)
                record.color_base_format = SCE_GXM_COLOR_BASE_FORMAT_U8U8U8U8;
        }

        PipelineParts parts;
        if (!build_pipeline_parts(parts, SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, false, false))
            continue;
        const uint64_t pair_state = build_ahead_key(request.pair_key, warm_state.key(), 0);
        const uint64_t formats_signature = full_signature(parts.fragment_textures_used, parts.fragment_hints.fragment_textures);
        if ((request.kind == WarmRequest::PAIR || request.kind == WarmRequest::VERSION) && build_registered && prepared->has_pair(pair_state))
            continue;
        uint64_t signature = 0;
        if (!parts.is_fragment_disabled && !shader_available(fragment_gxp, parts.fragment_hash, false, parts.fragment_hints)) {
            if (request.kind != WarmRequest::PAIR) {
                signature = formats_signature;
            } else if (!fragment_codegen_independent(fragment_gxp, parts.fragment_hash, parts.fragment_hints)) {
                // it depends on the texture formats: later, when the first draws have shown which ones the game uses
                auto *version = new WarmRequest(request);
                version->kind = WarmRequest::VERSION;
                queue_warm(warm_versions, version);
                return outcome;
            }
        }

        const uint64_t key = build_ahead_key(request.pair_key, warm_state.key(), signature);
        {
            std::lock_guard<std::mutex> guard(warm_mutex);
            if (superseded())
                return outcome;
            if (registered && (built_ahead.contains(key) || built_ahead.contains(pair_state))) {
                outcome = Ahead::BUILT;
                continue;
            }
            const auto [running, inserted] = builds_ahead.insert({ key, current_thread() });
            if (!inserted) {
                if (first_draw)
                    set_compile_urgency(running->second, current_nice(), !use_async_compilation, normal_nice);
                continue;
            }
        }
        struct Running {
            PipelineCache &cache;
            uint64_t key;
            ~Running() {
                {
                    std::lock_guard<std::mutex> guard(cache.warm_mutex);
                    cache.builds_ahead.erase(key);
                }
                cache.build_ahead_done.notify_all();
            }
        };
        {
            const Running running{ *this, key };
            const bool vertex_ready = shader_available(vertex_gxp, parts.vertex_hash, true, hints);
            if (!vertex_ready && !vertex_ignores_draw(vertex_binding) && !codegen_ignores_draw_hints(vertex_gxp, true, hints))
                return outcome;
            if (registered) {
                if (vertex_ready && !signature && support_cache_only_creation) {
                    const vk::Pipeline known = compile_pipeline(SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, true, { .translate = true });
                    if (known) {
                        state.device.destroyPipeline(known);
                        return Ahead::KNOWN;
                    }
                }
                if (build_pair(request, parts, render_pass, record, has_color_surface_data, pair_state, formats_signature, mem))
                    outcome = Ahead::BUILT;
                continue;
            }
            vk::ShaderModule version;
            if (signature) {
                std::string suffix;
                version = version_module(fragment_binding, shader_cache_key(&fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix), signature, parts.fragment_hints);
                if (!version)
                    continue;
            }
            if (first_draw) {
                const vk::Pipeline pipeline = build_from_registration(pair_state, SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, true, version);
                if (pipeline) {
                    state.device.destroyPipeline(pipeline);
                    std::lock_guard<std::mutex> guard(warm_mutex);
                    built_ahead.insert(key);
                    outcome = Ahead::BUILT;
                    continue;
                }
            }
            // only the driver cache entry is wanted: the draw creates its own pipeline from it
            const vk::Pipeline pipeline = compile_pipeline(SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, false, { .fragment = version });
            if (pipeline) {
                state.device.destroyPipeline(pipeline);
                std::lock_guard<std::mutex> guard(warm_mutex);
                built_ahead.insert(key);
                outcome = Ahead::BUILT;
            }
        }
        if (first_draw && signature)
            learn_unit_formats(fragment_binding, parts.fragment_hints);
    }
    return outcome;
} catch (const std::exception &error) {
    LOG_WARN("Building a pipeline ahead of its draw failed: {}", error.what());
    return Ahead::NOT_BUILT;
}

// a pipeline a warm thread has started on is ready sooner than one started now
void PipelineCache::wait_for_build_ahead(const std::array<uint64_t, 2> &keys, bool draw) {
    std::unique_lock<std::mutex> lock(warm_mutex);
    for (const uint64_t key : keys) {
        const auto running = builds_ahead.find(key);
        if (running == builds_ahead.end())
            continue;
        set_compile_urgency(running->second, current_nice(), draw, current_nice());
        build_ahead_done.wait(lock, [&] { return !builds_ahead.contains(key); });
    }
}

// a game mostly binds the same kind of texture to a unit
std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> PipelineCache::likely_formats() const {
    std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> formats;
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++)
        formats[unit] = unit_class_counts[unit][1] > unit_class_counts[unit][0] ? one_channel_u8 : four_channel_u8;
    return formats;
}

// hints: the formats of a first draw. Only units whose format changes the shader count
void PipelineCache::learn_unit_formats(const ProgramBinding &fragment, const shader::Hints &hints) {
    const auto translate = [&](const shader::Hints &with) {
        return shader::convert_gxp(*fragment.program(), "warm", state.features, shader::Target::SpirVVulkan, with, false, false).spirv;
    };
    const std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> likely = likely_formats();
    shader::Hints guess = hints;
    std::copy(likely.begin(), likely.end(), guess.fragment_textures);
    if (translate(guess) == translate(hints))
        return;
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++) {
        const uint32_t bound = texture_class(hints.fragment_textures[unit]);
        if (!fragment.fragment_program->textures_used[unit] || bound == texture_class(likely[unit]))
            continue;
        if (bound == texture_class(four_channel_u8))
            unit_class_counts[unit][0]++;
        else if (bound == texture_class(one_channel_u8))
            unit_class_counts[unit][1]++;
    }
}

bool PipelineCache::fragment_codegen_independent(const SceGxmProgram &program, const Sha256Hash &base_hash, const shader::Hints &hints) {
    std::string suffix;
    const Sha256Hash shader_key = shader_cache_key(&program, base_hash, false, hints, state.features, suffix);
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        if (format_independent.contains(shader_key))
            return true;
        if (use_pipeline_libraries && format_versions.contains(shader_key))
            return false;
    }
    if (!codegen_ignores_draw_hints(program, false, hints))
        return false;
    std::lock_guard<std::mutex> guard(versions_mutex);
    format_independent.insert(shader_key);
    return true;
}

void PipelineCache::queue_format_analysis(const WarmRequest &request, const PipelineParts &parts, const WarmState &warm_state) {
    std::string suffix;
    const Sha256Hash shader_key = shader_cache_key(parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix);
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        if (!format_versions[shader_key].queued_states.insert(warm_state.key()).second)
            return;
    }
    auto *analyse = new WarmRequest;
    analyse->kind = WarmRequest::ANALYSE;
    analyse->vertex = request.vertex;
    analyse->fragment = request.fragment;
    analyse->pair_key = request.pair_key;
    analyse->warm_state = warm_state;
    analyse->shader_key = shader_key;
    queue_warm(warm_versions, analyse);
}

bool PipelineCache::warm_parts(PipelineParts &parts, const WarmRequest &request, const SceGxmTextureFormat *formats, MemState &mem) {
    const WarmState &warm_state = request.warm_state;
    const ProgramBinding &vertex_binding = *request.vertex;
    const ProgramBinding &fragment_binding = *request.fragment;
    shader::Hints hints{
        .attributes = &vertex_binding.attributes,
        .color_format = static_cast<SceGxmColorFormat>(warm_state.color_format),
    };
    std::fill_n(hints.vertex_textures, SCE_GXM_MAX_TEXTURE_UNITS, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR);
    std::copy_n(formats, SCE_GXM_MAX_TEXTURE_UNITS, hints.fragment_textures);
    hints.output_register_format = fragment_binding.fragment_program->output_register_format;
    const bool interlock = state.features.support_shader_interlock && fragment_binding.program()->is_frag_color_used();
    const vk::RenderPass render_pass = interlock ? warm_state.interlock_render_pass : warm_state.render_pass;
    if (!render_pass)
        return false;
    GxmRecordState record{};
    {
        std::lock_guard<std::mutex> guard(warm_mutex);
        if (warm_record.size() == record_pipeline_len)
            memcpy(static_cast<void *>(&record), warm_record.data(), record_pipeline_len);
    }
    record.color_base_format = gxm::get_base_format(hints.color_format);
    const bool has_color_surface_data = warm_state.raw || record.color_base_format != SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
    return build_pipeline_parts(parts, SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, vertex_binding, fragment_binding, record, has_color_surface_data, hints, warm_state.casts, mem, false, false);
}

int32_t PipelineCache::format_units(const ProgramBinding &fragment, const Sha256Hash &shader_key, const shader::Hints &hints) {
    {
        std::unique_lock<std::mutex> lock(versions_mutex);
        FormatVersions &versions = format_versions[shader_key];
        if (versions.units >= 0)
            return versions.units;
        if (versions.analysing) {
            versions_analysed.wait(lock, [&] { return !versions.analysing; });
            return versions.units;
        }
        versions.analysing = true;
    }
    const SceGxmProgram &program = *fragment.program();
    const std::string name = hex_string(fragment.fragment_program->hash);
    shader::Hints base = hints;
    std::fill_n(base.fragment_textures, SCE_GXM_MAX_TEXTURE_UNITS, four_channel_u8);
    int32_t units = 0;
    try {
        const shader::usse::SpirvCode reference = shader::convert_gxp(program, name, state.features, shader::Target::SpirVVulkan, base, fragment.is_maskupdate, false).spirv;
        for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++) {
            if (!fragment.fragment_program->textures_used[unit])
                continue;
            for (const SceGxmTextureFormat probe : { one_channel_u8, SCE_GXM_TEXTURE_FORMAT_F32_R, SCE_GXM_TEXTURE_FORMAT_S16S16S16S16_ABGR }) {
                shader::Hints probed = base;
                probed.fragment_textures[unit] = probe;
                if (shader::convert_gxp(program, name, state.features, shader::Target::SpirVVulkan, probed, fragment.is_maskupdate, false).spirv != reference) {
                    units |= 1 << unit;
                    break;
                }
            }
        }
    } catch (const std::exception &error) {
        LOG_WARN("Analysing a fragment shader failed: {}", error.what());
        units = 0;
    }
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        FormatVersions &versions = format_versions[shader_key];
        versions.units = units;
        versions.analysing = false;
    }
    versions_analysed.notify_all();
    return units;
}

void PipelineCache::analyse_format_versions(const WarmRequest &request, MemState &mem) try {
    std::array<SceGxmTextureFormat, SCE_GXM_MAX_TEXTURE_UNITS> formats;
    formats.fill(four_channel_u8);
    PipelineParts parts;
    if (!warm_parts(parts, request, formats.data(), mem))
        return;
    if (shader_available(*parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints))
        return;
    const int32_t units = format_units(*request.fragment, request.shader_key, parts.fragment_hints);
    if (units <= 0)
        return;
    std::vector<uint32_t> sensitive;
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++)
        if (units & (1 << unit))
            sensitive.push_back(unit);
    std::vector<uint32_t> combinations;
    if (sensitive.size() <= 3) {
        for (uint32_t combination = 0; combination < (1u << sensitive.size()); combination++)
            combinations.push_back(combination);
    } else {
        combinations.push_back(0);
        combinations.push_back((1u << sensitive.size()) - 1);
        for (size_t i = 0; i < sensitive.size() && combinations.size() < 8; i++)
            combinations.push_back(1u << i);
    }
    const auto likelihood = [&](uint32_t combination) {
        double score = 0;
        for (size_t i = 0; i < sensitive.size(); i++) {
            const double four = unit_class_counts[sensitive[i]][0];
            const double one = unit_class_counts[sensitive[i]][1];
            score += std::log(((combination & (1u << i)) ? one : four) + 1.0) - std::log(four + one + 2.0);
        }
        return score;
    };
    std::stable_sort(combinations.begin(), combinations.end(), [&](uint32_t a, uint32_t b) { return likelihood(a) > likelihood(b); });
    for (const uint32_t combination : combinations) {
        auto *version = new WarmRequest;
        version->kind = WarmRequest::VERSION;
        version->vertex = request.vertex;
        version->fragment = request.fragment;
        version->pair_key = request.pair_key;
        version->formats = formats;
        for (size_t i = 0; i < sensitive.size(); i++)
            if (combination & (1u << i))
                version->formats[sensitive[i]] = one_channel_u8;
        version->warm_state = request.warm_state;
        version->shader_key = request.shader_key;
        queue_warm(warm_versions, version);
    }
} catch (const std::exception &error) {
    LOG_WARN("Analysing a fragment shader failed: {}", error.what());
}

vk::ShaderModule PipelineCache::version_module(const ProgramBinding &fragment, const Sha256Hash &shader_key, uint64_t signature, const shader::Hints &hints) {
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        const FormatVersions &versions = format_versions[shader_key];
        const auto found = versions.modules.find(signature);
        if (found != versions.modules.end())
            return found->second;
    }
    vk::ShaderModule module = prepared_module(shader_key, signature);
    if (!module) {
        shader::usse::SpirvCode code = shader::convert_gxp(*fragment.program(), hex_string(fragment.fragment_program->hash), state.features, shader::Target::SpirVVulkan, hints, fragment.is_maskupdate, false).spirv;
        if (code.empty())
            return nullptr;
        module = state.device.createShaderModule(vk::ShaderModuleCreateInfo{ .codeSize = code.size() * sizeof(uint32_t), .pCode = code.data() });
    }
    std::lock_guard<std::mutex> guard(versions_mutex);
    FormatVersions &versions = format_versions[shader_key];
    const auto [found, inserted] = versions.modules.insert({ signature, module });
    if (!inserted) {
        state.device.destroy(module);
        return found->second;
    }
    return module;
}

void PipelineCache::build_version_part(const ProgramBinding &fragment, PipelineParts &parts, uint64_t signature, MemState &mem) {
    const uint64_t pass_class = render_pass_class(parts.render_pass);
    if (pass_class == 0)
        return;
    std::string suffix;
    const Sha256Hash shader_key = shader_cache_key(parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix);
    const vk::ShaderModule module = version_module(fragment, shader_key, signature, parts.fragment_hints);
    if (!module)
        return;
    parts.fragment_signature = signature;
    parts.fragment_module = module;
    library_part(LIBRARY_FRAGMENT_SHADER, fragment_key_of(parts, pass_class), parts, mem);
    parts.fragment_signature = 0;
    parts.fragment_module = nullptr;
}

void PipelineCache::build_format_version(const WarmRequest &request, MemState &mem) try {
    PipelineParts parts;
    if (!warm_parts(parts, request, request.formats.data(), mem))
        return;
    if (shader_available(*parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints))
        return;
    int32_t units;
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        units = format_versions[request.shader_key].units;
    }
    if (units > 0)
        build_version_part(*request.fragment, parts, format_signature(static_cast<uint32_t>(units), parts.fragment_hints.fragment_textures), mem);
} catch (const std::exception &error) {
    LOG_WARN("Building a version of a fragment shader failed: {}", error.what());
}

void PipelineCache::adopt_format_version(PipelineParts &parts, uint64_t pass_class, uint64_t real_key, MemState &mem, bool wait) {
    if (shader_available(*parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints))
        return;
    std::string suffix;
    const Sha256Hash shader_key = shader_cache_key(parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix);
    int32_t units = -1;
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        const auto found = format_versions.find(shader_key);
        if (found == format_versions.end())
            return;
        units = found->second.units;
    }
    const SceGxmTextureFormat *formats = parts.fragment_hints.fragment_textures;
    const std::array<uint64_t, 2> signatures{ units > 0 ? format_signature(static_cast<uint32_t>(units), formats) : 0, full_signature(parts.fragment_textures_used, formats) };
    std::array<uint64_t, 2> version_keys{};
    std::array<int, 2> version_states{};
    bool any_ready = false;
    bool any_building = false;
    for (size_t i = 0; i < signatures.size(); i++) {
        if (!signatures[i])
            continue;
        parts.fragment_signature = signatures[i];
        version_keys[i] = fragment_key_of(parts, pass_class);
        parts.fragment_signature = 0;
        version_states[i] = library_state(LIBRARY_FRAGMENT_SHADER, version_keys[i]);
        any_ready |= version_states[i] == 2;
        any_building |= version_states[i] == 1;
    }
    if (!wait && !any_ready && any_building)
        return;
    for (uint32_t unit = 0; unit < SCE_GXM_MAX_TEXTURE_UNITS; unit++) {
        if (units <= 0 || !(units & (1 << unit)))
            continue;
        const uint32_t bound = texture_class(formats[unit]);
        if (bound == texture_class(four_channel_u8))
            unit_class_counts[unit][0]++;
        else if (bound == texture_class(one_channel_u8))
            unit_class_counts[unit][1]++;
    }
    for (size_t i = 0; i < signatures.size(); i++) {
        if (!signatures[i] || version_states[i] == 0 || (!wait && version_states[i] == 1))
            continue;
        const vk::Pipeline part = library_part(LIBRARY_FRAGMENT_SHADER, version_keys[i], parts, mem);
        if (!part || !adopt_version_code(shader_key, signatures[i], parts))
            continue;
        std::lock_guard<std::mutex> guard(library_mutex);
        libraries[LIBRARY_FRAGMENT_SHADER].insert({ real_key, part });
        return;
    }
    for (const uint64_t signature : signatures)
        if (signature && adopt_version_code(shader_key, signature, parts))
            return;
}

bool PipelineCache::adopt_version_code(const Sha256Hash &shader_key, uint64_t signature, const PipelineParts &parts, bool is_vertex) {
    const SceGxmProgram &program = is_vertex ? *parts.vertex_gxp : *parts.fragment_gxp;
    const shader::Hints &hints = is_vertex ? parts.hints : parts.fragment_hints;
    const auto adopt = [&](vk::ShaderModule module) {
        std::lock_guard<std::mutex> guard(shaders_mutex);
        vk::ShaderModule &slot = shaders[shader_key];
        if (slot)
            return false;
        slot = module;
        const Sha256Hash empty_hash{};
        state.shaders_cache_hashs.push_back(is_vertex ? ShadersHash{ shader_key, empty_hash } : ShadersHash{ empty_hash, shader_key });
        return true;
    };
    bool adopted = false;
    {
        std::lock_guard<std::mutex> guard(versions_mutex);
        const auto versions = format_versions.find(shader_key);
        if (versions != format_versions.end()) {
            const auto found = versions->second.modules.find(signature);
            if (found != versions->second.modules.end()) {
                if (!adopt(found->second))
                    return false;
                versions->second.modules.erase(found);
                adopted = true;
            }
        }
    }
    if (!adopted) {
        // the saved shader of an earlier session comes first
        if (shader_available(program, is_vertex ? parts.vertex_hash : parts.fragment_hash, is_vertex, hints))
            return false;
        const vk::ShaderModule module = prepared_module(shader_key, signature);
        if (!module)
            return false;
        if (!adopt(module)) {
            state.device.destroy(module);
            return false;
        }
    }
    auto *cache_file = new WarmRequest;
    cache_file->kind = WarmRequest::CACHE_FILE;
    const auto *gxp = reinterpret_cast<const uint8_t *>(&program);
    cache_file->gxp.assign(gxp, gxp + program.size);
    cache_file->base_hash = is_vertex ? parts.vertex_hash : parts.fragment_hash;
    cache_file->maskupdate = parts.maskupdate;
    cache_file->hints = hints;
    if (hints.attributes) {
        cache_file->attributes = *hints.attributes;
        cache_file->hints.attributes = &cache_file->attributes;
    }
    queue_warm(warm_created, cache_file);
    return true;
}

void PipelineCache::write_adopted_shader(const WarmRequest &request) try {
    const SceGxmProgram &program = *reinterpret_cast<const SceGxmProgram *>(request.gxp.data());
    std::string suffix;
    shader_cache_key(&program, request.base_hash, program.is_vertex(), request.hints, state.features, suffix);
    load_spirv_shader(program, state.features, true, request.hints, request.maskupdate, state.shaders_path, state.shaders_log_path, fmt::format("vk{}{}", shader::CURRENT_VERSION, suffix), true);
} catch (const std::exception &error) {
    LOG_WARN("Writing the cache file of an adopted shader failed: {}", error.what());
}

uint64_t PipelineCache::fragment_key_of(const PipelineParts &parts, uint64_t pass_class) {
    std::string suffix;
    const Sha256Hash fragment_shader = shader_cache_key(parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix);
    const vk::PipelineDepthStencilStateCreateInfo &ds = parts.ds_info;
    PartKey fragment_key;
    fragment_key.add(parts.is_fragment_disabled);
    if (!parts.is_fragment_disabled) {
        fragment_key.add(fragment_shader);
        if (parts.fragment_spec)
            fragment_key.add(parts.fragment_spec->mapEntryCount).add_bytes(parts.fragment_spec->pData, parts.fragment_spec->dataSize);
        if (parts.fragment_signature)
            fragment_key.add(parts.fragment_signature);
    }
    fragment_key.add(ds.depthTestEnable).add(ds.depthBoundsTestEnable).add(ds.stencilTestEnable);
    if (!state.dynamic_depth_stencil) {
        fragment_key.add(ds.depthWriteEnable).add(ds.depthCompareOp);
        for (const vk::StencilOpState &op : { ds.front, ds.back })
            fragment_key.add(op.failOp).add(op.passOp).add(op.depthFailOp).add(op.compareOp);
    }
    fragment_key.add(parts.multisampling.rasterizationSamples).add(parts.multisampling.sampleShadingEnable).add(parts.fragment_texture_count).add(pass_class);
    return fragment_key.hash();
}

void PipelineCache::note_draw_state(const WarmState &draw_state) {
    auto &entry = draw_states[draw_state.key()];
    if (entry.second == 0)
        entry.first = draw_state;
    entry.second++;
    draw_states_total++;

    // the most common state
    std::vector<std::pair<uint32_t, const WarmState *>> ranked;
    for (const auto &[state_key, value] : draw_states)
        ranked.push_back({ value.second, &value.first });
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<WarmState> top;
    for (size_t i = 0; i < ranked.size() && top.size() < 2; i++) {
        if (i > 0 && ranked[i].first * 4 < draw_states_total)
            break;
        top.push_back(*ranked[i].second);
    }
    std::lock_guard<std::mutex> guard(warm_mutex);
    if (top.size() != warm_states.size() || !std::equal(top.begin(), top.end(), warm_states.begin(), [](const WarmState &a, const WarmState &b) { return a.key() == b.key(); }))
        warm_states = top;
}

PipelineCache::WarmState PipelineCache::first_draw_state(const WarmRequest &request) {
    const SceGxmColorBaseFormat base_format = gxm::get_base_format(static_cast<SceGxmColorFormat>(request.color_format));
    const bool transient = !request.color_data;
    vk::Format format = transient ? vk::Format::eR8G8B8A8Unorm : color::translate_surface_format(base_format);
    if (!transient && request.color_gamma && format == vk::Format::eR8G8B8A8Unorm)
        format = vk::Format::eR8G8B8A8Srgb;
    const bool f16 = !transient && base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16;
    return WarmState{
        .color_format = request.color_format,
        .raw = state.features.preserve_f16_nan_as_u16 && f16,
        .casts = false,
        .near_clip_test = use_pipeline_libraries || request.near_clip_test,
        .gamma = !use_pipeline_libraries && request.color_data && request.color_gamma,
        .render_pass = retrieve_render_pass(format, true, true, true, transient, false, f16),
        .interlock_render_pass = state.features.support_shader_interlock ? retrieve_render_pass(format, true, true, true, transient, true) : vk::RenderPass(),
    };
}

// on the game's threads
void PipelineCache::program_registered(int thread, uint32_t address, const SceGxmProgram *program) {
    if (!build_registered || (program && memcmp(&program->magic, "GXP", 4) != 0))
        return;
    Registration registration{ .thread = thread, .address = address };
    if (program) {
        const auto *bytes = reinterpret_cast<const uint8_t *>(program);
        registration.gxp.assign(bytes, bytes + program->size);
    }
    bool first;
    {
        std::lock_guard<std::mutex> guard(registration_mutex);
        if (registered_stopping)
            return;
        first = registrations.empty();
        registrations.push_back(std::move(registration));
        if (program)
            last_registration_ms = steady_ms();
    }
    if (first)
        registered_work.notify_all();
}

bool PipelineCache::in_play() const {
    return pipelines_in_picture > 40 && steady_ms() - last_picture_ms < 500;
}

void PipelineCache::color_surface_created(SceGxmColorFormat format, uint32_t width, uint32_t height) {
    if (build_registered)
        registered_pairs->surface(format, width, height);
}

void PipelineCache::wake_registered_threads() {
    {
        std::lock_guard<std::mutex> guard(registration_mutex);
        registered_changes++;
    }
    registered_work.notify_all();
}

// one thread at a time: a vertex program and the fragment program the same game thread registers next are a pair
void PipelineCache::take_registrations() {
    const std::unique_lock<std::mutex> intake(intake_mutex, std::try_to_lock);
    if (!intake)
        return;
    std::vector<Registration> taken;
    {
        std::lock_guard<std::mutex> guard(registration_mutex);
        taken.swap(registrations);
    }
    if (taken.empty())
        return;
    if (!prepared->is_open()) {
        const uint64_t code_limit = static_cast<uint64_t>(std::clamp(SDL_GetSystemRAM() / 128, 24, 96)) << 20;
        prepared->open(renderdoc_attached() ? fs::path() : state.shaders_path / fmt::format("prepared-vk{}", shader::CURRENT_VERSION), state.physical_device_properties, code_limit);
    }
    const int64_t now_ms = steady_ms();
    for (Registration &registration : taken) {
        if (registration.gxp.empty()) {
            const auto known = registered_hashes.find(registration.address);
            if (known != registered_hashes.end()) {
                registered_pairs->unload(known->second);
                registered_hashes.erase(known);
            }
            continue;
        }
        RegisteredProgram program{ std::make_shared<const std::vector<uint8_t>>(std::move(registration.gxp)) };
        const SceGxmProgram &gxp = *reinterpret_cast<const SceGxmProgram *>(program.gxp->data());
        program.hash = program_hash(gxp, state.features);
        registered_hashes[registration.address] = program.hash;
        registered_pairs->load(program.hash);
        RegisteredProgram &vertex = last_vertex_programs[registration.thread];
        if (gxp.is_vertex()) {
            vertex = std::move(program);
        } else {
            if (vertex.gxp && RegisteredPairs::can_be_pair(*reinterpret_cast<const SceGxmProgram *>(vertex.gxp->data()), gxp))
                registered_pairs->add(vertex.gxp, program.gxp, vertex.hash, program.hash, now_ms);
            vertex = {};
        }
    }
    wake_registered_threads();
}

namespace {
// the objects the game would create a registered program with. The driver compiles the same code for all vertex formats
std::shared_ptr<ProgramBinding> registered_binding(State &state, const RegisteredPairs::Program &gxp, SceGxmOutputRegisterFormat output_format) {
    auto binding = std::make_shared<ProgramBinding>();
    binding->gxp = *gxp;
    const SceGxmProgram &program = *binding->program();
    GXPPtrMap unused;
    if (program.is_fragment()) {
        std::unique_ptr<FragmentProgram> created;
        renderer::create(created, state, program, nullptr, unused, output_format);
        binding->fragment_program = std::move(created);
        return binding;
    }
    std::unique_ptr<VertexProgram> created;
    renderer::create(created, state, program, unused, {});
    SceGxmVertexStream stream{};
    for (const auto &[register_index, info] : created->attribute_infos) {
        SceGxmVertexAttribute attribute{};
        attribute.offset = stream.stride;
        attribute.format = !info.is_integer ? SCE_GXM_ATTRIBUTE_FORMAT_F32 : info.is_signed ? SCE_GXM_ATTRIBUTE_FORMAT_S16
                                                                                            : SCE_GXM_ATTRIBUTE_FORMAT_U16;
        attribute.componentCount = info.component_count;
        attribute.regIndex = static_cast<uint16_t>(register_index);
        binding->attributes.push_back(attribute);
        stream.stride += 16;
    }
    binding->streams = { stream };
    binding->vertex_program = std::move(created);
    return binding;
}

class PairCache {
public:
    PairCache(vk::Device device, const std::vector<uint8_t> &data)
        : device(device)
        , cache(device.createPipelineCache({ .initialDataSize = data.size(), .pInitialData = data.data() })) {}
    ~PairCache() { device.destroy(cache); }
    PairCache(const PairCache &) = delete;
    PairCache &operator=(const PairCache &) = delete;
    vk::PipelineCache get() const { return cache; }

private:
    vk::Device device;
    vk::PipelineCache cache;
};

class TemporaryModule {
public:
    TemporaryModule(vk::Device device, const std::vector<uint32_t> &code)
        : device(device)
        , module(code.empty() ? vk::ShaderModule() : device.createShaderModule({ .codeSize = code.size() * sizeof(uint32_t), .pCode = code.data() })) {}
    ~TemporaryModule() { device.destroy(module); }
    TemporaryModule(const TemporaryModule &) = delete;
    TemporaryModule &operator=(const TemporaryModule &) = delete;
    vk::ShaderModule get() const { return module; }

private:
    vk::Device device;
    vk::ShaderModule module;
};
} // namespace

void PipelineCache::registered_thread(MemState &mem, int index) {
    const int thread = current_thread();
    uint32_t seen = 0;
    while (true) {
        take_registrations();
        bool loading;
        {
            std::lock_guard<std::mutex> guard(registration_mutex);
            if (registered_stopping)
                return;
            seen = registered_changes;
            loading = steady_ms() - last_registration_ms < 20000 && !in_play();
        }
        // what a draw needs comes first
        CompileRequest *left_out = nullptr;
        if (index < registered_threads_for_draws && use_async_compilation && pipeline_compile_queue.try_dequeue(left_out)) {
            set_compile_urgency(thread, 10, false, normal_nice);
            compile_queued(left_out, mem);
            compile_finished(thread);
            continue;
        }
        WarmRequest *first_draw = nullptr;
        if (index < registered_threads_for_draws && first_draws_queued() && warm_first_draws.try_dequeue(first_draw)) {
            const std::unique_ptr<WarmRequest> request(first_draw);
            set_compile_urgency(thread, 10, false, normal_nice);
            build_ahead(*request, mem);
            compile_finished(thread);
            continue;
        }
        // all threads only as long as nothing is drawn
        loading = loading && warm_first_draws.size_approx() == 0 && pipeline_compile_queue.size_approx() == 0;
        std::optional<RegisteredPairs::Job> job;
        // one thread while the game is played
        const bool working = build_registered && (loading || index == 0);
        if (working)
            job = registered_pairs->next();
        if (!job) {
            std::unique_lock<std::mutex> lock(registration_mutex);
            registered_work.wait(lock, [&] { return registered_stopping || !registrations.empty() || registered_changes != seen; });
            continue;
        }
        set_compile_urgency(thread, loading ? 10 : 19, false, loading ? 10 : 19);
        RegisteredPairs::Result result = RegisteredPairs::Result::LEFT_OUT;
        try {
            WarmRequest request;
            request.kind = WarmRequest::REGISTERED;
            request.vertex = registered_binding(state, job->vertex, SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED);
            request.fragment = registered_binding(state, job->fragment, job->output_format);
            request.pair_key = warm_pair_key(job->vertex_hash, job->fragment_hash, job->output_format);
            request.scene_known = true;
            request.color_format = static_cast<uint32_t>(job->state.color_format);
            request.color_gamma = job->state.color_gamma;
            request.color_data = job->state.color_data;
            request.near_clip_test = job->state.near_clip_test;
            request.formats = job->formats;
            const Ahead outcome = build_ahead(request, mem);
            result = outcome == Ahead::BUILT ? RegisteredPairs::Result::BUILT : outcome == Ahead::KNOWN ? RegisteredPairs::Result::KNOWN
                                                                                                        : RegisteredPairs::Result::LEFT_OUT;
        } catch (const std::exception &error) {
            LOG_WARN("Building a registered shader pair failed: {}", error.what());
        }
        compile_finished(thread);
        registered_pairs->finished(*job, result);
    }
}

void PipelineCache::stop_registered_threads() {
    build_registered = false;
    {
        std::lock_guard<std::mutex> guard(registration_mutex);
        registered_stopping = true;
        registrations.clear();
    }
    registered_work.notify_all();
    for (std::thread &thread : registered_threads)
        thread.join();
    registered_threads.clear();
    pipelines_in_picture = 0;
    registered_hashes.clear();
    last_vertex_programs.clear();
    registered_pairs->clear();
    prepared->close();
    registered_reused = registered_compiled_again = 0;
}

bool PipelineCache::build_pair(const WarmRequest &request, PipelineParts &parts, vk::RenderPass render_pass, const GxmRecordState &record, bool has_color_surface_data, uint64_t pair_state, uint64_t signature, MemState &mem) {
    std::string suffix;
    const std::vector<uint32_t> vertex_code = translated_code(*request.vertex, parts.vertex_hash, shader_cache_key(parts.vertex_gxp, parts.vertex_hash, true, parts.hints, state.features, suffix), 0, parts.hints);
    if (vertex_code.empty())
        return false;
    std::vector<uint32_t> fragment_code;
    if (!parts.is_fragment_disabled) {
        fragment_code = translated_code(*request.fragment, parts.fragment_hash, shader_cache_key(parts.fragment_gxp, parts.fragment_hash, false, parts.fragment_hints, state.features, suffix), signature, parts.fragment_hints);
        if (fragment_code.empty())
            return false;
    }
    const std::array<uint64_t, 2> code_hashes{ PreparedShaders::hash(vertex_code), PreparedShaders::hash(fragment_code) };
    const uint64_t code_hash = XXH3_64bits(code_hashes.data(), sizeof(code_hashes));
    if (!prepared->has_pair(pair_state, code_hash)) {
        const TemporaryModule vertex(state.device, vertex_code);
        const TemporaryModule fragment(state.device, fragment_code);
        const PairCache cache(state.device, {});
        const vk::Pipeline pipeline = compile_pipeline(SCE_GXM_PRIMITIVE_TRIANGLES, render_pass, *request.vertex, *request.fragment, record, has_color_surface_data, parts.hints, false, mem, false, { .vertex = vertex.get(), .fragment = fragment.get(), .cache = cache.get() });
        if (!pipeline)
            return false;
        state.device.destroyPipeline(pipeline);
        prepared->add_pair(pair_state, code_hash, signature, state.device.getPipelineCacheData(cache.get()));
    }
    return true;
}

vk::Pipeline PipelineCache::build_from_registration(uint64_t pair_state, SceGxmPrimitiveType type, vk::RenderPass render_pass, const ProgramBinding &vertex_program_binding, const ProgramBinding &fragment_program_binding, const GxmRecordState &record, bool has_color_surface_data, const shader::Hints &hints, bool has_casts, MemState &mem, bool translate, vk::ShaderModule fragment) try {
    if (!build_registered || !pair_state)
        return nullptr;
    const uint64_t signature = full_signature(static_cast<uint32_t>(fragment_program_binding.fragment_program->textures_used.to_ulong()), hints.fragment_textures);
    const std::vector<uint8_t> data = prepared->pair_data(pair_state, signature, !support_cache_only_creation);
    if (data.empty())
        return nullptr;
    const PairCache cache(state.device, data);
    const vk::Pipeline pipeline = compile_pipeline(type, render_pass, vertex_program_binding, fragment_program_binding, record, has_color_surface_data, hints, has_casts, mem, support_cache_only_creation, { .fragment = fragment, .cache = cache.get(), .translate = translate });
    if (!compile_driver_ms)
        return pipeline;
    if (support_cache_only_creation ? static_cast<bool>(pipeline) : compile_driver_ms < 5) {
        registered_reused++;
        return pipeline;
    }
    if (prepared->has_formats(pair_state, signature) && ++registered_compiled_again >= 8 && registered_compiled_again > registered_reused && build_registered.exchange(false))
        LOG_WARN("Building shaders when the game registers them is not supported by this driver: it compiled {} of {} again for their draws", registered_compiled_again.load(), registered_compiled_again + registered_reused);
    if (pipeline)
        prepared->add_pair(pair_state, 0, signature, state.device.getPipelineCacheData(cache.get()));
    return pipeline;
} catch (const std::exception &error) {
    LOG_WARN("Using a shader pair built from its registration failed: {}", error.what());
    return nullptr;
}

// nothing in it is translated from the textures or the vertex formats of the draw
bool PipelineCache::vertex_ignores_draw(const ProgramBinding &vertex) const {
    const SceGxmProgram &program = *vertex.program();
    const SceGxmProgramParameter *parameters = program.program_parameters();
    for (uint32_t i = 0; i < program.parameter_count; i++)
        if (parameters[i].category == SCE_GXM_PARAMETER_CATEGORY_SAMPLER)
            return false;
    return vertex.vertex_program->textures_used.none() && (!vertex.vertex_program->attribute_infos.empty() || program.primary_reg_count == 0)
        && state.features.support_rgb_attributes && state.features.support_scaled_attribute_formats;
}

std::vector<uint32_t> PipelineCache::translated_code(const ProgramBinding &binding, const Sha256Hash &base_hash, const Sha256Hash &shader_key, uint64_t signature, const shader::Hints &hints) {
    const uint64_t key = PreparedShaders::code_key(shader_key, signature);
    std::vector<uint32_t> code = prepared->code(key);
    if (code.empty()) {
        code = shader::convert_gxp(*binding.program(), hex_string(base_hash), state.features, shader::Target::SpirVVulkan, hints, binding.is_maskupdate, false).spirv;
        if (!code.empty())
            prepared->add_code(key, code);
    }
    return code;
}

vk::ShaderModule PipelineCache::prepared_module(const Sha256Hash &shader_key, uint64_t signature) {
    if (!build_registered)
        return nullptr;
    const std::vector<uint32_t> code = prepared->code(PreparedShaders::code_key(shader_key, signature));
    return code.empty() ? vk::ShaderModule() : state.device.createShaderModule({ .codeSize = code.size() * sizeof(uint32_t), .pCode = code.data() });
}
} // namespace renderer::vulkan
