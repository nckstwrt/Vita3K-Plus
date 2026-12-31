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

#include <renderer/vulkan/functions.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>

#include <gxm/functions.h>
#include <renderer/functions.h>
#include <renderer/vulkan/gxm_to_vulkan.h>
#include <shader/spirv_recompiler.h>

#include <config/state.h>
#include <spdlog/fmt/bin_to_hex.h>

#include <util/log.h>

namespace renderer::vulkan {

// on a PS Vita a fragment beyond the far plane fails a less, equal or never depth test, where Vulkan depth clamp would let it tie
static constexpr bool drop_fragments_beyond_far_plane = true;

static bool draw_drops_fragments_beyond_far_plane(const GxmRecordState &record) {
    const auto depth_test_fails = [](SceGxmDepthFunc func) {
        return func == SCE_GXM_DEPTH_FUNC_NEVER || func == SCE_GXM_DEPTH_FUNC_LESS || func == SCE_GXM_DEPTH_FUNC_EQUAL || func == SCE_GXM_DEPTH_FUNC_LESS_EQUAL;
    };
    const auto stencil_quiet = [](const GxmStencilStateOp &op) {
        return (op.func == SCE_GXM_STENCIL_FUNC_ALWAYS || op.stencil_fail == SCE_GXM_STENCIL_OP_KEEP) && op.depth_fail == SCE_GXM_STENCIL_OP_KEEP;
    };
    const bool two_sided = record.two_sided != SCE_GXM_TWO_SIDED_DISABLED;
    const bool front_drops = depth_test_fails(record.front_depth_func) && stencil_quiet(record.front_stencil_state_op);
    const bool back_drops = !two_sided || (depth_test_fails(record.back_depth_func) && stencil_quiet(record.back_stencil_state_op));
    return drop_fragments_beyond_far_plane && front_drops && back_drops;
}

// without the depth clamp the GPU clips at depths 0 and 1
NearClip draw_near_clip(const VKState &state, const GxmRecordState &record) {
    if (state.features.support_clip_distance)
        return NearClip::FragmentTest;
    if (record.viewport_flat)
        return NearClip::NotNeeded;
    const bool gpu_clips = state.physical_device_features.depthClamp
        ? record.z_offset == record.z_scale && draw_drops_fragments_beyond_far_plane(record)
        : record.z_offset <= record.z_scale;
    return (gpu_clips && record.z_scale > 0.0f) ? NearClip::Gpu : NearClip::FragmentTest;
}

// a program can index a uniform buffer past its declared size (therefore Double Buffer copies the rest of it too)
constexpr uint32_t UNIFORM_SLACK_WINDOW = 16 * 1024;

static void copy_uniform_slack(VKContext &context, MemState &mem, const Address address, const uint32_t declared) {
    VKState &state = context.state;
    const auto mapping = state.mapped_memories.lower_bound(address);
    if (mapping == state.mapped_memories.end() || static_cast<uint64_t>(address) >= static_cast<uint64_t>(mapping->first) + mapping->second.size)
        return;
    const vkutil::Buffer *buffer = std::get_if<vkutil::Buffer>(&mapping->second.buffer_impl);
    const uint8_t *guest = Ptr<const uint8_t>(address).get(mem);
    if (!buffer || !buffer->mapped_data || !guest)
        return;

    const uint64_t end = std::min<uint64_t>({ static_cast<uint64_t>(address) + UNIFORM_SLACK_WINDOW,
        static_cast<uint64_t>(mapping->first) + mapping->second.size, state.surface_cache.color_surface_limit(address) });
    if (end <= static_cast<uint64_t>(address) + declared)
        return;
    uint8_t *mirror = reinterpret_cast<uint8_t *>(buffer->mapped_data) + (address - mapping->first);
    memcpy(mirror + declared, guest + declared, static_cast<size_t>(end - address - declared));
}

void set_uniform_buffer(VKContext &context, MemState &mem, const ShaderProgram *program, const bool vertex_shader, const int block_num, const int size, Ptr<uint8_t> data) {
    auto offset = program->uniform_buffer_data_offsets.at(block_num);
    if (offset == static_cast<std::uint32_t>(-1)) {
        return;
    }

    const uint32_t data_size_upload = std::min<uint32_t>(size, program->uniform_buffer_sizes.at(block_num) * 4);
    if (context.state.features.enable_memory_mapping) {
        const bool aliases_surface = context.state.surface_cache.sync_surface_for_gpu_read(data.address(), data_size_upload);

        if (!aliases_surface && context.state.mapping_method == MappingMethod::DoubleBuffer) {
            uint32_t trapped_size = data_size_upload;
            const uint32_t declared = program->uniform_buffer_sizes.at(block_num) * 4;
            if ((program->written_uniform_buffers & (1u << block_num)) && declared > 0xFFFF)
                trapped_size = std::max(trapped_size, clamp_to_mapping(context.state, data.address(), declared));
            context.state.buffer_trapping.access_buffer(data.address(), trapped_size, mem, false, true);
            if ((program->dynamic_uniform_buffers & (1u << block_num)) && !context.state.has_shader_store)
                copy_uniform_slack(context, mem, data.address(), data_size_upload);
        }

        const uint64_t buffer_address = context.state.get_matching_device_address(data.address());
        if (program->written_uniform_buffers & (1u << block_num))
            context.state.surface_cache.note_shader_written_memory(data.address(), program->uniform_buffer_sizes.at(block_num) * 4);

        if (vertex_shader) {
            context.curr_vert_ublock.set_buffer_address(block_num, buffer_address);
        } else {
            context.curr_frag_ublock.set_buffer_address(block_num, buffer_address);
            context.frag_buffer_addresses[block_num] = data.address();
        }
    } else {
        const uint32_t offset_start_upload = offset * 4;

        if (vertex_shader) {
            if (!context.vertex_uniform_storage_allocated) {
                // Allocate a region for it. Don't worry though, when the shader program is changed
                context.vertex_uniform_stream_ring_buffer.allocate(program->max_total_uniform_buffer_storage * 4);
                context.vertex_uniform_storage_allocated = true;
            }

            context.vertex_uniform_stream_ring_buffer.copy(context.prerender_cmd, data_size_upload, data.get(mem), offset_start_upload);
        } else {
            if (!context.fragment_uniform_storage_allocated) {
                // Allocate a region for it. Don't worry though, when the shader program is changed
                context.fragment_uniform_stream_ring_buffer.allocate(program->max_total_uniform_buffer_storage * 4);
                context.fragment_uniform_storage_allocated = true;
            }

            context.fragment_uniform_stream_ring_buffer.copy(context.prerender_cmd, data_size_upload, data.get(mem), offset_start_upload);
        }
    }
}

void mid_scene_flush(VKContext &context, const SceGxmNotification notification) {
    // two cases :
    // notification.addr is 0: this means that the mid scene flush must be used as a barrier in the renderpass
    // notification.addr is not 0: this means the app is waiting for this part to be finished to re-use the resources

    // Note: however, when testing, the barrier inside a pipeline does not work (or not entirely, depending on the GPU)
    // maybe because I'm writing using buffer device addresses, not sure...
    // so for the time being always restart the render pass
    // const bool restart_render_pass = notification.address.address() != 0;
    const bool restart_render_pass = true;

    if (restart_render_pass && context.in_renderpass)
        context.stop_render_pass();

    // in case there is no notification, this will happen in the render pass
    vk::MemoryBarrier barrier{
        .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
        .dstAccessMask = vk::AccessFlagBits::eVertexAttributeRead,
    };
    context.render_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eVertexShader, vk::PipelineStageFlagBits::eVertexInput,
        vk::DependencyFlags(), barrier, {}, {});

    if (restart_render_pass) {
        SceGxmNotification empty_notification = { Ptr<uint32_t>(0), 0 };
        const bool submit = notification.address.address() != 0;
        ColorSurfaceCacheInfo *const written_surface = context.state.surface_cache.get_last_written_surface();
        context.stop_recording(notification, empty_notification, submit);
        context.start_recording();
        context.state.surface_cache.restore_last_written_surface(written_surface);
        context.scene_timestamp++;
        context.scene_has_drawn = false;
    }
}

// Vulkan requires each vertex attribute address to be a multiple of the component size of its format
uint32_t repacked_size(const uint32_t size, const uint32_t stride, const VertexStreamLayout &layout) {
    return stride ? (size + stride - 1) / stride * layout.stride : layout.record_size;
}

void repack_stream(uint8_t *dst, const uint8_t *stream, const uint32_t size, const uint32_t stride, const VertexStreamLayout &layout) {
    const uint32_t nb_vertex_input = stride ? (size + stride - 1) / stride : 1;
    for (uint32_t i = 0; i < nb_vertex_input; i++) {
        for (uint32_t c = 0; c < layout.copy_count; c++) {
            const VertexStreamLayout::Copy &copy = layout.copies[c];
            const uint32_t src = stride * i + copy.src;
            if (src < size)
                memcpy(dst + layout.stride * i + copy.dst, stream + src, std::min(copy.size, size - src));
        }
    }
}

// when needed, how many descriptor of the given size we allocate for each frame at once
static constexpr uint32_t DESCRIPTOR_PACK_SIZE = 64;

static vk::DescriptorSet retrieve_descriptor(VKContext &context, bool is_vertex, uint16_t textures_count) {
    if (textures_count == 0)
        return context.empty_set;

    VKState &state = context.state;
    FrameDescriptor &frame_descriptor = is_vertex ? state.frame().vert_descriptors[textures_count - 1] : state.frame().frag_descriptors[textures_count - 1];
    if (frame_descriptor.descriptors_idx < frame_descriptor.sets.size())
        return frame_descriptor.sets[frame_descriptor.descriptors_idx++];

    // we have no more frame descriptor available, create a bunch of new one for this specific layout
    vk::DescriptorPoolSize pool_size{
        .type = vk::DescriptorType::eCombinedImageSampler,
        .descriptorCount = textures_count * DESCRIPTOR_PACK_SIZE * MAX_FRAMES_RENDERING
    };

    vk::DescriptorPoolCreateInfo descriptor_pool_info{
        .maxSets = DESCRIPTOR_PACK_SIZE * MAX_FRAMES_RENDERING
    };
    descriptor_pool_info.setPoolSizes(pool_size);

    vk::DescriptorPool descriptor_pool = state.device.createDescriptorPool(descriptor_pool_info);
    state.frame_descriptor_pools.push_back(descriptor_pool);

    // allocate all the descriptor sets
    const vk::DescriptorSetLayout set_layout = is_vertex ? state.pipeline_cache.vertex_textures_layout[textures_count] : state.pipeline_cache.fragment_textures_layout[textures_count];
    std::vector<vk::DescriptorSetLayout> layouts(DESCRIPTOR_PACK_SIZE * MAX_FRAMES_RENDERING, set_layout);
    vk::DescriptorSetAllocateInfo descr_set_info{
        .descriptorPool = descriptor_pool
    };
    descr_set_info.setSetLayouts(layouts);
    auto descriptor_sets = state.device.allocateDescriptorSets(descr_set_info);

    // distribute them among all frames
    for (int frame_idx = 0; frame_idx < MAX_FRAMES_RENDERING; frame_idx++) {
        FrameObject &frame_object = state.frames[frame_idx];
        FrameDescriptor &frame_descr = is_vertex ? frame_object.vert_descriptors[textures_count - 1] : frame_object.frag_descriptors[textures_count - 1];

        // insert DESCRIPTOR_PACK_SIZE in each frame descriptor
        auto descr_it = descriptor_sets.begin() + frame_idx * DESCRIPTOR_PACK_SIZE;
        frame_descr.sets.insert(frame_descr.sets.end(), descr_it, descr_it + DESCRIPTOR_PACK_SIZE);
    }

    return frame_descriptor.sets[frame_descriptor.descriptors_idx++];
}

static void draw_bind_descriptors(VKContext &context, MemState &mem) {
    VKState &state = context.state;

    std::array<vk::DescriptorSet, 4> descriptors;
    descriptors[0] = context.global_set;
    descriptors[1] = context.rendertarget_set;

    const uint16_t vertex_textures_count = context.record.vertex_program_binding->vertex_program->texture_count;
    const uint16_t fragment_texture_count = context.record.fragment_program_binding->fragment_program->texture_count;

    vk::PipelineLayout pipeline_layout = state.pipeline_cache.pipeline_layouts[vertex_textures_count][fragment_texture_count];

    // try to use last descriptor if it still matches
    bool need_vert_descr = (vertex_textures_count != context.last_vert_texture_count);
    bool need_frag_descr = (fragment_texture_count != context.last_frag_texture_count);

    context.last_vert_texture_count = vertex_textures_count;
    context.last_frag_texture_count = fragment_texture_count;

    {
        if (need_vert_descr) {
            context.last_vert_texture_descriptor = retrieve_descriptor(context, true, vertex_textures_count);
        }
        descriptors[2] = context.last_vert_texture_descriptor;

        if (need_frag_descr) {
            context.last_frag_texture_descriptor = retrieve_descriptor(context, false, fragment_texture_count);
        }
        descriptors[3] = context.last_frag_texture_descriptor;
    }

    // bind textures
    std::array<vk::WriteDescriptorSet, 16> write_descrs;
    // some default sampler in case a slot has never been set and we read a slot with higher idx
    vk::DescriptorImageInfo default_image_info{
        .sampler = context.state.default_image.sampler,
        .imageView = context.state.default_image.view,
        .imageLayout = vk::ImageLayout::eGeneral
    };

    // vertex
    if (need_vert_descr) {
        for (uint32_t i = 0; i < vertex_textures_count; i++) {
            write_descrs[i] = vk::WriteDescriptorSet{
                .dstSet = descriptors[2],
                .dstBinding = i,
                .dstArrayElement = 0,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            };
            write_descrs[i].setImageInfo(context.vertex_textures[i].sampler ? context.vertex_textures[i] : default_image_info);
        }
        state.device.updateDescriptorSets(vertex_textures_count, write_descrs.data(), 0, nullptr);
    }

    // fragment
    if (need_frag_descr) {
        for (uint32_t i = 0; i < fragment_texture_count; i++) {
            write_descrs[i] = vk::WriteDescriptorSet{
                .dstSet = descriptors[3],
                .dstBinding = i,
                .dstArrayElement = 0,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
            };
            write_descrs[i].setImageInfo(context.fragment_textures[i].sampler ? context.fragment_textures[i] : default_image_info);
        }
        state.device.updateDescriptorSets(fragment_texture_count, write_descrs.data(), 0, nullptr);
    }

    const uint32_t dynamic_offset_count = state.features.enable_memory_mapping ? 2U : 4U;
    const uint32_t dynamic_offsets[] = {
        // GXMRenderVertUniformBlock
        context.vertex_info_uniform_buffer.data_offset,
        // GXMRenderFragUniformBlock
        context.fragment_info_uniform_buffer.data_offset,
        // vertex ssbo
        context.vertex_uniform_stream_ring_buffer.data_offset,
        // fragment ssbo
        context.fragment_uniform_stream_ring_buffer.data_offset
    };

    context.render_cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, pipeline_layout, 0,
        descriptors.size(), descriptors.data(), dynamic_offset_count, dynamic_offsets);
}

// vertex count is only used with double buffer mapping
static void bind_vertex_streams(VKContext &context, MemState &mem, uint32_t instance_count, uint32_t max_index, int32_t vertex_offset) {
    GxmRecordState &state = context.record;
    const ProgramBinding &vertex_program = *state.vertex_program_binding;
    VertexProgram *vkvert = vertex_program.vertex_program.get();

    int max_stream_idx = -1;

    for (const SceGxmVertexAttribute &attribute : vertex_program.attributes) {
        if (!vkvert->attribute_infos.contains(attribute.regIndex))
            continue;
        max_stream_idx = std::max<int>(max_stream_idx, attribute.streamIndex);
    }
    max_stream_idx++;

    if (context.state.mapping_method == MappingMethod::DoubleBuffer) {
        // the streams start at the base vertex but are trapped from their base as before (the records are keyed by address)
        std::array<uint32_t, SCE_GXM_MAX_VERTEX_STREAMS> shift = {};
        for (int i = 0; i < max_stream_idx; i++)
            state.vertex_streams[i].size = 0;
        const uint32_t base_vertex = vertex_offset < 0 ? static_cast<uint32_t>(-vertex_offset) : 0;
        const size_t last_vertex = vertex_offset < 0 ? max_index - std::min(max_index, base_vertex) : static_cast<size_t>(max_index) + vertex_offset;

        // same as in SceGxm.cpp
        for (const SceGxmVertexAttribute &attribute : vertex_program.attributes) {
            const SceGxmAttributeFormat attribute_format = static_cast<SceGxmAttributeFormat>(attribute.format);
            const size_t attribute_size = gxm::attribute_format_size(attribute_format) * attribute.componentCount;
            const SceGxmVertexStream &stream = vertex_program.streams[attribute.streamIndex];
            const SceGxmIndexSource index_source = static_cast<SceGxmIndexSource>(stream.indexSource);
            const size_t data_passed_length = gxm::is_stream_instancing(index_source) ? ((instance_count - 1) * stream.stride) : (last_vertex * stream.stride);
            const size_t data_length = attribute.offset + data_passed_length + attribute_size;
            state.vertex_streams[attribute.streamIndex].size = std::max<size_t>(state.vertex_streams[attribute.streamIndex].size, data_length);
            if (!gxm::is_stream_instancing(index_source))
                shift[attribute.streamIndex] = base_vertex * stream.stride;
        }

        for (int i = 0; i < max_stream_idx; i++) {
            if (state.vertex_streams[i].data)
                // on the PS Vita, shader stores are used most of the time to write to a vertex buffer
                context.state.buffer_trapping.access_buffer(state.vertex_streams[i].data.address() - shift[i], static_cast<uint32_t>(state.vertex_streams[i].size) + shift[i], mem, context.state.has_shader_store);
        }
    }

    if (max_stream_idx == 0)
        return;

    std::array<VertexStreamLayout, SCE_GXM_MAX_VERTEX_STREAMS> layouts;
    for (int i = 0; i < max_stream_idx; i++)
        layouts[i] = context.state.pipeline_cache.vertex_stream_layout(vertex_program, i);

    for (int i = 0; i < max_stream_idx; i++) {
        if (state.vertex_streams[i].data) {
            const bool mapped = context.state.features.enable_memory_mapping;
            const bool restride = layouts[i].repack;
            uint32_t stream_size = state.vertex_streams[i].size;
            // by the time we bind the game may already have recycled this block so prefer the copy taken when the scene was kicked
            const uint8_t *snapshot = mapped
                ? renderer::stream_snapshot_get(state.vertex_streams[i].snapshot, stream_size)
                : nullptr;
            bool copy_misaligned = false;
            if (mapped && !snapshot && !restride && (state.vertex_streams[i].data.address() & 3)) {
                copy_misaligned = !renderer::stream_snapshot_disabled();
                static uint32_t misaligned_copied = 0;
                static uint32_t misaligned_in_place = 0;
                const uint32_t n = ++(copy_misaligned ? misaligned_copied : misaligned_in_place);
                if (n <= 4 || (n & (n - 1)) == 0)
                    LOG_INFO("Vertex stream {} at 0x{:08X} ({} bytes, stride {}) is not 4-byte aligned: {} (#{})", i, state.vertex_streams[i].data.address(),
                        stream_size, vertex_program.streams[i].stride,
                        copy_misaligned ? "copied to the ring buffer" : "bound in place, this game writes memory from the GPU", n);
            }
            if (mapped && !snapshot && !restride && !copy_misaligned) {
                auto [buffer, offset] = context.state.get_matching_mapping(state.vertex_streams[i].data.cast<void>());

                context.vertex_stream_offsets[i] = offset;
                context.vertex_stream_buffers[i] = buffer;
            } else {
                if (!context.vertex_stream_ring_buffer.handle())
                    context.vertex_stream_ring_buffer.create();
                const uint8_t *stream = snapshot ? snapshot : state.vertex_streams[i].data.get(mem);
                if (restride) {
                    const uint32_t repacked = repacked_size(stream_size, vertex_program.streams[i].stride, layouts[i]);
                    context.vertex_ring_make_room(repacked);
                    context.vertex_stream_ring_buffer.allocate(repacked);
                    repack_stream(context.vertex_stream_ring_buffer.allocation_data(), stream, stream_size, vertex_program.streams[i].stride, layouts[i]);
                    context.vertex_stream_ring_buffer.flush(repacked);
                } else {
                    context.vertex_ring_make_room(stream_size);
                    context.vertex_stream_ring_buffer.allocate(context.prerender_cmd, stream_size, stream);
                }
                context.vertex_stream_offsets[i] = context.vertex_stream_ring_buffer.data_offset;
                context.vertex_stream_buffers[i] = context.vertex_stream_ring_buffer.handle();
            }

            state.vertex_streams[i].data = nullptr;
            state.vertex_streams[i].size = 0;
        }
    }

    if (!context.state.pipeline_cache.needs_attribute_bindings(vertex_program)) {
        context.render_cmd.bindVertexBuffers(0, max_stream_idx, context.vertex_stream_buffers, context.vertex_stream_offsets);
        return;
    }

    // one binding per attribute, in get_vertex_input_state's order, carrying the attribute offset
    static thread_local std::vector<vk::Buffer> buffers;
    static thread_local std::vector<vk::DeviceSize> offsets;
    buffers.clear();
    offsets.clear();
    for (size_t a = 0; a < vertex_program.attributes.size(); a++) {
        const SceGxmVertexAttribute &attribute = vertex_program.attributes[a];
        if (!vkvert->attribute_infos.contains(attribute.regIndex))
            continue;
        buffers.push_back(context.vertex_stream_buffers[attribute.streamIndex]);
        offsets.push_back(context.vertex_stream_offsets[attribute.streamIndex] + (a < VertexStreamLayout::MAX_ATTRIBUTES ? layouts[attribute.streamIndex].offsets[a] : attribute.offset));
    }
    context.render_cmd.bindVertexBuffers(0, buffers, offsets);
}

static void draw_bounds(const VKContext &context, int32_t &x0, int32_t &y0, int32_t &x1, int32_t &y1) {
    const int32_t sx0 = context.scissor.offset.x, sy0 = context.scissor.offset.y;
    const int32_t sx1 = sx0 + static_cast<int32_t>(context.scissor.extent.width), sy1 = sy0 + static_cast<int32_t>(context.scissor.extent.height);
    const int32_t vx0 = static_cast<int32_t>(std::floor(std::min(context.viewport.x, context.viewport.x + context.viewport.width)));
    const int32_t vy0 = static_cast<int32_t>(std::floor(std::min(context.viewport.y, context.viewport.y + context.viewport.height)));
    const int32_t vx1 = static_cast<int32_t>(std::ceil(std::max(context.viewport.x, context.viewport.x + context.viewport.width)));
    const int32_t vy1 = static_cast<int32_t>(std::ceil(std::max(context.viewport.y, context.viewport.y + context.viewport.height)));
    x0 = std::max(sx0, vx0);
    y0 = std::max(sy0, vy0);
    x1 = std::min(sx1, vx1);
    y1 = std::min(sy1, vy1);
}

// On stock Adreno without raster-order access once a render pass holds 256 vertices its subpass inputs return the image from before the pass
static constexpr uint64_t FETCH_SPLIT_MAX_PRIMITIVES = 128;
static constexpr uint64_t FETCH_PASS_VERTEX_BUDGET = 192;

static bool small_fetch_passes(const VKContext &context) {
    return context.state.is_adreno_stock && context.state.features.direct_fragcolor && !context.state.support_rasterized_order_access;
}

static uint32_t fetch_primitive_size(const SceGxmPrimitiveType type) {
    switch (type) {
    case SCE_GXM_PRIMITIVE_TRIANGLES:
    case SCE_GXM_PRIMITIVE_TRIANGLE_EDGES:
        return 3;
    case SCE_GXM_PRIMITIVE_LINES:
        return 2;
    case SCE_GXM_PRIMITIVE_POINTS:
        return 1;
    default:
        return 0;
    }
}

static void fetch_barrier(VKContext &context) {
    vk::ImageMemoryBarrier barrier{
        .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
        .dstAccessMask = vk::AccessFlagBits::eInputAttachmentRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = context.current_color_base_image->image,
        .subresourceRange = vkutil::color_subresource_range
    };
    std::array<vk::ImageMemoryBarrier, 2> barriers = { barrier, barrier };
    const uint32_t barrier_count = context.current_color_raw_image ? 2 : 1;
    if (context.current_color_raw_image)
        barriers[1].image = context.current_color_raw_image->image;
    context.render_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
        vk::DependencyFlagBits::eByRegion, {}, {}, vk::ArrayProxy<const vk::ImageMemoryBarrier>(barrier_count, barriers.data()));
}

static bool restart_fetch_render_pass(VKContext &context) {
    const bool macroblock_pass = context.render_target->has_macroblock_sync && !context.ignore_macroblock && !context.macrotile_replay.active;
    if (context.is_in_query || macroblock_pass || !context.record.color_surface.data)
        return false;
    context.render_cmd.endRenderPass();
    context.curr_renderpass_info.renderPass = context.current_render_pass;
    context.curr_renderpass_info.framebuffer = context.current_framebuffer;
    context.render_cmd.beginRenderPass(context.curr_renderpass_info, vk::SubpassContents::eInline);
    context.pass_vertices = 0;
    context.pass_has_fetch = false;
    return true;
}

static void fetch_pass_make_room(VKContext &context, const uint64_t vertices, const bool reading_draw) {
    if ((reading_draw || context.pass_has_fetch) && context.pass_vertices != 0 && context.pass_vertices + vertices > FETCH_PASS_VERTEX_BUDGET)
        restart_fetch_render_pass(context);
}

static void draw_reading_split(VKContext &context, const uint32_t primitive_size, const uint32_t count, const uint32_t instance_count, const int32_t vertex_offset, const bool chunked) {
    const uint32_t primitives = count / primitive_size;
    const uint32_t chunk_primitives = chunked ? std::max<uint32_t>(1, static_cast<uint32_t>(FETCH_PASS_VERTEX_BUDGET / primitive_size)) : 1;
    bool first = true;
    bool can_restart = true;
    for (uint32_t instance = 0; instance < instance_count; instance++) {
        for (uint32_t primitive = 0; primitive < primitives; primitive += chunk_primitives) {
            const uint32_t unit = std::min(chunk_primitives, primitives - primitive);
            if (!first) {
                bool new_pass = false;
                if (can_restart && context.pass_vertices + unit * primitive_size > FETCH_PASS_VERTEX_BUDGET) {
                    new_pass = restart_fetch_render_pass(context);
                    can_restart = new_pass;
                }
                if (!new_pass)
                    fetch_barrier(context);
            }
            context.render_cmd.drawIndexed(unit * primitive_size, 1, primitive * primitive_size, vertex_offset, instance);
            context.pass_vertices += unit * primitive_size;
            first = false;
        }
    }
}

void draw(VKContext &context, SceGxmPrimitiveType type, SceGxmIndexFormat format,
    Ptr<void> indices, size_t count, uint32_t instance_count, uint64_t index_snapshot, int32_t vertex_offset, MemState &mem, const Config &config) {
    // the mask bit is not emulated here, so a mask-update program would just paint writing_mask over the whole target (gl/draw.cpp skips these too)
    if (!context.state.features.use_mask_bit && context.record.fragment_program_binding->is_maskupdate)
        return;

    if (context.macrotile_replay.active && (context.scissor.extent.width == 0 || context.scissor.extent.height == 0)
        && !shader::emulates_vertex_stores(*context.record.vertex_program_binding->program(), context.state.features)) {
        for (GXMStreamInfo &stream : context.record.vertex_streams) {
            stream.data = nullptr;
            stream.size = 0;
        }
        return;
    }

    // DOA5 black clothes fix:
    {
        const std::shared_ptr<ProgramBinding> &vertex_binding = context.record.vertex_program_binding;
        if (vertex_binding && vertex_binding->vertex_program) {
            VertexProgram *vp_data = vertex_binding->vertex_program.get();
            if (vp_data->varying_location_mask == 0xFFFFFFFFu) {
                uint32_t written_mask = 0;
                const SceGxmProgram *vp_gxp = vertex_binding->program();
                if (vp_gxp) {
                    const SceGxmVertexProgramOutputs vo_mask = gxp::get_vertex_outputs(*vp_gxp);
                    static constexpr struct {
                        SceGxmVertexProgramOutputs vo;
                        int location;
                    } vo_locations[] = {
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION, 0 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR0, 1 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR1, 2 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_FOG, 3 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD0, 4 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD1, 5 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD2, 6 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD3, 7 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD4, 8 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD5, 9 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD6, 10 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD7, 11 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD8, 12 }, { SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD9, 13 },
                        { SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE, 14 }
                    };
                    for (const auto &e : vo_locations)
                        if (vo_mask & e.vo)
                            written_mask |= 1u << e.location;
                }
                vp_data->varying_location_mask = written_mask;
            }
            context.curr_frag_ublock.set_iterator_written_mask(vp_data->varying_location_mask);
        }
    }

    void *indices_ptr = indices.get(mem);

    if (context.record.front_depth_write_mode == SCE_GXM_DEPTH_WRITE_ENABLED)
        context.scene_wrote_depth = true;

    // record queued casted-texture copies BEFORE marking the draw, so the placement decision
    // sees whether this scene had drawn prior to this draw
    {
        const uint16_t vert_texture_count = context.record.vertex_program_binding->vertex_program->texture_count;
        const uint16_t frag_texture_count = context.record.fragment_program_binding->fragment_program->texture_count;
        context.state.surface_cache.perform_pending_casts(context, vert_texture_count, frag_texture_count);
    }
    {
        // scissor x viewport bounds what this draw can rasterize
        const int32_t sx0 = context.scissor.offset.x, sy0 = context.scissor.offset.y;
        const int32_t sx1 = sx0 + static_cast<int32_t>(context.scissor.extent.width), sy1 = sy0 + static_cast<int32_t>(context.scissor.extent.height);
        const int32_t vx0 = static_cast<int32_t>(std::floor(std::min(context.viewport.x, context.viewport.x + context.viewport.width)));
        const int32_t vy0 = static_cast<int32_t>(std::floor(std::min(context.viewport.y, context.viewport.y + context.viewport.height)));
        const int32_t vx1 = static_cast<int32_t>(std::ceil(std::max(context.viewport.x, context.viewport.x + context.viewport.width)));
        const int32_t vy1 = static_cast<int32_t>(std::ceil(std::max(context.viewport.y, context.viewport.y + context.viewport.height)));
        const int32_t x0 = std::max(sx0, vx0), y0 = std::max(sy0, vy0);
        const int32_t x1 = std::min(sx1, vx1), y1 = std::min(sy1, vy1);
        if (x1 > x0 && y1 > y0) {
            context.draw_rect_x0 = std::min(context.draw_rect_x0, x0);
            context.draw_rect_y0 = std::min(context.draw_rect_y0, y0);
            context.draw_rect_x1 = std::max(context.draw_rect_x1, x1);
            context.draw_rect_y1 = std::max(context.draw_rect_y1, y1);
            context.note_half_pixel_origin(x0, y0, x1, y1);
        }
        context.last_viewport = (vx0 == 0 && vy0 == 0) ? vk::Extent2D(vx1, vy1) : vk::Extent2D();
        if (context.main_viewport_lead == 0)
            context.main_viewport = context.last_viewport;
        context.main_viewport_lead += context.main_viewport == context.last_viewport ? 1 : -1;
    }
    context.scene_has_drawn = true;

    bool reads_color = false;
    bool reads_depth = false;
    if (context.render_target->has_macroblock_sync)
        context.find_render_target_reads(reads_color, reads_depth);
    context.check_for_macroblock_change(true, context.read_needs_restart(reads_color, reads_depth));

    if (!context.in_renderpass)
        context.start_render_pass();

    // when the render pass restarts within one scene (shader interlock or slow macroblock
    // multi-pass, or a mid-scene interruption such as a casted-texture copy), the re-begin
    // must load the depth-stencil, never re-run the scene-begin clear
    if (context.is_first_scene_draw && (context.state.features.support_shader_interlock || context.ignore_macroblock || !context.render_target->has_macroblock_sync || context.macrotile_replay.active)) {
        // update the render pass to load and store the depth and stencil
        context.current_render_pass = context.state.pipeline_cache.retrieve_render_pass(context.current_color_format, true, true, true, !context.record.color_surface.data, false,
            context.record.color_base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16);
        context.is_first_scene_draw = false;
    }

    const ProgramBinding &fragment_program = *context.record.fragment_program_binding;
    const SceGxmProgram &fragment_program_gxp = *fragment_program.program();

    const bool depth_mirror_draw = reinterpret_cast<const VKFragmentProgram *>(fragment_program.fragment_program.get())->depth_mirror && context.record.front_side_fragment_program_mode != SCE_GXM_FRAGMENT_PROGRAM_DISABLED && !fragment_program_gxp.has_no_effect();
    if (!depth_mirror_draw && context.record.front_depth_write_mode == SCE_GXM_DEPTH_WRITE_ENABLED)
        context.depth_mirror_stale = true;
    const bool depth_mirror_refresh = depth_mirror_draw && context.depth_mirror_stale;

    // a program which reads the framebuffer without the lock must not overlap with the draws around it
    const bool fetches_without_lock = reinterpret_cast<const VKFragmentProgram *>(fragment_program.fragment_program.get())->fetches_without_lock;
    const bool keep_apart = fetches_without_lock || context.last_draw_fetched_without_lock;
    context.last_draw_fetched_without_lock = fetches_without_lock;

    if (context.state.features.preserve_f16_nan_as_u16) {
        const VKFragmentProgram &vk_frag_program = *reinterpret_cast<VKFragmentProgram *>(fragment_program.fragment_program.get());
        if (vk_frag_program.blending.blendEnable)
            context.state.surface_cache.mark_current_surface_blended();
    }
    const bool reading_draw = context.state.features.direct_fragcolor && fragment_program_gxp.is_frag_color_used();
    const bool fetch_passes = small_fetch_passes(context);
    const uint32_t split_size = (fetch_passes && reading_draw) ? fetch_primitive_size(type) : 0;
    const bool split_draw = split_size != 0 && (count > split_size || instance_count > 1);
    const bool split_chunked = split_size != 0 && static_cast<uint64_t>(count / split_size) * instance_count > FETCH_SPLIT_MAX_PRIMITIVES;
    if (fetch_passes) {
        uint64_t first_vertices = static_cast<uint64_t>(count) * instance_count;
        if (split_draw)
            first_vertices = split_chunked ? std::min<uint64_t>(count / split_size, FETCH_PASS_VERTEX_BUDGET / split_size) * split_size : split_size;
        fetch_pass_make_room(context, first_vertices, reading_draw);
    }
    if (reading_draw) {
        // the fragment shader is using programmable blending with a subpass input
        fetch_barrier(context);
    } else if (context.state.features.support_shader_interlock
        && (fragment_program_gxp.is_frag_color_used() != context.last_draw_was_framebuffer_fetch || depth_mirror_refresh || keep_apart)) {
        // restart the render pass to act as a barrier
        context.render_cmd.endRenderPass();
        if (keep_apart) {
            const vk::MemoryBarrier barrier{
                .srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
            };
            context.render_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eFragmentShader, vk::PipelineStageFlagBits::eFragmentShader, {}, barrier, {}, {});
        }
        if (depth_mirror_refresh)
            context.refresh_depth_mirror();

        if (fragment_program_gxp.is_frag_color_used()) {
            context.curr_renderpass_info.framebuffer = context.current_shader_interlock_framebuffer;
            context.curr_renderpass_info.renderPass = context.current_shader_interlock_pass;
        } else {
            context.curr_renderpass_info.framebuffer = context.current_framebuffer;
            context.curr_renderpass_info.renderPass = context.current_render_pass;
        }

        context.render_cmd.beginRenderPass(context.curr_renderpass_info, vk::SubpassContents::eInline);
        context.last_draw_was_framebuffer_fetch = fragment_program_gxp.is_frag_color_used();
    }

    if (depth_mirror_draw) {
        const auto follows = [](const auto &op) {
            return op.func == SCE_GXM_STENCIL_FUNC_ALWAYS && op.depth_fail == SCE_GXM_STENCIL_OP_KEEP;
        };
        const auto &front = context.record.front_stencil_state_op;
        if (!follows(front) || (context.record.two_sided == SCE_GXM_TWO_SIDED_ENABLED && !follows(context.record.back_stencil_state_op))) {
            static uint32_t stencil_draws = 0;
            if (++stencil_draws <= 8 || stencil_draws % 1000 == 0)
                LOG_WARN("Stencil test on a draw whose blending program writes its own depth is not supported by the depth mirror (front func 0x{:X} zfail 0x{:X}, draw #{})", static_cast<uint32_t>(front.func), static_cast<uint32_t>(front.depth_fail), stencil_draws);
        }
    }

    if (context.current_visibility_buffer != nullptr && context.current_query_idx != -1 && !context.is_in_query) {
        if (context.current_visibility_buffer->queries_used[context.current_query_idx]) {
            LOG_WARN_ONCE("Visibility buffer entry is used more than once in a scene");
            // still let this happen, this is a validation error but I think most GPUs should be fine with it
        }
        context.current_visibility_buffer->queries_used[context.current_query_idx] = true;

        context.visibility_max_used_idx = std::max(context.visibility_max_used_idx, context.current_query_idx);

        const vk::QueryControlFlags control_flags = (context.is_query_op_increment && context.state.physical_device_features.occlusionQueryPrecise) ? vk::QueryControlFlagBits::ePrecise : vk::QueryControlFlags();
        context.render_cmd.beginQuery(context.current_visibility_buffer->query_pool, context.current_query_idx, control_flags);
        context.is_in_query = true;
    }

    const bool vertex_stores = shader::emulates_vertex_stores(*context.record.vertex_program_binding->program(), context.state.features);

    const NearClip near_clip = draw_near_clip(context.state, context.record);
    if (near_clip != context.record.near_clip) {
        context.record.near_clip = near_clip;
        context.refresh_pipeline = true;
    }

    // do we need to check for a pipeline change?
    if (context.refresh_pipeline || type != context.last_primitive) {
        context.refresh_pipeline = false;
        context.last_primitive = type;

        // We don't want to defer cases where we draw a whole quad over the screen as these draws could be necessary
        // to be able to see anything
        bool can_be_whole_quad = instance_count == 1 && count <= 6;
        // nor draws whose shaders write memory: later passes read what they write
        const bool writes_memory = vertex_stores || (fragment_program_gxp.program_flags & SCE_GXM_PROGRAM_FLAG_BUFFER_STORE)
            || (context.record.vertex_program_binding->program()->program_flags & SCE_GXM_PROGRAM_FLAG_BUFFER_STORE);
        vk::Pipeline new_pipeline = context.state.pipeline_cache.retrieve_pipeline(context, type, !can_be_whole_quad && !writes_memory, mem);
        context.vertex_store_pipeline = vertex_stores ? context.state.pipeline_cache.retrieve_pipeline(context, type, false, mem, true) : vk::Pipeline{};
        context.pipeline_stops_lrz_write = fetch_draw_stops_lrz_write(context.state, context.record, fragment_program_gxp);

        if (new_pipeline != context.current_pipeline) {
            context.current_pipeline = new_pipeline;

            if (new_pipeline != nullptr) {
                context.render_cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, context.current_pipeline);
                context.state.gpu_trace.add_pipeline(context, type);
            }
        }
    }

    // can happen with asynchronous pipeline compilation
    if (context.current_pipeline == nullptr)
        return;

    if (context.state.dynamic_depth_stencil)
        sync_dynamic_depth_stencil(context, fragment_program_gxp);

    if (context.render_target->has_macroblock_sync && context.ignore_macroblock) {
        int32_t x0, y0, x1, y1;
        draw_bounds(context, x0, y0, x1, y1);
        if (x1 > x0 && y1 > y0) {
            const bool exact_coordinates = context.render_target->multisample_mode == SCE_GXM_MULTISAMPLE_NONE && context.surface_downscale == 1.0f;
            context.state.surface_cache.refresh_casts_drawn_over(context.scene_timestamp, x0, y0, x1, y1, exact_coordinates);
        }
    }

    if (context.pipeline_stops_lrz_write != context.stencil_compare_mask_zeroed) {
        context.stencil_compare_mask_zeroed = context.pipeline_stops_lrz_write;
        sync_stencil_func(context, false);
        if (context.record.two_sided == SCE_GXM_TWO_SIDED_ENABLED)
            sync_stencil_func(context, true);
    }

    if (config.log_active_shaders) {
        const std::string hash_text_f = hex_string(context.record.fragment_program_binding->fragment_program->hash);
        const std::string hash_text_v = hex_string(context.record.vertex_program_binding->vertex_program->hash);

        LOG_DEBUG("\nVertex  : {}\nFragment: {}", hash_text_v, hash_text_f);
        LOG_DEBUG("Vertex default uniform buffer: {}\n", spdlog::to_hex(context.ubo_data[0], 16));
        LOG_DEBUG("Fragment default uniform buffer: {}\n", spdlog::to_hex(context.ubo_data[SCE_GXM_REAL_MAX_UNIFORM_BUFFER], 16));
    }

    const bool use_memory_mapping = context.state.features.enable_memory_mapping;

    // update uniforms if needed
    // first update the buffer and texture count
    const auto &vert_render_data = context.record.vertex_program_binding->vertex_program;
    const auto &frag_render_data = context.record.fragment_program_binding->fragment_program;

    if (use_memory_mapping) {
        const bool pad_table = context.state.features.pad_buffer_address_table;
        context.curr_vert_ublock.set_buffer_count(shader::RenderVertUniformBlockExtended::get_table_entries(vert_render_data->buffer_count, pad_table));
        uint16_t frag_entries = shader::RenderFragUniformBlockExtended::get_table_entries(frag_render_data->buffer_count, pad_table);
        if (frag_render_data->derives_depth_from_memory) {
            context.state.surface_cache.fill_upscaled_table(context, *frag_render_data, frag_entries);
            frag_entries += shader::upscaled_table_entries(frag_render_data->buffer_count);
        }
        context.curr_frag_ublock.set_buffer_count(frag_entries);
    }

    if (context.state.features.use_texture_viewport) {
        context.curr_vert_ublock.set_texture_count(vert_render_data->texture_count);
        context.curr_frag_ublock.set_texture_count(frag_render_data->texture_count);
    }

    context.curr_vert_ublock.set_literals(vert_render_data->literals);
    context.curr_frag_ublock.set_literals(frag_render_data->literals);

    const bool flat_depth = !context.record.viewport_flat && context.record.z_scale == 0.0f && context.record.z_offset >= 0.0f && context.record.z_offset <= 1.0f;
    const float min_depth = flat_depth ? context.record.z_offset : 0.0f;
    const float max_depth = flat_depth ? context.record.z_offset : 1.0f;
    if (context.viewport.minDepth != min_depth || context.viewport.maxDepth != max_depth) {
        context.viewport.minDepth = min_depth;
        context.viewport.maxDepth = max_depth;
        context.render_cmd.setViewport(0, context.viewport);
        if (flat_depth)
            LOG_INFO_ONCE("Draws with a flat depth (viewport z scale 0, z offset {}) take it from the viewport depth range", context.record.z_offset);
    }

    auto &vert_ublock = context.curr_vert_ublock.base_block;
    vert_ublock.viewport_flip = context.record.viewport_flip;
    vert_ublock.viewport_flag = (context.record.viewport_flat) ? 0.0f : 1.0f;
    vert_ublock.z_offset = flat_depth ? 0.5f : context.record.z_offset;
    vert_ublock.z_scale = context.record.z_scale;
    vert_ublock.far_clip = draw_drops_fragments_beyond_far_plane(context.record) ? 1.0f : 0.0f;
    vert_ublock.screen_width = context.render_target->width / context.state.res_multiplier;
    vert_ublock.screen_height = context.render_target->height / context.state.res_multiplier;

    if (context.curr_vert_ublock.changed || memcmp(&context.prev_vert_ublock, &vert_ublock, sizeof(vert_ublock)) != 0) {
        // TODO: this intermediate step can be avoided
        context.curr_vert_ublock.copy_to(context.shader_info_temp);
        context.vertex_info_uniform_buffer.allocate(context.prerender_cmd, context.curr_vert_ublock.get_size(), context.shader_info_temp);
        memcpy(&context.prev_vert_ublock, &vert_ublock, sizeof(vert_ublock));
    }

    auto &frag_ublock = context.curr_frag_ublock.base_block;
    frag_ublock.writing_mask = context.record.writing_mask;
    {
        const auto &bound_fragment = context.record.fragment_program_binding->fragment_program;
        frag_ublock.color_write_mask = static_cast<float>(gxm::one_channel_write_mask(bound_fragment->color_write_mask, context.record.color_surface.colorFormat));
    }
    frag_ublock.res_multiplier = context.state.res_multiplier;
    frag_ublock.use_raw_image = (context.state.features.preserve_f16_nan_as_u16
                                    && context.record.color_base_format == SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16
                                    && context.state.surface_cache.current_surface_raw_is_valid())
        ? 1.0f
        : 0.0f;
    const bool has_msaa = context.render_target->multisample_mode;
    const bool has_downscale = context.record.color_surface.downscale;
    if (has_msaa && !has_downscale)
        frag_ublock.res_multiplier *= 2;
    else if (!has_msaa && has_downscale)
        frag_ublock.res_multiplier /= 2;

    // Cast-sampler UV re-anchor inputs
    frag_ublock.cast_sampler_mask = static_cast<float>(context.curr_frag_ublock.cast_sampler_bits);
    frag_ublock.cast_phase_mask = static_cast<float>(context.curr_frag_ublock.cast_phase_bits);
    frag_ublock.raw_cast_mask = static_cast<float>(context.curr_frag_ublock.raw_cast_bits);
    frag_ublock.inv_frag_width = 1.0f / static_cast<float>(context.render_target->width);
    frag_ublock.inv_frag_height = 1.0f / static_cast<float>(context.render_target->height);
    if (context.curr_frag_ublock.cast_sampler_bits != 0 || context.curr_frag_ublock.cast_phase_bits != 0) {
        static uint64_t reanchor_log_n = 0;
        if (reanchor_log_n < 16 || (reanchor_log_n % 512) == 0)
            LOG_INFO("UV re-anchor: mask=0x{:X} phase=0x{:X} rt={}x{} res_mult={} surface_orig={}x{}",
                context.curr_frag_ublock.cast_sampler_bits, context.curr_frag_ublock.cast_phase_bits,
                context.render_target->width, context.render_target->height,
                frag_ublock.res_multiplier, context.record.color_surface.width, context.record.color_surface.height);
        reanchor_log_n++;
    }

    if (context.curr_frag_ublock.changed || memcmp(&context.prev_frag_ublock, &frag_ublock, sizeof(frag_ublock)) != 0) {
        // TODO: this intermediate step can be avoided
        context.curr_frag_ublock.copy_to(context.shader_info_temp);
        context.fragment_info_uniform_buffer.allocate(context.prerender_cmd, context.curr_frag_ublock.get_size(), context.shader_info_temp);
        memcpy(&context.prev_frag_ublock, &frag_ublock, sizeof(frag_ublock));
    }

    // create, update and bind descriptors (uniforms and textures)
    draw_bind_descriptors(context, mem);

    // Upload index data.
    vk::IndexType index_type = (format == SCE_GXM_INDEX_FORMAT_U16) ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const size_t index_size = (format == SCE_GXM_INDEX_FORMAT_U16) ? 2 : 4;

    uint32_t max_index = 0;
    const uint32_t index_bytes = static_cast<uint32_t>(index_size * count);
    // the game may already have reused its index memory so prefer the copy taken when the scene was kicked
    const uint8_t *index_copy = use_memory_mapping ? renderer::stream_snapshot_get(index_snapshot, index_bytes) : nullptr;
    if (index_copy) {
        if (context.state.mapping_method == MappingMethod::DoubleBuffer) {
            if (format == SCE_GXM_INDEX_FORMAT_U16) {
                const uint16_t *data = reinterpret_cast<const uint16_t *>(index_copy);
                max_index = *std::max_element(&data[0], &data[count]);
            } else {
                const uint32_t *data = reinterpret_cast<const uint32_t *>(index_copy);
                max_index = *std::max_element(&data[0], &data[count]);
            }
        }
        if (!context.vertex_stream_ring_buffer.handle())
            context.vertex_stream_ring_buffer.create();
        context.vertex_ring_make_room(index_bytes);
        context.vertex_stream_ring_buffer.allocate(context.prerender_cmd, index_bytes, index_copy);
        context.render_cmd.bindIndexBuffer(context.vertex_stream_ring_buffer.handle(), context.vertex_stream_ring_buffer.data_offset, index_type);
    } else if (use_memory_mapping) {
        auto [buffer, offset] = context.state.get_matching_mapping(indices);
        if (context.state.mapping_method == MappingMethod::DoubleBuffer) {
            TrappedBuffer *trapped_buffer = context.state.buffer_trapping.access_buffer(indices.address(), count * index_size, mem);
            if (trapped_buffer->extra == ~0) {
                // store the max element in extra
                if (format == SCE_GXM_INDEX_FORMAT_U16) {
                    uint16_t *data = indices.cast<uint16_t>().get(mem);
                    trapped_buffer->extra = *std::max_element(&data[0], &data[count]);
                } else {
                    uint32_t *data = indices.cast<uint32_t>().get(mem);
                    trapped_buffer->extra = *std::max_element(&data[0], &data[count]);
                }
            }
            max_index = trapped_buffer->extra;
        }
        context.render_cmd.bindIndexBuffer(buffer, offset, index_type);
    } else {
        const size_t index_buffer_size = index_size * count;
        context.index_stream_ring_buffer.allocate(context.prerender_cmd, index_buffer_size, indices_ptr);
        context.render_cmd.bindIndexBuffer(context.index_stream_ring_buffer.handle(), context.index_stream_ring_buffer.data_offset, index_type);
    }

    // bind the vertex streams
    bind_vertex_streams(context, mem, instance_count, max_index, vertex_offset);

    // Turnip on Adreno 6xx: a draw with another pipeline than the previous draw waits for the draws before it
    if (context.state.wait_on_pipeline_switch && context.current_pipeline != context.last_draw_pipeline && context.record.color_surface.data) {
        context.render_cmd.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eFragmentShader,
            vk::DependencyFlagBits::eByRegion, {}, {}, {});
    }
    context.last_draw_pipeline = context.current_pipeline;

    context.state.gpu_trace.count_draw(static_cast<uint32_t>(count) * instance_count);
    if (split_draw) {
        draw_reading_split(context, split_size, static_cast<uint32_t>(count), instance_count, vertex_offset, split_chunked);
    } else {
        context.render_cmd.drawIndexed(count, instance_count, 0, vertex_offset, 0);
        context.pass_vertices += static_cast<uint64_t>(count) * instance_count;
    }
    if (reading_draw) {
        context.pass_has_fetch = true;
        if (fetch_passes)
            LOG_INFO_ONCE("Stock Adreno driver without raster-order access: render passes that read the framebuffer are kept to {} vertices and their draws are split", FETCH_PASS_VERTEX_BUDGET);
    }

    if (vertex_stores && context.vertex_store_pipeline) {
        if (fetch_passes)
            fetch_pass_make_room(context, static_cast<uint64_t>(count) * instance_count, false);
        const vk::Rect2D area = context.curr_renderpass_info.renderArea;
        const float grid = (area.extent.width >= 32 && area.extent.height >= 32) ? 32.0f : 1.0f;
        context.render_cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, context.vertex_store_pipeline);
        context.render_cmd.setViewport(0, vk::Viewport{ static_cast<float>(area.offset.x), static_cast<float>(area.offset.y), grid, grid, 0.0f, 1.0f });
        context.render_cmd.setScissor(0, area);
        context.render_cmd.drawIndexed(count, instance_count, 0, vertex_offset, 0);
        context.pass_vertices += static_cast<uint64_t>(count) * instance_count;
        context.render_cmd.setViewport(0, context.viewport);
        context.render_cmd.setScissor(0, context.scissor);
        context.render_cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, context.current_pipeline);
        context.vertex_store_draws++;
    }

    context.vertex_uniform_storage_allocated = false;
    context.fragment_uniform_storage_allocated = false;
}

} // namespace renderer::vulkan
