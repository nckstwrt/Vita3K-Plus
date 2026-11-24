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

#include <renderer/vulkan/gxm_to_vulkan.h>

#include <gxm/functions.h>
#include <renderer/functions.h>

#include <util/log.h>

namespace renderer::vulkan {

void sync_clipping(VKContext &context) {
    if (!context.render_target)
        return;

    const float res_multiplier = context.state.res_multiplier * context.surface_downscale;

    const int scissor_x = context.record.region_clip_min.x;
    const int scissor_y = context.record.region_clip_min.y;

    const unsigned int scissor_w = std::max(context.record.region_clip_max.x - context.record.region_clip_min.x + 1, 0);
    const unsigned int scissor_h = std::max(context.record.region_clip_max.y - context.record.region_clip_min.y + 1, 0);

    switch (context.record.region_clip_mode) {
    case SCE_GXM_REGION_CLIP_NONE:
        // make the scissor the size of the framebuffer
        context.scissor = vk::Rect2D{ { 0, 0 }, { context.render_target->width, context.render_target->height } };
        break;
    case SCE_GXM_REGION_CLIP_ALL:
        context.scissor = vk::Rect2D{};
        break;
    case SCE_GXM_REGION_CLIP_OUTSIDE:
        context.scissor = vk::Rect2D{
            { static_cast<int32_t>(scissor_x * res_multiplier), static_cast<int32_t>(scissor_y * res_multiplier) },
            { scaled_size(scissor_w, res_multiplier, "scissor width"), scaled_size(scissor_h, res_multiplier, "scissor height") }
        };
        break;
    case SCE_GXM_REGION_CLIP_INSIDE:
        // TODO: Implement SCE_GXM_REGION_CLIP_INSIDE
        LOG_WARN("STUB SCE_GXM_REGION_CLIP_INSIDE");
        context.scissor = vk::Rect2D{ { 0, 0 }, { context.render_target->width, context.render_target->height } };
        break;
    }

    // Vulkan does not allow the offset to be negative
    if (context.scissor.offset.x < 0) {
        context.scissor.extent.width = std::max(context.scissor.extent.width - context.scissor.offset.x, 0U);
        context.scissor.offset.x = 0;
    }

    if (context.scissor.offset.y < 0) {
        context.scissor.extent.height = std::max(context.scissor.extent.height - context.scissor.offset.y, 0U);
        context.scissor.offset.y = 0;
    }

    if (context.macrotile_replay.active) {
        const int32_t tile_x0 = static_cast<int32_t>(context.macrotile_replay.pass_x) * context.render_target->macroblock_width;
        const int32_t tile_y0 = static_cast<int32_t>(context.macrotile_replay.pass_y) * context.render_target->macroblock_height;
        const int32_t x0 = std::max(context.scissor.offset.x, tile_x0);
        const int32_t y0 = std::max(context.scissor.offset.y, tile_y0);
        const int32_t x1 = std::min(context.scissor.offset.x + static_cast<int32_t>(context.scissor.extent.width), tile_x0 + static_cast<int32_t>(context.render_target->macroblock_width));
        const int32_t y1 = std::min(context.scissor.offset.y + static_cast<int32_t>(context.scissor.extent.height), tile_y0 + static_cast<int32_t>(context.render_target->macroblock_height));
        context.scissor = vk::Rect2D{ { x0, y0 }, { static_cast<uint32_t>(std::max(x1 - x0, 0)), static_cast<uint32_t>(std::max(y1 - y0, 0)) } };
    }

    if (!context.is_recording)
        return;

    context.render_cmd.setScissor(0, context.scissor);
}

void sync_stencil_func(VKContext &context, const bool is_back) {
    if (!context.is_recording)
        return;

    vk::StencilFaceFlags face;
    GxmStencilStateValues *state;
    if (context.record.two_sided == SCE_GXM_TWO_SIDED_DISABLED) {
        // the back state is not used when two sided is disabled
        if (is_back)
            return;

        face = vk::StencilFaceFlagBits::eFrontAndBack;
        state = &context.record.front_stencil_state_values;
    } else {
        // GXM gives its front two-sided state to clockwise triangles
        face = is_back ? vk::StencilFaceFlagBits::eFront : vk::StencilFaceFlagBits::eBack;
        state = is_back ? &context.record.back_stencil_state_values : &context.record.front_stencil_state_values;
    }

    const bool vulkan_front = face != vk::StencilFaceFlags(vk::StencilFaceFlagBits::eBack);
    context.render_cmd.setStencilCompareMask(face, (context.stencil_compare_mask_zeroed && vulkan_front) ? 0 : state->compare_mask);
    context.render_cmd.setStencilReference(face, state->ref);
    context.render_cmd.setStencilWriteMask(face, state->write_mask);
}

// Turnip decides LRZ writes from the blend state alone
bool fetch_draw_stops_lrz_write(const VKState &state, const GxmRecordState &record, const SceGxmProgram &fragment_program) {
    return state.is_mesa_turnip && state.features.direct_fragcolor && fragment_program.is_frag_color_used() && !fragment_program.has_no_effect()
        && record.front_side_fragment_program_mode != SCE_GXM_FRAGMENT_PROGRAM_DISABLED
        && record.front_depth_write_mode == SCE_GXM_DEPTH_WRITE_ENABLED
        && record.front_stencil_state_op.func == SCE_GXM_STENCIL_FUNC_ALWAYS
        && (record.two_sided != SCE_GXM_TWO_SIDED_ENABLED || record.back_stencil_state_op.func == SCE_GXM_STENCIL_FUNC_ALWAYS);
}

vk::PipelineDepthStencilStateCreateInfo draw_depth_stencil_state(const VKState &state, const GxmRecordState &record, const SceGxmProgram &fragment_program) {
    const auto op_state = [](const GxmStencilStateOp &op) {
        return vk::StencilOpState{
            .failOp = translate_stencil_op(op.stencil_fail),
            .passOp = translate_stencil_op(op.depth_pass),
            .depthFailOp = translate_stencil_op(op.depth_fail),
            .compareOp = translate_stencil_func(op.func)
        };
    };
    const bool two_sided = (record.two_sided == SCE_GXM_TWO_SIDED_ENABLED);
    vk::PipelineDepthStencilStateCreateInfo ds_info{
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = (record.front_depth_write_mode == SCE_GXM_DEPTH_WRITE_ENABLED),
        .depthCompareOp = translate_depth_func(record.front_depth_func),
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = VK_TRUE,
        // GXM gives its front two-sided state to clockwise triangles
        .front = op_state(two_sided ? record.back_stencil_state_op : record.front_stencil_state_op),
        .back = op_state(record.front_stencil_state_op)
    };
    if (fetch_draw_stops_lrz_write(state, record, fragment_program)) {
        ds_info.front.compareOp = vk::CompareOp::eEqual;
        ds_info.front.failOp = vk::StencilOp::eKeep;
    }
    return ds_info;
}

void sync_dynamic_depth_stencil(VKContext &context, const SceGxmProgram &fragment_program) {
    const vk::PipelineDepthStencilStateCreateInfo ds = draw_depth_stencil_state(context.state, context.record, fragment_program);
    const vk::CullModeFlags cull = translate_cull_mode(context.record.cull_mode);
    const VKContext::DynamicDepthStencil wanted{
        .cull_mode = static_cast<VkCullModeFlags>(cull),
        .depth_write = ds.depthWriteEnable,
        .depth_compare = static_cast<uint32_t>(ds.depthCompareOp),
        .stencil_ops = { static_cast<uint32_t>(ds.front.failOp), static_cast<uint32_t>(ds.front.passOp), static_cast<uint32_t>(ds.front.depthFailOp),
            static_cast<uint32_t>(ds.front.compareOp), static_cast<uint32_t>(ds.back.failOp), static_cast<uint32_t>(ds.back.passOp),
            static_cast<uint32_t>(ds.back.depthFailOp), static_cast<uint32_t>(ds.back.compareOp) }
    };
    if (context.dynamic_depth_stencil_set && wanted == context.dynamic_depth_stencil)
        return;
    context.render_cmd.setCullModeEXT(cull);
    context.render_cmd.setDepthWriteEnableEXT(ds.depthWriteEnable);
    context.render_cmd.setDepthCompareOpEXT(ds.depthCompareOp);
    context.render_cmd.setStencilOpEXT(vk::StencilFaceFlagBits::eFront, ds.front.failOp, ds.front.passOp, ds.front.depthFailOp, ds.front.compareOp);
    context.render_cmd.setStencilOpEXT(vk::StencilFaceFlagBits::eBack, ds.back.failOp, ds.back.passOp, ds.back.depthFailOp, ds.back.compareOp);
    context.dynamic_depth_stencil = wanted;
    context.dynamic_depth_stencil_set = true;
}

void sync_depth_bias(VKContext &context) {
    if (!context.is_recording)
        return;

    // The slope factor applies per raster pixel
    context.render_cmd.setDepthBias(static_cast<float>(context.record.depth_bias_unit), 0.0, static_cast<float>(context.record.depth_bias_slope) * context.state.res_multiplier);
}

void sync_depth_data(VKContext &context) {
    if (context.record.depth_stencil_surface.force_load)
        return;

    vk::ClearDepthStencilValue clear_value{
        .depth = context.record.depth_stencil_surface.background_depth
    };
    vk::ClearAttachment clear_attachment{
        .aspectMask = vk::ImageAspectFlagBits::eDepth,
        .clearValue = { .depthStencil = clear_value }
    };
    vk::ClearRect clear_rect{
        .rect = vk::Rect2D{
            .offset = { 0, 0 },
            .extent = { context.render_target->width, context.render_target->height } },
        .baseArrayLayer = 0,
        .layerCount = 1
    };
    context.render_cmd.clearAttachments(clear_attachment, clear_rect);
}

void sync_stencil_data(VKContext &context, const MemState &mem) {
    if (context.record.depth_stencil_surface.force_load)
        return;

    vk::ClearDepthStencilValue clear_value{
        .stencil = context.record.depth_stencil_surface.stencil
    };
    vk::ClearAttachment clear_attachment{
        .aspectMask = vk::ImageAspectFlagBits::eStencil,
        .clearValue = { .depthStencil = clear_value }
    };
    vk::ClearRect clear_rect{
        .rect = vk::Rect2D{
            .offset = { 0, 0 },
            .extent = { context.render_target->width, context.render_target->height } },
        .baseArrayLayer = 0,
        .layerCount = 1
    };
    context.render_cmd.clearAttachments(clear_attachment, clear_rect);
}

void sync_point_line_width(VKContext &context, const bool is_front) {
    if (!context.is_recording)
        return;

    if (is_front && context.state.physical_device_features.wideLines)
        context.render_cmd.setLineWidth(context.record.line_width * context.state.res_multiplier);
}

void sync_viewport_flat(VKContext &context) {
    context.viewport = vk::Viewport{
        .x = 0.0f,
        .y = 0.0f,
        .width = static_cast<float>(context.render_target->width),
        .height = static_cast<float>(context.render_target->height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };

    if (!context.is_recording)
        return;
    constexpr bool log_gxm_scene_viewport = false; // pairs with log_gxm_scene_state in context.cpp
    if (log_gxm_scene_viewport && !context.gxmscene_viewport_logged) {
        context.gxmscene_viewport_logged = true;
        LOG_INFO("[GXMSCENE]   FLAT viewport x={} y={} w={} h={}",
            context.viewport.x, context.viewport.y, context.viewport.width, context.viewport.height);
    }
    context.render_cmd.setViewport(0, context.viewport);
}

void sync_viewport_real(VKContext &context, const float xOffset, const float yOffset, const float zOffset,
    const float xScale, const float yScale, const float zScale) {
    if (xScale < 0)
        LOG_ERROR("Game is using a viewport with negative width!");

    const float w = std::abs(2 * xScale);
    const float h = 2 * yScale;
    const float x = xOffset - std::abs(xScale);
    const float y = yOffset - yScale;

    const float res_multiplier = context.state.res_multiplier * context.surface_downscale;

    // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkViewport.html
    // https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vertexpostproc-viewport
    // on gxm: x_f = xOffset + xScale * (x / w)
    // on vulkan: x_f = (x + width/2) + width/2 * (x / w)
    // the depth viewport is applied directly in the shader
    context.viewport = vk::Viewport{
        .x = x * res_multiplier,
        .y = y * res_multiplier,
        .width = w * res_multiplier,
        .height = h * res_multiplier,
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };

    if (!context.is_recording)
        return;
    constexpr bool log_gxm_scene_viewport = false; // pairs with log_gxm_scene_state in context.cpp
    if (log_gxm_scene_viewport && !context.gxmscene_viewport_logged) {
        context.gxmscene_viewport_logged = true;
        LOG_INFO("[GXMSCENE]   GUEST viewport x={} y={} w={} h={} (xOffset={} yOffset={} xScale={} yScale={}) rt extent={}x{}",
            context.viewport.x, context.viewport.y, context.viewport.width, context.viewport.height,
            xOffset, yOffset, xScale, yScale,
            context.render_target ? context.render_target->width : 0,
            context.render_target ? context.render_target->height : 0);
    }
    context.render_cmd.setViewport(0, context.viewport);
}

void sync_visibility_buffer(VKContext &context, Ptr<uint32_t> buffer, uint32_t stride) {
    if (!buffer) {
        context.current_visibility_buffer = nullptr;
        return;
    }

    auto ite = context.visibility_buffers.find(buffer.address());
    if (ite == context.visibility_buffers.end()) {
        // create a new query pool
        vk::QueryPoolCreateInfo pool_info{
            .queryType = vk::QueryType::eOcclusion,
            .queryCount = static_cast<uint32_t>(stride / sizeof(uint32_t))
        };
        vk::QueryPool query_pool = context.state.device.createQueryPool(pool_info);

        context.visibility_buffers[buffer.address()] = { buffer.address(), nullptr, 0, static_cast<uint32_t>(stride / sizeof(uint32_t)), query_pool };
        ite = context.visibility_buffers.find(buffer.address());

        std::tie(ite->second.gpu_buffer, ite->second.buffer_offset) = context.state.get_matching_mapping(buffer.cast<void>());
        // the + 1 is to make computing the ranges easier in context.cpp
        ite->second.queries_used.resize(ite->second.size + 1, false);
    }

    context.current_visibility_buffer = &ite->second;
}

void sync_visibility_index(VKContext &context, bool enable, uint32_t index, bool is_increment) {
    if (context.current_visibility_buffer == nullptr) {
        context.current_query_idx = enable ? index : -1;
        context.is_query_op_increment = is_increment;
        return;
    }

    if (index >= context.current_visibility_buffer->size) {
        LOG_WARN_ONCE("Using visibility index {} which is too big for the buffer", index);
        index = 0;
    }

    if (!enable) {
        if (context.is_in_query) {
            context.render_cmd.endQuery(context.current_visibility_buffer->query_pool, context.current_query_idx);
            context.is_in_query = false;
        }

        context.current_query_idx = -1;
        return;
    }

    // do not end the query if it's the same index
    if (context.is_in_query && context.current_query_idx != index) {
        context.render_cmd.endQuery(context.current_visibility_buffer->query_pool, context.current_query_idx);
        context.is_in_query = false;
    }
    context.current_query_idx = index;
    context.is_query_op_increment = is_increment;
}

void refresh_pipeline(VKContext &context) {
    context.refresh_pipeline = true;
}

} // namespace renderer::vulkan
