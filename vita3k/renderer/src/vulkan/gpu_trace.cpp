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

#include <renderer/vulkan/gpu_trace.h>

#include <renderer/vulkan/state.h>
#include <util/log.h>

#include <algorithm>
#include <bit>
#include <chrono>

namespace renderer::vulkan {

static constexpr size_t WORK_RING = 16384;
static constexpr size_t SUBMIT_RING = 4096;

static VKState *traced = nullptr;
// the driver's own functions
static vk::detail::DispatchLoaderDynamic driver;

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// These replace the functions of the dispatcher so that work recorded anywhere in the renderer is seen
struct GpuTraceHooks {
    static TracedImage name(const VkImage image) {
        TracedImage named{ .image = image };
        if (std::this_thread::get_id() == traced->gpu_trace.render_thread)
            traced->surface_cache.name_image(named);
        return named;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL begin_command_buffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
        GpuTrace &trace = traced->gpu_trace;
        {
            const std::lock_guard<std::mutex> lock(trace.mutex);
            trace.recordings[cmd] = { ++trace.recording_ids };
        }
        return driver.vkBeginCommandBuffer(cmd, info);
    }

    static VKAPI_ATTR VkResult VKAPI_CALL queue_submit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence) {
        GpuTrace &trace = traced->gpu_trace;
        {
            const std::lock_guard<std::mutex> lock(trace.mutex);
            const int64_t now = now_us();
            for (uint32_t i = 0; i < count; i++) {
                for (uint32_t k = 0; k < submits[i].commandBufferCount; k++) {
                    const auto recording = trace.recordings.find(submits[i].pCommandBuffers[k]);
                    if (recording == trace.recordings.end())
                        continue;
                    const uint64_t order = ++trace.submissions;
                    trace.submitted[order % SUBMIT_RING] = { recording->second.id, order, now };
                    trace.recordings.erase(recording);
                }
            }
        }
        return driver.vkQueueSubmit(queue, count, submits, fence);
    }

    static VKAPI_ATTR void VKAPI_CALL begin_render_pass(VkCommandBuffer cmd, const VkRenderPassBeginInfo *info, VkSubpassContents contents) {
        const VkRect2D &area = info->renderArea;
        traced->gpu_trace.add(cmd, { .what = "render pass", .area = { 0, 0, 0, 0, area.offset.x, area.offset.y, static_cast<int32_t>(area.extent.width), static_cast<int32_t>(area.extent.height) }, .count = info->clearValueCount });
        driver.vkCmdBeginRenderPass(cmd, info, contents);
    }

    static VKAPI_ATTR void VKAPI_CALL bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipeline pipeline) {
        if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
            traced->gpu_trace.compute = traced->surface_cache.name_compute_pipeline(pipeline);
        driver.vkCmdBindPipeline(cmd, bind_point, pipeline);
    }

    static VKAPI_ATTR void VKAPI_CALL dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
        traced->gpu_trace.add(cmd, { .what = traced->gpu_trace.compute, .area = { 0, 0, 0, 0, 0, 0, static_cast<int32_t>(x), static_cast<int32_t>(y) }, .count = x * y * z });
        driver.vkCmdDispatch(cmd, x, y, z);
    }

    static VKAPI_ATTR void VKAPI_CALL draw(VkCommandBuffer cmd, uint32_t vertices, uint32_t instances, uint32_t first_vertex, uint32_t first_instance) {
        traced->gpu_trace.add(cmd, { .what = "screen or overlay draw", .count = vertices * instances });
        driver.vkCmdDraw(cmd, vertices, instances, first_vertex, first_instance);
    }

    static VKAPI_ATTR void VKAPI_CALL copy_image(VkCommandBuffer cmd, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageCopy *regions) {
        const VkImageCopy &r = regions[0];
        const int32_t width = static_cast<int32_t>(r.extent.width), height = static_cast<int32_t>(r.extent.height);
        traced->gpu_trace.add(cmd, { .what = "image copy", .source = name(source), .target = name(target), .area = { r.srcOffset.x, r.srcOffset.y, width, height, r.dstOffset.x, r.dstOffset.y, width, height }, .count = count });
        driver.vkCmdCopyImage(cmd, source, source_layout, target, target_layout, count, regions);
    }

    static VKAPI_ATTR void VKAPI_CALL blit_image(VkCommandBuffer cmd, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageBlit *regions, VkFilter filter) {
        const VkOffset3D *s = regions[0].srcOffsets, *t = regions[0].dstOffsets;
        traced->gpu_trace.add(cmd, { .what = "image blit", .source = name(source), .target = name(target), .area = { s[0].x, s[0].y, s[1].x - s[0].x, s[1].y - s[0].y, t[0].x, t[0].y, t[1].x - t[0].x, t[1].y - t[0].y }, .count = count });
        driver.vkCmdBlitImage(cmd, source, source_layout, target, target_layout, count, regions, filter);
    }

    static VKAPI_ATTR void VKAPI_CALL copy_buffer_to_image(VkCommandBuffer cmd, VkBuffer source, VkImage target, VkImageLayout layout, uint32_t count, const VkBufferImageCopy *regions) {
        const VkBufferImageCopy &r = regions[0];
        traced->gpu_trace.add(cmd, { .what = "buffer to image copy", .target = name(target), .area = { 0, 0, 0, 0, r.imageOffset.x, r.imageOffset.y, static_cast<int32_t>(r.imageExtent.width), static_cast<int32_t>(r.imageExtent.height) }, .count = count });
        driver.vkCmdCopyBufferToImage(cmd, source, target, layout, count, regions);
    }

    static VKAPI_ATTR void VKAPI_CALL copy_image_to_buffer(VkCommandBuffer cmd, VkImage source, VkImageLayout layout, VkBuffer target, uint32_t count, const VkBufferImageCopy *regions) {
        const VkBufferImageCopy &r = regions[0];
        traced->gpu_trace.add(cmd, { .what = "image to buffer copy", .source = name(source), .area = { r.imageOffset.x, r.imageOffset.y, static_cast<int32_t>(r.imageExtent.width), static_cast<int32_t>(r.imageExtent.height) }, .count = count });
        driver.vkCmdCopyImageToBuffer(cmd, source, layout, target, count, regions);
    }

    static VKAPI_ATTR void VKAPI_CALL clear_color_image(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, const VkClearColorValue *value, uint32_t count, const VkImageSubresourceRange *ranges) {
        traced->gpu_trace.add(cmd, { .what = "colour clear", .target = name(image), .count = count });
        driver.vkCmdClearColorImage(cmd, image, layout, value, count, ranges);
    }

    static VKAPI_ATTR void VKAPI_CALL clear_depth_image(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, const VkClearDepthStencilValue *value, uint32_t count, const VkImageSubresourceRange *ranges) {
        traced->gpu_trace.add(cmd, { .what = "depth clear", .target = name(image), .count = count });
        driver.vkCmdClearDepthStencilImage(cmd, image, layout, value, count, ranges);
    }
};

void GpuTrace::start(VKState &state) {
    traced = &state;
    ring.resize(WORK_RING);
    submitted.resize(SUBMIT_RING);

    auto &functions = VULKAN_HPP_DEFAULT_DISPATCHER;
    driver = functions;
    functions.vkBeginCommandBuffer = GpuTraceHooks::begin_command_buffer;
    functions.vkQueueSubmit = GpuTraceHooks::queue_submit;
    functions.vkCmdBeginRenderPass = GpuTraceHooks::begin_render_pass;
    functions.vkCmdBindPipeline = GpuTraceHooks::bind_pipeline;
    functions.vkCmdDispatch = GpuTraceHooks::dispatch;
    functions.vkCmdDraw = GpuTraceHooks::draw;
    functions.vkCmdCopyImage = GpuTraceHooks::copy_image;
    functions.vkCmdBlitImage = GpuTraceHooks::blit_image;
    functions.vkCmdCopyBufferToImage = GpuTraceHooks::copy_buffer_to_image;
    functions.vkCmdCopyImageToBuffer = GpuTraceHooks::copy_image_to_buffer;
    functions.vkCmdClearColorImage = GpuTraceHooks::clear_color_image;
    functions.vkCmdClearDepthStencilImage = GpuTraceHooks::clear_depth_image;
}

uint64_t GpuTrace::add(const vk::CommandBuffer cmd, Work work) {
    uint64_t serial;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto recording = recordings.find(cmd);
        work.recording = recording == recordings.end() ? 0 : recording->second.id;
        serial = work.serial = ++serials;
        ring[serial % WORK_RING] = work;
    }
    driver.vkCmdSetCheckpointNV(cmd, std::bit_cast<const void *>(serial));
    return serial;
}

void GpuTrace::add_pipeline(VKContext &context, const uint32_t primitive) {
    if (ring.empty())
        return;
    render_thread = std::this_thread::get_id();

    const GxmRecordState &record = context.record;
    const VKFragmentProgram &fragment_program = *reinterpret_cast<const VKFragmentProgram *>(record.fragment_program_binding->fragment_program.get());
    const vk::Rect2D &scissor = context.scissor;
    const vk::Viewport &viewport = context.viewport;

    Work work{ .what = "draws" };
    work.source = { .role = "depth surface", .address = record.depth_stencil_surface.depth_data.address() };
    work.target = { .role = "colour surface", .address = record.color_surface.data.address(), .width = record.color_surface.width, .height = record.color_surface.height, .format = context.current_color_format };
    work.area = { static_cast<int32_t>(viewport.x), static_cast<int32_t>(viewport.y), static_cast<int32_t>(viewport.width), static_cast<int32_t>(viewport.height), scissor.offset.x, scissor.offset.y, static_cast<int32_t>(scissor.extent.width), static_cast<int32_t>(scissor.extent.height) };
    work.vertex_program = record.vertex_program_binding->vertex_program->hash;
    work.fragment_program = fragment_program.hash;
    work.interlocked = context.state.features.support_shader_interlock && record.fragment_program_binding->program()->is_frag_color_used() && !fragment_program.fetches_without_lock;
    work.primitive = primitive;
    work.scene = context.scene_timestamp;
    current_draws = add(context.render_cmd, work);
}

void GpuTrace::count_draw(const uint32_t vertices) {
    if (ring.empty())
        return;
    const std::lock_guard<std::mutex> lock(mutex);
    Work &work = ring[current_draws % WORK_RING];
    if (work.serial != current_draws)
        return;
    work.draws++;
    work.count += vertices;
    work.largest_draw = std::max(work.largest_draw, vertices);
}

std::string GpuTrace::describe(const Work &work) {
    const auto image_text = [](const TracedImage &named) {
        if (!named.role)
            return named.image ? fmt::format("image 0x{:X}", std::bit_cast<uint64_t>(static_cast<VkImage>(named.image))) : std::string("-");
        return fmt::format("{} 0x{:08X} {}x{} {}", named.role, named.address, named.width, named.height, vk::to_string(named.format));
    };
    const std::array<int32_t, 8> &a = work.area;
    if (work.draws || work.scene)
        return fmt::format("draws: fragment {} vertex {}{} | {} draws of primitive 0x{:X}, {} vertices, the largest {} | {} | depth 0x{:08X} | viewport {},{} {}x{} scissor {},{} {}x{} | scene {}",
            hex_string(work.fragment_program), hex_string(work.vertex_program), work.interlocked ? " WITH PIXEL LOCK" : "", work.draws, work.primitive, work.count, work.largest_draw,
            image_text(work.target), work.source.address, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], work.scene);
    return fmt::format("{}: {} {},{} {}x{} -> {} {},{} {}x{} ({})", work.what ? work.what : "compute", image_text(work.source), a[0], a[1], a[2], a[3], image_text(work.target), a[4], a[5], a[6], a[7], work.count);
}

void GpuTrace::report(const vk::Queue queue) {
    if (ring.empty())
        return;

    uint32_t count = 0;
    driver.vkGetQueueCheckpointDataNV(queue, &count, nullptr);
    std::vector<VkCheckpointDataNV> checkpoints(count, { VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV });
    driver.vkGetQueueCheckpointDataNV(queue, &count, checkpoints.data());

    const std::lock_guard<std::mutex> lock(mutex);
    const int64_t now = now_us();
    std::unordered_map<uint64_t, const Recording *> order;
    for (const Recording &recording : submitted)
        if (recording.id)
            order[recording.id] = &recording;

    // in the order the GPU runs it
    std::vector<std::pair<const Recording *, const Work *>> works;
    for (const Work &work : ring)
        if (const auto it = order.find(work.recording); work.serial && it != order.end())
            works.emplace_back(it->second, &work);
    std::sort(works.begin(), works.end(), [](const auto &l, const auto &r) {
        return l.first->order != r.first->order ? l.first->order < r.first->order : l.second->serial < r.second->serial;
    });

    size_t unfinished = works.size();
    size_t started = works.size();
    for (const VkCheckpointDataNV &checkpoint : checkpoints) {
        const uint64_t serial = std::bit_cast<uint64_t>(checkpoint.pCheckpointMarker);
        const size_t position = std::find_if(works.begin(), works.end(), [&](const auto &work) { return work.second->serial == serial; }) - works.begin();
        LOG_CRITICAL("[DEVLOSS] GPU marker at {}: work #{}{}", vk::to_string(vk::PipelineStageFlags(checkpoint.stage)), serial, position == works.size() ? " (not among the kept work)" : "");
        if (checkpoint.stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)
            started = position;
        else if (checkpoint.stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
            unfinished = position;
    }
    const bool known = unfinished < works.size();
    if (!known)
        unfinished = works.size() - std::min<size_t>(works.size(), 64);
    if (started == works.size() || started < unfinished)
        started = known ? unfinished : works.size();

    LOG_CRITICAL("[DEVLOSS] GPU work: {} pieces recorded, {} command buffers submitted, {}", serials, submissions,
        known ? fmt::format("{} unfinished, the first one is #{}", started - unfinished + 1, works[unfinished].second->serial) : std::string("the driver does not say how far the GPU came, so these are the last ones"));
    for (size_t i = unfinished - std::min<size_t>(unfinished, 16); i < std::min(works.size(), std::min(started, unfinished + 400) + 16); i++) {
        const auto &[recording, work] = works[i];
        LOG_CRITICAL("[DEVLOSS] {} #{} (submitted {:.3f} s before) {}", !known ? "work" : (i < unfinished ? "done" : (i == unfinished ? "UNFINISHED" : (i <= started ? "started" : "waiting"))),
            work->serial, static_cast<double>(now - recording->time_us) / 1e6, describe(*work));
    }
}

} // namespace renderer::vulkan
