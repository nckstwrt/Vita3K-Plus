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

#include <gxm/functions.h>
#include <gxm/types.h>
#include <renderer/commands.h>
#include <renderer/driver_functions.h>
#include <renderer/functions.h>
#include <renderer/state.h>
#include <renderer/types.h>

#include <renderer/gl/functions.h>
#include <renderer/gl/types.h>

#include <renderer/vulkan/functions.h>

#include <config/state.h>
#include <util/log.h>
#include <util/tracy.h>

#include <cstring>

#define DEBUG_FRAMEBUFFER 1

#if DEBUG_FRAMEBUFFER
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#endif

namespace renderer {
void destroy_command_payload(Command &cmd) {
    switch (cmd.opcode) {
    case CommandOpcode::SetContext: {
        auto *color_surface = reinterpret_cast<SceGxmColorSurface **>(&cmd.data[sizeof(RenderTarget *)]);
        auto *depth_stencil_surface = reinterpret_cast<SceGxmDepthStencilSurface **>(&cmd.data[sizeof(RenderTarget *) + sizeof(SceGxmColorSurface *)]);
        auto *store_depth_stencil_surface = reinterpret_cast<SceGxmDepthStencilSurface **>(&cmd.data[sizeof(RenderTarget *) + sizeof(SceGxmColorSurface *) + sizeof(SceGxmDepthStencilSurface *)]);
        delete *color_surface;
        delete *depth_stencil_surface;
        delete *store_depth_stencil_surface;
        break;
    }

    case CommandOpcode::SetState: {
        CommandHelper helper(&cmd);
        const GXMState state = helper.pop<GXMState>();
        if (state == GXMState::Program) {
            helper.pop<Ptr<void>>();
            delete helper.pop<std::shared_ptr<ProgramBinding> *>();
        }
        break;
    }

    default:
        break;
    }
}

void append_command_list(Context &destination, const CommandList &source) {
    for (const Command *command = source.first; command; command = command->next) {
        Command *copy = destination.alloc_func();
        copy->opcode = command->opcode;
        copy->magic = Command::MAGIC_LIVE;
        std::memcpy(copy->data, command->data, sizeof(copy->data));
        copy->status = command->status;
        copy->status_keepalive = command->status_keepalive;
        copy->next = nullptr;

        // the render thread frees an immediate command's payload after running it so the copy gets its own
        CommandHelper payload(copy);
        if (copy->opcode == CommandOpcode::SetContext) {
            payload.pop<RenderTarget *>();
            const std::uint32_t surfaces_at = payload.point;
            const SceGxmColorSurface *color_surface = payload.pop<SceGxmColorSurface *>();
            const SceGxmDepthStencilSurface *depth_stencil_surface = payload.pop<SceGxmDepthStencilSurface *>();
            const SceGxmDepthStencilSurface *store_depth_stencil_surface = payload.pop<SceGxmDepthStencilSurface *>();
            SceGxmColorSurface *color_surface_copy = color_surface ? new SceGxmColorSurface(*color_surface) : nullptr;
            SceGxmDepthStencilSurface *depth_stencil_surface_copy = depth_stencil_surface ? new SceGxmDepthStencilSurface(*depth_stencil_surface) : nullptr;
            SceGxmDepthStencilSurface *store_depth_stencil_surface_copy = store_depth_stencil_surface ? new SceGxmDepthStencilSurface(*store_depth_stencil_surface) : nullptr;
            payload.point = surfaces_at;
            payload.push(color_surface_copy);
            payload.push(depth_stencil_surface_copy);
            payload.push(store_depth_stencil_surface_copy);
        } else if (copy->opcode == CommandOpcode::SetState && payload.pop<GXMState>() == GXMState::Program) {
            payload.pop<Ptr<void>>();
            const std::uint32_t binding_at = payload.point;
            const std::shared_ptr<ProgramBinding> *binding = payload.pop<std::shared_ptr<ProgramBinding> *>();
            std::shared_ptr<ProgramBinding> *binding_copy = binding ? new std::shared_ptr<ProgramBinding>(*binding) : nullptr;
            payload.point = binding_at;
            payload.push(binding_copy);
        }

        if (destination.command_list.last)
            destination.command_list.last->next = copy;
        else
            destination.command_list.first = copy;
        destination.command_list.last = copy;

        if (command == source.last)
            break;
    }
}

COMMAND(handle_set_context) {
    TRACY_FUNC_COMMANDS(handle_set_context);
    RenderTarget *rt = helper.pop<RenderTarget *>();
    const SceGxmColorSurface *color_surface = helper.pop<SceGxmColorSurface *>();
    const SceGxmDepthStencilSurface *depth_stencil_surface = helper.pop<SceGxmDepthStencilSurface *>();
    const SceGxmDepthStencilSurface *store_depth_stencil_surface = helper.pop<SceGxmDepthStencilSurface *>();

    render_context->current_render_target = rt;

    if (color_surface && !color_surface->disabled) {
        render_context->record.color_surface = *color_surface;
        if (color_surface->data && (color_surface->width == 0 || color_surface->height == 0)) {
            static uint32_t zero_size_surfaces = 0;
            if (++zero_size_surfaces <= 8 || zero_size_surfaces % 1000 == 0)
                LOG_ERROR("[ZEROSURF] #{}: colour surface at 0x{:X} is {}x{} (format 0x{:X}, type 0x{:X}, stride {}); the scene is drawn without it",
                    zero_size_surfaces, color_surface->data.address(), color_surface->width, color_surface->height, static_cast<uint32_t>(color_surface->colorFormat),
                    static_cast<uint32_t>(color_surface->surfaceType), color_surface->strideInPixels);
            render_context->record.color_surface.data = nullptr;
            render_context->record.color_surface.downscale = false;
        }
    } else {
        render_context->record.color_surface.data = nullptr;
        render_context->record.color_surface.downscale = false;
    }

    if (depth_stencil_surface && !depth_stencil_surface->disabled()) {
        render_context->record.depth_stencil_surface = *depth_stencil_surface;
    } else {
        render_context->record.depth_stencil_surface.depth_data.reset();
        render_context->record.depth_stencil_surface.stencil_data.reset();
    }
    render_context->record.has_depth_stencil_store_surface = store_depth_stencil_surface && !store_depth_stencil_surface->disabled();
    if (render_context->record.has_depth_stencil_store_surface)
        render_context->record.depth_stencil_store_surface = *store_depth_stencil_surface;

    destroy_command_payload(*helper.cmd);

    switch (renderer.current_backend) {
    case Backend::OpenGL:
        gl::set_context(dynamic_cast<gl::GLState &>(renderer), *reinterpret_cast<gl::GLContext *>(render_context), mem, reinterpret_cast<const gl::GLRenderTarget *>(rt), features);
        break;

    case Backend::Vulkan:
        vulkan::set_context(*reinterpret_cast<vulkan::VKContext *>(render_context), mem, reinterpret_cast<vulkan::VKRenderTarget *>(rt), features);
        break;

    default:
        REPORT_MISSING(renderer.current_backend);
        break;
    }
}

COMMAND(handle_sync_surface_data) {
    TRACY_FUNC_COMMANDS(handle_sync_surface_data);

    const SceGxmNotification vertex_notification = helper.pop<SceGxmNotification>();
    const SceGxmNotification fragment_notification = helper.pop<SceGxmNotification>();
    // with memory mapping, notifications are signaled another way
    // also don't try to signal if there are no notifications
    bool were_notifications_signaled = renderer.features.enable_memory_mapping
        || (!vertex_notification.address && !fragment_notification.address);

    auto signal_notifications = [&]() {
        if (were_notifications_signaled)
            return;

        were_notifications_signaled = true;
        // signal the notification now
        std::unique_lock<std::mutex> lock(renderer.notification_mutex);

        if (vertex_notification.address)
            *vertex_notification.address.get(mem) = vertex_notification.value;
        if (fragment_notification.address)
            *fragment_notification.address.get(mem) = fragment_notification.value;

        // unlocking before a notify should be faster
        lock.unlock();
        renderer.notification_ready.notify_all();
        note_gpu_event();
    };

    if (renderer.disable_surface_sync)
        // do it as soon as possible
        signal_notifications();

    if (renderer.current_backend == Backend::Vulkan) {
        vulkan::VKContext *context = reinterpret_cast<vulkan::VKContext *>(render_context);
        if (context->is_recording)
            context->stop_recording(vertex_notification, fragment_notification);
    }

    SceGxmColorSurface *surface = &render_context->record.color_surface;
    if (helper.cmd->status) {
        surface = helper.pop<SceGxmColorSurface *>();
        if (!surface) {
            signal_notifications();
            complete_command(renderer, helper, 1);
            return;
        }
    }

    // additional check to make sure we never try to perform surface sync on OpenGL with a non-integer resolution multiplier
    if (renderer.current_backend == Backend::OpenGL && static_cast<int>(renderer.res_multiplier * 4.0f) % 4 != 0)
        renderer.disable_surface_sync = true;

    if (renderer.disable_surface_sync || renderer.current_backend == Backend::Vulkan) {
        if (helper.cmd->status) {
            complete_command(renderer, helper, 0);
        }
        signal_notifications();
        return;
    }

#ifndef __ANDROID__

    const size_t width = surface->width;
    const size_t height = surface->height;
    const size_t stride_in_pixels = surface->strideInPixels;
    const Address data = surface->data.address();
    uint32_t *const pixels = Ptr<uint32_t>(data).get(mem);

    // We protect the data to track syncing. If this is called then the data is definitely protected somehow.
    // We just unprotect and reprotect again :D
    const std::size_t total_size = height * gxm::get_stride_in_bytes(surface->colorFormat, stride_in_pixels);

    switch (renderer.current_backend) {
    case Backend::OpenGL:
        if (helper.cmd->status) {
            gl::lookup_and_get_surface_data(static_cast<gl::GLState &>(renderer), mem, *surface);
        } else {
            gl::get_surface_data(static_cast<gl::GLState &>(renderer), *reinterpret_cast<gl::GLContext *>(render_context), pixels, *surface);
        }
        break;

    case Backend::Vulkan:
        break;

    default:
        REPORT_MISSING(renderer.current_backend);
        break;
    }

#if DEBUG_FRAMEBUFFER
    if (data != 0 && config.color_surface_debug) {
        const std::string filename = fmt::format("color_surface_0x{:X}.png", data);

        // Assuming output is RGBA
        const int result = stbi_write_png(filename.c_str(), width, height, 4, pixels, stride_in_pixels * 4);

        if (!result) {
            LOG_TRACE("Fail to save color surface 0x{:X}", data);
        }
    }
#endif
#endif

    if (helper.cmd->status) {
        complete_command(renderer, helper, 0);
    }

    signal_notifications();
}

COMMAND(handle_mid_scene_flush) {
    TRACY_FUNC_COMMANDS(handle_mid_scene_flush);

    if (!renderer.features.enable_memory_mapping) {
        // handle it like a simple notification
        cmd_handle_notification(renderer, mem, config, helper, features, render_context);
        return;
    }

    const SceGxmNotification notification = helper.pop<SceGxmNotification>();
    if (renderer.current_backend == Backend::Vulkan) {
        vulkan::mid_scene_flush(*reinterpret_cast<vulkan::VKContext *>(render_context), notification);
    }
}

COMMAND(handle_draw) {
    TRACY_FUNC_COMMANDS(handle_draw);
    SceGxmPrimitiveType type = helper.pop<SceGxmPrimitiveType>();
    SceGxmIndexFormat format = helper.pop<SceGxmIndexFormat>();
    Ptr<const void> indices = helper.pop<Ptr<const void>>();
    const std::uint32_t count = helper.pop<const std::uint32_t>();
    const std::uint32_t instance_count = helper.pop<const std::uint32_t>();
    const uint64_t index_snapshot = helper.pop<uint64_t>();
    const int32_t vertex_offset = helper.pop<int32_t>();

    switch (renderer.current_backend) {
    case Backend::OpenGL:
        gl::draw(dynamic_cast<gl::GLState &>(renderer), *reinterpret_cast<gl::GLContext *>(render_context),
            features, type, format, indices.cast<void>().get(mem), count, instance_count, mem, config, vertex_offset);
        break;

    case Backend::Vulkan:
        vulkan::draw(*reinterpret_cast<vulkan::VKContext *>(render_context), type, format, indices.cast<void>(), count, instance_count, index_snapshot, vertex_offset, mem, config);
        break;

    default:
        REPORT_MISSING(renderer.current_backend);
        break;
    }
}
} // namespace renderer
