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

#include <array>
#include <cpu/functions.h>
#include <renderer/commands.h>
#include <renderer/driver_functions.h>
#include <renderer/functions.h>
#include <renderer/state.h>
#include <renderer/types.h>

#include <renderer/vulkan/types.h>

#include <config/state.h>
#include <display/state.h>
#include <functional>
#include <overlay/display_manager.h>
#include <overlay/shader_precompile_progress.h>
#include <util/log.h>

#include <atomic>
#include <memory>
#include <thread>

#ifdef TRACY_ENABLE
#include <tracy/Tracy.hpp>
#endif

struct FeatureState;

namespace renderer {
Command *generic_command_allocate() {
    return new Command;
}

void generic_command_free(Command *cmd) {
    delete cmd;
}

void complete_command(State &state, CommandHelper &helper, const int code) {
    auto lock = std::unique_lock(state.command_finish_one_mutex);
    helper.complete(code);
    state.command_finish_one.notify_all();
}

bool is_cmd_ready(MemState &mem, CommandList &command_list) {
    // we check if the cmd starts with a WaitSyncObject and if this is the case if it is ready
    if (!command_list.first || command_list.first->opcode != CommandOpcode::WaitSyncObject)
        return true;

    SceGxmSyncObject *sync = reinterpret_cast<Ptr<SceGxmSyncObject> *>(&command_list.first->data[0])->get(mem);
    const uint32_t timestamp = *reinterpret_cast<uint32_t *>(&command_list.first->data[sizeof(uint32_t)]);

    return sync->timestamp_current >= timestamp;
}

static renderer::SyncWaitResult wait_cmd(MemState &mem, CommandList &command_list) {
    // we assume here that the cmd starts with a WaitSyncObject

    SceGxmSyncObject *sync = reinterpret_cast<Ptr<SceGxmSyncObject> *>(&command_list.first->data[0])->get(mem);
    const uint32_t timestamp = *reinterpret_cast<uint32_t *>(&command_list.first->data[sizeof(uint32_t)]);

    // wait 500 micro seconds and then return in case should_display is set to true
    return renderer::wishlist(sync, timestamp, 500);
}

static constexpr bool macrotile_scene_replay = true;

template <typename HandlerTable>
static Command *replay_macrotile_scene(renderer::State &state, const FeatureState &features, MemState &mem, Config &config, CommandList &command_list, Command *set_context, const HandlerTable &handler_table) {
    vulkan::VKContext &context = *reinterpret_cast<vulkan::VKContext *>(command_list.context);
    if (!context.render_target || !context.render_target->has_macroblock_sync)
        return nullptr;

    int reason = -1;
    Command *end = nullptr;
    for (Command *scan = set_context->next; scan; scan = scan->next) {
        if (scan->magic != Command::MAGIC_LIVE) {
            reason = vulkan::MACROTILE_FALLBACK_STALE;
            break;
        }
        if (scan->opcode == CommandOpcode::SyncSurfaceData) {
            end = scan;
            break;
        }
        if (scan->opcode == CommandOpcode::SetState) {
            CommandHelper peek(scan);
            const GXMState gxm_state = peek.pop<GXMState>();
            if (gxm_state == GXMState::VisibilityBuffer || gxm_state == GXMState::VisibilityIndex) {
                reason = vulkan::MACROTILE_FALLBACK_VISIBILITY;
                break;
            }
        } else if (scan->opcode != CommandOpcode::Draw) {
            reason = vulkan::MACROTILE_FALLBACK_OPCODE;
            break;
        }
        if (scan == command_list.last)
            break;
    }
    if (reason < 0 && !end)
        reason = vulkan::MACROTILE_FALLBACK_SPLIT;

    uint16_t grid_x = 0;
    uint16_t grid_y = 0;
    if (reason < 0)
        reason = context.macrotile_replay_check(grid_x, grid_y);
    if (reason >= 0)
        return nullptr;

    context.macrotile_replay_begin(grid_x, grid_y);
    const uint32_t passes = static_cast<uint32_t>(grid_x) * grid_y;
    for (uint32_t pass = 0; pass + 1 < passes; pass++) {
        context.macrotile_replay_pass(pass);
        for (Command *replayed = set_context->next; replayed != end; replayed = replayed->next) {
            const uint8_t flags = replayed->flags;
            replayed->flags |= Command::FLAG_NO_FREE;
            CommandHelper helper(replayed);
            state.last_cmd_opcode.store(static_cast<int>(replayed->opcode), std::memory_order_relaxed);
            handler_table[static_cast<size_t>(replayed->opcode)](state, mem, config, helper, features, command_list.context);
            replayed->flags = flags;
        }
        context.macrotile_replay_pass_end();
    }
    context.macrotile_replay_pass(passes - 1);
    return end;
}

static void process_batch(renderer::State &state, const FeatureState &features, MemState &mem, Config &config, CommandList &command_list) {
    using CommandHandlerFunc = decltype(cmd_handle_set_context);

    const static std::map<CommandOpcode, CommandHandlerFunc *> handlers = {
        { CommandOpcode::SetContext, cmd_handle_set_context },
        { CommandOpcode::SyncSurfaceData, cmd_handle_sync_surface_data },
        { CommandOpcode::MidSceneFlush, cmd_handle_mid_scene_flush },
        { CommandOpcode::CreateContext, cmd_handle_create_context },
        { CommandOpcode::CreateRenderTarget, cmd_handle_create_render_target },
        { CommandOpcode::MemoryMap, cmd_handle_memory_map },
        { CommandOpcode::MemoryUnmap, cmd_handle_memory_unmap },
        { CommandOpcode::MemoryUnmapFlush, cmd_handle_memory_unmap_flush },
        { CommandOpcode::SyncGuestRange, cmd_handle_sync_guest_range },
        { CommandOpcode::Draw, cmd_handle_draw },
        { CommandOpcode::TransferCopy, cmd_handle_transfer_copy },
        { CommandOpcode::TransferDownscale, cmd_handle_transfer_downscale },
        { CommandOpcode::TransferFill, cmd_handle_transfer_fill },
        { CommandOpcode::Nop, cmd_handle_nop },
        { CommandOpcode::SetState, cmd_handle_set_state },
        { CommandOpcode::SignalSyncObject, cmd_handle_signal_sync_object },
        { CommandOpcode::WaitSyncObject, cmd_handle_wait_sync_object },
        { CommandOpcode::SignalNotification, cmd_handle_notification },
        { CommandOpcode::SetScreenFilter, cmd_handle_set_screen_filter },
        { CommandOpcode::NewFrame, cmd_new_frame },
        { CommandOpcode::DestroyRenderTarget, cmd_handle_destroy_render_target },
        { CommandOpcode::DestroyContext, cmd_handle_destroy_context }
    };

    if (command_list.context)
        state.context = command_list.context;

    Command *cmd = command_list.first;
    uint32_t executed_in_list = 0;
    Command *macrotile_scene_end = nullptr;

    // Take a batch, and execute it. Hope it's not too large
    do {
        if (cmd == nullptr) {
            break;
        }

        static const std::array<CommandHandlerFunc *, 32> handler_table = [&]() {
            std::array<CommandHandlerFunc *, 32> table{};
            for (const auto &[op, fn] : handlers)
                if (static_cast<size_t>(op) < table.size())
                    table[static_cast<size_t>(op)] = fn;
            return table;
        }();

        if (cmd->magic != Command::MAGIC_LIVE) {
            static std::atomic<uint32_t> stale{ 0 };
            const uint32_t n = stale.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || (n & 1023) == 0) {
                const bool recording = state.current_backend == Backend::Vulkan && command_list.context
                    && reinterpret_cast<vulkan::VKContext *>(command_list.context)->is_recording;
                const std::string allocator = command_list.context && command_list.context->describe_command_allocator
                    ? command_list.context->describe_command_allocator()
                    : std::string("no allocator info");
                LOG_ERROR("[CMDSTALE] command {} has magic 0x{:X} (opcode {}, flags 0x{:X}) - abandoning the rest of this list (#{})",
                    fmt::ptr(cmd), cmd->magic, static_cast<int>(cmd->opcode), cmd->flags, n);
                LOG_ERROR("[CMDSTALE] it was command {} of this list, last opcode executed {}, context {} recording={} | {}",
                    executed_in_list, state.last_cmd_opcode.load(std::memory_order_relaxed), fmt::ptr(command_list.context), recording, allocator);
            }
            // The rest of the list is unreadable and the notifications and statuses it carried will never signal
            state.last_abandon_epoch_ms.store(duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
            state.notification_ready.notify_all();
            state.command_finish_one.notify_all();
            break;
        }

        if (cmd == macrotile_scene_end) {
            reinterpret_cast<vulkan::VKContext *>(command_list.context)->macrotile_replay_end();
            macrotile_scene_end = nullptr;
        }

        const size_t op_index = static_cast<size_t>(cmd->opcode);
        CommandHandlerFunc *handler_fn = op_index < handler_table.size() ? handler_table[op_index] : nullptr;
        if (!handler_fn) {
            LOG_ERROR("Unimplemented command opcode {}", static_cast<int>(cmd->opcode));
        } else {
            CommandHelper helper(cmd);
            state.last_cmd_opcode.store(static_cast<int>(cmd->opcode), std::memory_order_relaxed);
            state.last_cmd_epoch_ms.store(coarse_now_ms(), std::memory_order_relaxed);
            handler_fn(state, mem, config, helper, features, command_list.context);
            if (macrotile_scene_replay && cmd->opcode == CommandOpcode::SetContext && state.current_backend == Backend::Vulkan && command_list.context)
                macrotile_scene_end = replay_macrotile_scene(state, features, mem, config, command_list, cmd, handler_table);
        }

        state.progress_counter.fetch_add(1, std::memory_order_relaxed);
        executed_in_list++;

        Command *last_cmd = cmd;
        cmd = cmd->next;

        if (!(last_cmd->flags & Command::FLAG_NO_FREE))
            last_cmd->magic = 0;

        if (command_list.context) {
            command_list.context->free_func(last_cmd);
        } else {
            generic_command_free(last_cmd);
        }
    } while (true);

    if (macrotile_scene_end)
        reinterpret_cast<vulkan::VKContext *>(command_list.context)->macrotile_replay_end();
}

void process_batches(renderer::State &state, const FeatureState &features, MemState &mem, Config &config, int64_t max_wait_ms) {
    auto max_time = duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() + max_wait_ms;

    while (!state.should_display) {
        if (state.render_abort.load(std::memory_order_relaxed))
            return;

        // overlay requested an async present
        if (state.async_flip_requested.load(std::memory_order_relaxed))
            return;

        // Try to wait for a batch (about 2 or 3ms, game should be fast for this)
        auto cmd_list = state.command_buffer_queue.top(3000);

        if (!cmd_list || !is_cmd_ready(mem, *cmd_list)) {
            // beginning of the game or homebrew not using gxm
            if (state.context == nullptr)
                return;

            // keep the old behavior for opengl with vsync as it looks like the new one causes some issues
            if (state.current_backend == Backend::OpenGL && config.current_config.v_sync)
                return;

            renderer::SyncWaitResult wait_result = renderer::SyncWaitResult::TimedOut;
            if (cmd_list)
                wait_result = wait_cmd(mem, *cmd_list);
            if (!cmd_list || wait_result != renderer::SyncWaitResult::Ready) {
                if (wait_result == renderer::SyncWaitResult::Shutdown)
                    return;

                if (state.async_flip_requested.load(std::memory_order_relaxed))
                    return;

                auto curr_time = duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
                if (curr_time >= max_time)
                    // display a frame even though the game is not diplaying anything
                    return;

                // this mean the command is still not ready, check if we can display it again
                continue;
            }
        }

        state.command_buffer_queue.pop();
        process_batch(state, features, mem, config, *cmd_list);
    }
}

void reset_command_list(CommandList &command_list) {
    command_list.first = nullptr;
    command_list.last = nullptr;
}

static void render_loop(renderer::State &state, DisplayState &display, GxmState &gxm, MemState &mem, Config &config) {
    if (state.precompile_requested) {
        auto progress_overlay = state.overlay_manager
            ? state.overlay_manager->create<overlay::shader_precompile_progress>()
            : std::shared_ptr<overlay::shader_precompile_progress>();

        if (progress_overlay && !state.precompile_bg_path.empty()) {
            auto bg = std::make_unique<overlay::image_info>(state.precompile_bg_path);
            if (bg->get_data())
                progress_overlay->set_background_image(std::move(bg));
        }

        const int total = static_cast<int>(state.precompile_queue.size());
        state.precompile_total = total;

        for (int i = 0; i < total && !state.render_abort.load(std::memory_order_relaxed); ++i) {
            if (!state.set_current())
                break;

            state.precompile_shader(state.precompile_queue[i]);
            state.precompile_progress = i + 1;

            if (progress_overlay) {
                progress_overlay->set_progress(i + 1, total);
                state.render_frame(display, gxm, mem);
                state.swap_window();
            }
        }

        state.precompile_queue.clear();

        if (progress_overlay) {
            if (!state.set_current()) {
                state.done_current();
                return;
            }
            progress_overlay->set_background_only();
            state.render_frame(display, gxm, mem);
            state.swap_window();
        }

        state.precompile_complete.store(true, std::memory_order_release);
    }

    if (!state.precompile_requested
        && state.overlay_manager
        && !state.precompile_bg_path.empty()) {
        auto loading = state.overlay_manager->create<overlay::shader_precompile_progress>();
        if (loading) {
            if (!state.set_current()) {
                state.done_current();
                return;
            }
            auto bg = std::make_unique<overlay::image_info>(state.precompile_bg_path);
            if (bg->get_data())
                loading->set_background_image(std::move(bg));
            loading->set_background_only();
            state.render_frame(display, gxm, mem);
            state.swap_window();
        }
    }
    try {
        while (!state.render_abort.load(std::memory_order_relaxed)) {
#ifdef TRACY_ENABLE
            ZoneScopedN("Game rendering");
#endif
            if (!state.set_current())
                break;

            process_batches(state, state.features, mem, config, 500);

            if (state.render_abort.load(std::memory_order_relaxed))
                break;

            state.run_render_thread_tasks();

            if (state.overlay_manager) {
                auto precompile = state.overlay_manager->get<overlay::shader_precompile_progress>();
                if (precompile) {
                    DisplayFrameInfo peek;
                    {
                        std::lock_guard<std::mutex> guard(display.display_info_mutex);
                        peek = display.next_rendered_frame;
                    }
                    if (peek.base) {
                        state.overlay_manager->remove<overlay::shader_precompile_progress>();
                    }
                }
            }

            state.render_frame(display, gxm, mem);
            state.swap_window();
            state.async_flip_requested.store(false, std::memory_order_relaxed);

#ifdef TRACY_ENABLE
            FrameMark;
#endif
        }
    } catch (const std::exception &e) {
        // a lost device fails every later submit so stop drawing rather than let it reach std::terminate
        LOG_CRITICAL("Render thread stopped: {} (last command opcode {})", e.what(), state.last_cmd_opcode.load(std::memory_order_relaxed));
        state.report_device_loss("render thread");
        state.render_abort = true;
        state.command_finish_one.notify_all();
    }

    state.done_current();
}

void start_render_thread(State &state, DisplayState &display, GxmState &gxm, MemState &mem, Config &config) {
    state.render_abort = false;
    state.render_thread = std::make_unique<std::thread>(render_loop, std::ref(state), std::ref(display), std::ref(gxm), std::ref(mem), std::ref(config));
}

void stop_render_thread(State &state) {
    state.render_abort = true;
    state.command_buffer_queue.abort();
    if (state.render_thread && state.render_thread->joinable())
        state.render_thread->join();
    state.render_thread.reset();
    state.command_buffer_queue.reset();
}

} // namespace renderer
