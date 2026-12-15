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

#include <algorithm>
#include <cpu/functions.h>
#include <cstring>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// after windows.h
#include <psapi.h>
#endif
#include <display/functions.h>

#include <cheat/functions.h>
#include <config/state.h>
#include <ctrl/functions.h>
#include <dialog/state.h>
#include <display/state.h>
#include <emuenv/state.h>
#include <gxm/state.h>
#include <io/state.h>
#include <kernel/state.h>
#include <kernel/sync_primitives.h>
#include <kernel/thread/thread_state.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include <renderer/state.h>

#include <chrono>
#include <motion/functions.h>
#include <touch/functions.h>
#include <touch/state.h>

// Code heavily influenced by PPSSSPP's SceDisplay.cpp

static constexpr int64_t VBLANK_PERIOD_NS = 16'683'333;
// how many cycles do we need to see before we start predicting the next frame
static constexpr int predict_threshold = 3;
static constexpr int max_expected_swapchain_size = 6;

struct ProcSample {
    uint64_t page_faults = 0;
    uint64_t working_set_mb = 0;
    uint64_t private_mb = 0;
    uint64_t user_us = 0;
    uint64_t kernel_us = 0;
    uint64_t sys_idle_us = 0;
    uint64_t sys_busy_us = 0;
};

static ProcSample sample_process() {
    ProcSample out;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        out.page_faults = pmc.PageFaultCount;
        out.working_set_mb = pmc.WorkingSetSize / (1024 * 1024);
        out.private_mb = pmc.PagefileUsage / (1024 * 1024);
    }
    auto to_us = [](const FILETIME &ft) {
        return ((static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime) / 10;
    };
    FILETIME created{}, exited{}, kernel{}, user{};
    if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        out.kernel_us = to_us(kernel);
        out.user_us = to_us(user);
    }
    FILETIME sys_idle{}, sys_kernel{}, sys_user{};
    if (GetSystemTimes(&sys_idle, &sys_kernel, &sys_user)) {
        out.sys_idle_us = to_us(sys_idle);
        out.sys_busy_us = to_us(sys_kernel) + to_us(sys_user) - to_us(sys_idle);
    }
#endif
    return out;
}

static void freeze_watchdog_thread(EmuEnvState &emuenv) {
    DisplayState &display = emuenv.display;
    ProcSample prev = sample_process();
    while (!display.abort.load()) {
        const auto before = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto slept_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - before).count();
        const int64_t overshoot = std::max<int64_t>(0, slept_us - 10000);

        const ProcSample now = sample_process();
        if (overshoot > 100000) {
            const double sys_idle_ms = (now.sys_idle_us - prev.sys_idle_us) / 1000.0;
            const double sys_busy_ms = (now.sys_busy_us - prev.sys_busy_us) / 1000.0;
            LOG_INFO("[FREEZE] {:.0f}ms process-wide stall | page_faults +{} (total {}) | working_set {}MB (delta {}MB) | private {}MB | OUR cpu: user {:.0f}ms kernel {:.0f}ms (= {:.0f}% of one core) | SYSTEM cpu: busy {:.0f}ms idle {:.0f}ms across {} cores (= {:.0f}% busy)",
                overshoot / 1000.0,
                now.page_faults - prev.page_faults, now.page_faults,
                now.working_set_mb, static_cast<int64_t>(now.working_set_mb) - static_cast<int64_t>(prev.working_set_mb),
                now.private_mb,
                (now.user_us - prev.user_us) / 1000.0, (now.kernel_us - prev.kernel_us) / 1000.0,
                100.0 * (now.user_us - prev.user_us + now.kernel_us - prev.kernel_us) / static_cast<double>(slept_us),
                sys_busy_ms, sys_idle_ms, std::thread::hardware_concurrency(),
                (sys_busy_ms + sys_idle_ms) > 0.0 ? (100.0 * sys_busy_ms / (sys_busy_ms + sys_idle_ms)) : 0.0);
        }
        prev = now;
    }
}

static void wake_half_vblank_waiters(DisplayState &display) {
    std::vector<ThreadStatePtr> ready;
    {
        const std::lock_guard<std::mutex> guard(display.mutex);
        for (std::size_t i = 0; i < display.vblank_wait_infos.size();) {
            if (display.vblank_wait_infos[i].wake_at_half_vblank) {
                ready.push_back(display.vblank_wait_infos[i].target_thread);
                display.vblank_wait_infos.erase(display.vblank_wait_infos.begin() + i);
            } else {
                i++;
            }
        }
    }
    for (const ThreadStatePtr &target_wait : ready) {
        const std::lock_guard<std::mutex> target_lock(target_wait->mutex);
        target_wait->update_status(ThreadStatus::run);
    }
}

static void vblank_sync_thread(EmuEnvState &emuenv) {
    DisplayState &display = emuenv.display;
    std::thread watchdog(freeze_watchdog_thread, std::ref(emuenv));

    const cheat::JitInvalidate invalidate_jit = [&emuenv](uint32_t address, size_t size) {
        emuenv.kernel.invalidate_jit_cache(address, size);
    };

    while (!display.abort.load()) {
        std::vector<ThreadStatePtr> vblank_ready;
        bool has_frame = false;
        {
            const std::lock_guard<std::mutex> guard(display.mutex);

            {
                const std::lock_guard<std::mutex> guard_info(display.display_info_mutex);
                ++display.vblank_count;

                has_frame = static_cast<bool>(display.sce_frame.base);

                // in this case, even though no new game frames are being rendered, we still need to update the screen
                if (emuenv.kernel.is_threads_paused() || (emuenv.common_dialog.status == SCE_COMMON_DIALOG_STATUS_RUNNING))
                    // only display the UI/common dialog at 30 fps
                    // this is necessary so that the command buffer processing doesn't get starved
                    // with vsync enabled and a screen with a refresh rate of 60Hz or less
                    if (display.vblank_count % 2 == 0) {
                        emuenv.renderer->should_display = true;
                        emuenv.renderer->command_buffer_queue.wake();
                    }
            }

            // maybe we should also use a mutex for this part, but it shouldn't be an issue
            touch_vsync_update(emuenv);
            if (emuenv.motion.has_device_gravity_only && !emuenv.ctrl.has_motion_support && !emuenv.touch.touchscreen_tilt)
                set_gravity_tilt(emuenv.motion);
            else
                set_touch_tilt(emuenv.motion, emuenv.ctrl, emuenv.touch.tilt_active, emuenv.touch.tilt_x, emuenv.touch.tilt_y);
            refresh_motion(emuenv.motion, emuenv.ctrl);

            // Notify Vblank callback in each VBLANK start
            for (auto &[_, cb] : display.vblank_callbacks)
                cb->event_notify(cb->get_notifier_id());

            for (std::size_t i = 0; i < display.vblank_wait_infos.size();) {
                auto &vblank_wait_info = display.vblank_wait_infos[i];
                if (vblank_wait_info.target_vcount <= display.vblank_count) {
                    vblank_ready.push_back(vblank_wait_info.target_thread);
                    display.vblank_wait_infos.erase(display.vblank_wait_infos.begin() + i);
                } else {
                    i++;
                }
            }
        }
        for (const ThreadStatePtr &target_wait : vblank_ready) {
            const std::lock_guard<std::mutex> target_lock(target_wait->mutex);
            target_wait->update_status(ThreadStatus::run);
        }

        if (has_frame)
            emuenv.cheat.count_frame();

        // Cheat codes are re-applied on every vblank, the same way the Vita cheat plugins do (outside display.mutex since one can run 65536 writes).
        // The pad is read here rather than taken from the game, which may stop reading it while a button is held.
        if (cheat::enabled_cheat_count(emuenv.cheat) != 0)
            cheat::set_buttons(emuenv.cheat, ctrl_peek_buttons(emuenv, 1));
        cheat::apply(emuenv.cheat, emuenv.mem, invalidate_jit);
        // Periodic thread dump for diagnosing partial hangs
        if (emuenv.cfg.hang_dump_seconds > 0) {
            static uint64_t next_forced_dump_vblank = 0;
            const uint64_t vblanks_now = emuenv.display.vblank_count.load();
            const uint64_t period = static_cast<uint64_t>(emuenv.cfg.hang_dump_seconds) * 60;
            if (period > 0 && vblanks_now >= next_forced_dump_vblank && !emuenv.kernel.is_threads_paused()) {
                next_forced_dump_vblank = vblanks_now + period;
                LOG_ERROR("PERIODIC THREAD DUMP (hang-dump-seconds={}) — vblank {}", emuenv.cfg.hang_dump_seconds, vblanks_now);
                emuenv.kernel.log_thread_hang_dump();
            }
        }

        {
            std::string deferred_reason;
            if (!emuenv.kernel.is_threads_paused() && take_deferred_thread_dump(deferred_reason)) {
                LOG_ERROR("DEFERRED THREAD DUMP: {}", deferred_reason);
                emuenv.kernel.log_thread_hang_dump();
            }
        }

        // Hang watchdog - if there's no framebuffer flip for ~10s (600 vblanks) while unpaused then dump guest threads
        {
            static uint64_t last_dumped_setframe = ~0ull;
            static uint64_t last_break_vblanks = 0;
            static uint64_t last_provable_break_setframe = ~0ull;
            static uint64_t last_provable_break_vblank = 0;
            static bool provable_handed_over = false;
            static uint64_t flip_streak_start_vblank = ~0ull;
            static uint64_t last_provable_dryrun_setframe = ~0ull;
            static uint64_t last_progress_value = 0;
            static uint64_t last_progress_change_vblank = 0;
            static std::vector<SceUID> nudged_this_stall;
            static int break_dumps_this_stall = 0;
            static uint64_t last_wake_value = 0;
            static uint64_t last_wake_change_vblank = 0;
            static bool never_flip_redumped = false;
            static uint32_t last_pipes_value = ~0u;
            static uint64_t last_pipes_change_vblank = 0;
            static uint64_t last_stuck_scene_dump_vblank = 0;
            static int stuck_scene_dumps = 0;
            static uint64_t last_input_value = 0;
            static uint64_t last_input_change_vblank = 0;
            static uint64_t last_io_value = 0;
            static uint64_t last_io_change_vblank = 0;
            static bool stuck_scene_alive_noted = false;
            static uint64_t last_seen_vblanks = 0;
            static uint64_t last_idle_render_dump_vblank = 0;
            static int idle_render_dumps = 0;
            static uint64_t last_create_value = 0;
            static uint64_t last_create_change_vblank = 0;
            static uint64_t last_rescue_try_vblank = 0;
            const auto renderer_heartbeat = [&]() {
                if (!emuenv.renderer)
                    return;
                const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
                LOG_ERROR("RENDERER HEARTBEAT: last command opcode {} {} ms ago, in dormant GPU wait={}, progress={} | wait thread: last request kind {} {} ms ago, fences pending {} | last memory transition {} ms ago",
                    emuenv.renderer->last_cmd_opcode.load(), now_ms - emuenv.renderer->last_cmd_epoch_ms.load(), emuenv.renderer->in_dormant_wait.load(),
                    emuenv.renderer->progress_counter.load(), emuenv.renderer->wait_last_kind.load(), now_ms - emuenv.renderer->wait_last_epoch_ms.load(),
                    emuenv.renderer->wait_fences_pending.load(), now_ms - emuenv.renderer->last_mem_transition_epoch_ms.load());
            };
            const uint64_t setframe = emuenv.display.last_setframe_vblank_count.load();
            const uint64_t vblanks = emuenv.display.vblank_count.load();
            // vblank_count restarts at 0 each game session (DisplayState::deinit); these statics outlive it, so reset them with it
            if (vblanks < last_seen_vblanks) {
                last_dumped_setframe = ~0ull;
                last_break_vblanks = 0;
                last_provable_break_setframe = ~0ull;
                last_provable_break_vblank = 0;
                provable_handed_over = false;
                flip_streak_start_vblank = ~0ull;
                last_provable_dryrun_setframe = ~0ull;
                last_progress_value = 0;
                last_progress_change_vblank = 0;
                last_wake_value = 0;
                last_wake_change_vblank = 0;
                nudged_this_stall.clear();
                never_flip_redumped = false;
                last_pipes_value = ~0u;
                last_pipes_change_vblank = 0;
                last_stuck_scene_dump_vblank = 0;
                stuck_scene_dumps = 0;
                last_input_value = 0;
                last_input_change_vblank = 0;
                last_io_value = 0;
                last_io_change_vblank = 0;
                stuck_scene_alive_noted = false;
                last_idle_render_dump_vblank = 0;
                idle_render_dumps = 0;
                last_create_value = 0;
                last_create_change_vblank = 0;
                last_rescue_try_vblank = 0;
            }
            last_seen_vblanks = vblanks;
            const bool unpaused = !emuenv.kernel.is_threads_paused();
            const bool never_flipped = (setframe == 0);
            const uint64_t stall_vblanks = (vblanks > setframe) ? (vblanks - setframe) : 0;
            const uint64_t progress_now = emuenv.renderer ? emuenv.renderer->progress_counter.load(std::memory_order_relaxed) : 0;
            if (progress_now != last_progress_value) {
                last_progress_value = progress_now;
                last_progress_change_vblank = vblanks;
            }
            const uint64_t wakes_now = emuenv.kernel.thread_wake_counter.load(std::memory_order_relaxed);
            if (wakes_now != last_wake_value) {
                last_wake_value = wakes_now;
                last_wake_change_vblank = vblanks;
            }
            const uint64_t renderer_idle_vblanks = vblanks - last_progress_change_vblank;
            const uint64_t guest_idle_vblanks = vblanks - last_wake_change_vblank;
            constexpr uint64_t THREAD_CREATE_QUIET_VBLANKS = 300; // ~5s
            const uint64_t creates_now = emuenv.kernel.thread_create_counter.load(std::memory_order_relaxed);
            if (creates_now != last_create_value) {
                last_create_value = creates_now;
                last_create_change_vblank = vblanks;
            }
            const uint64_t create_idle_vblanks = vblanks - last_create_change_vblank;
            const bool guest_creating_threads = create_idle_vblanks < THREAD_CREATE_QUIET_VBLANKS;

            // Flip tracing - only us while chasing a freeze
            constexpr bool log_flip_trace = false;
            if (log_flip_trace && unpaused && vblanks > 0 && (vblanks % 600) == 0)
                LOG_INFO("[FLIPTRACE] vblank={} SetFrameBuf calls={} accepted={} queue: entries_done={} depth={} worker_state={} renderer_progress={}",
                    vblanks, emuenv.display.setframe_call_count.load(), emuenv.display.setframe_accept_count.load(),
                    emuenv.gxm.display_entries_done.load(), emuenv.gxm.display_queue.size(), emuenv.gxm.display_worker_state.load(),
                    emuenv.renderer ? emuenv.renderer->progress_counter.load(std::memory_order_relaxed) : 0);

            // Full 10s dump for diagnostics (once per distinct stall).
            if (stall_vblanks > 600 && unpaused && last_dumped_setframe != setframe) {
                last_dumped_setframe = setframe; // one dump per distinct stall
                LOG_ERROR("HANG WATCHDOG: no framebuffer flip for {} vblanks{} (renderer idle {}, guest wake-idle {}, SetFrameBuf calls={} accepted={}) — dumping guest threads",
                    stall_vblanks, never_flipped ? " (game NEVER flipped since boot)" : "", renderer_idle_vblanks, guest_idle_vblanks,
                    emuenv.display.setframe_call_count.load(), emuenv.display.setframe_accept_count.load());
                emuenv.kernel.log_thread_hang_dump();
                renderer_heartbeat();
                LOG_ERROR("HANG DISPLAY QUEUE: depth={} worker_state={} (0=idle-waiting-entry 1=wait-old-sync 2=wait-new-sync 3=running-callback) entries_done={}",
                    emuenv.gxm.display_queue.size(), emuenv.gxm.display_worker_state.load(), emuenv.gxm.display_entries_done.load());
                emuenv.kernel.log_eventflag_history();
            }
            if (never_flipped && stall_vblanks > 3600 && unpaused && !never_flip_redumped) {
                never_flip_redumped = true;
                LOG_ERROR("HANG WATCHDOG: STILL no first flip after {} vblanks (SetFrameBuf calls={}) — re-dumping for movement comparison",
                    stall_vblanks, emuenv.display.setframe_call_count.load());
                emuenv.kernel.log_thread_hang_dump();
                LOG_ERROR("HANG DISPLAY QUEUE: depth={} worker_state={} (0=idle-waiting-entry 1=wait-old-sync 2=wait-new-sync 3=running-callback) entries_done={}",
                    emuenv.gxm.display_queue.size(), emuenv.gxm.display_worker_state.load(), emuenv.gxm.display_entries_done.load());
                emuenv.kernel.log_eventflag_history();
            }
            constexpr uint32_t STUCK_SCENE_MAX_PIPELINES = 32;
            constexpr uint64_t STUCK_SCENE_FROZEN_VBLANKS = 720;
            constexpr uint64_t STUCK_SCENE_REDUMP_VBLANKS = 600;
            constexpr int STUCK_SCENE_MAX_DUMPS = 3;
            constexpr uint64_t STUCK_SCENE_PRESENTING_VBLANKS = 120;
            const uint32_t pipes_now = emuenv.renderer ? emuenv.renderer->diag_pipelines_created() : ~0u;
            const bool pipes_tracked = (pipes_now != ~0u);
            if (pipes_now != last_pipes_value) {
                last_pipes_value = pipes_now;
                last_pipes_change_vblank = vblanks;
                stuck_scene_dumps = 0;
                stuck_scene_alive_noted = false;
            }
            const uint64_t pipes_frozen_vblanks = vblanks - last_pipes_change_vblank;
            const uint64_t input_now = emuenv.display.guest_input_reads.load(std::memory_order_relaxed);
            if (input_now != last_input_value) {
                last_input_value = input_now;
                last_input_change_vblank = vblanks;
            }
            const uint64_t io_now = emuenv.io.guest_io_ops.load(std::memory_order_relaxed);
            if (io_now != last_io_value) {
                last_io_value = io_now;
                last_io_change_vblank = vblanks;
            }
            const uint64_t input_idle_vblanks = vblanks - last_input_change_vblank;
            const uint64_t io_idle_vblanks = vblanks - last_io_change_vblank;
            const bool dialog_running = emuenv.common_dialog.type != NO_DIALOG && emuenv.common_dialog.status == SCE_COMMON_DIALOG_STATUS_RUNNING;
            const bool guest_alive = input_idle_vblanks < STUCK_SCENE_FROZEN_VBLANKS || io_idle_vblanks < STUCK_SCENE_FROZEN_VBLANKS || dialog_running;
            const bool scene_frozen = pipes_tracked && !never_flipped && unpaused
                && stall_vblanks <= STUCK_SCENE_PRESENTING_VBLANKS
                && pipes_now <= STUCK_SCENE_MAX_PIPELINES
                && pipes_frozen_vblanks >= STUCK_SCENE_FROZEN_VBLANKS;
            if (scene_frozen && guest_alive && !stuck_scene_alive_noted) {
                stuck_scene_alive_noted = true;
                LOG_INFO("STUCK-SCENE check: only {} pipeline(s), none new for {} vblanks, but the game is alive (last input read {} vblanks ago, last file I/O {} vblanks ago, common dialog {}) - no dump",
                    pipes_now, pipes_frozen_vblanks, input_idle_vblanks, io_idle_vblanks, dialog_running ? "running" : "closed");
            }
            if (scene_frozen && !guest_alive
                && stuck_scene_dumps < STUCK_SCENE_MAX_DUMPS
                && (stuck_scene_dumps == 0 || vblanks - last_stuck_scene_dump_vblank >= STUCK_SCENE_REDUMP_VBLANKS)) {
                last_stuck_scene_dump_vblank = vblanks;
                ++stuck_scene_dumps;
                LOG_ERROR("STUCK-SCENE WATCHDOG (dump {}/{}): presenting ({} SetFrameBuf accepted, last flip {} vblanks ago) but only {} pipeline(s) ever compiled, frozen for {} vblanks (~{}s), and nothing has read input for {} vblanks or touched a file for {} vblanks — game logic stalled; dumping guest threads",
                    stuck_scene_dumps, STUCK_SCENE_MAX_DUMPS, emuenv.display.setframe_accept_count.load(), stall_vblanks, pipes_now, pipes_frozen_vblanks, pipes_frozen_vblanks / 60, input_idle_vblanks, io_idle_vblanks);
                emuenv.kernel.log_thread_hang_dump();
                renderer_heartbeat();
                if (stuck_scene_dumps == 1) {
                    LOG_ERROR("STUCK-SCENE DISPLAY QUEUE: depth={} worker_state={} (0=idle-waiting-entry 1=wait-old-sync 2=wait-new-sync 3=running-callback) entries_done={}",
                        emuenv.gxm.display_queue.size(), emuenv.gxm.display_worker_state.load(), emuenv.gxm.display_entries_done.load());
                    emuenv.kernel.log_eventflag_history();
                }
            }

            // still flipping (loading spinner) but the renderer has processed nothing for 15 s
            if (!never_flipped && unpaused && renderer_idle_vblanks >= 900 && idle_render_dumps < 3
                && (idle_render_dumps == 0 || vblanks - last_idle_render_dump_vblank >= 1800)) {
                last_idle_render_dump_vblank = vblanks;
                ++idle_render_dumps;
                LOG_ERROR("IDLE-RENDER WATCHDOG (dump {}/3): still flipping (SetFrameBuf accepted={}) but the renderer processed nothing for {} vblanks (~{}s); guest wake-idle {} vblanks - dumping guest threads",
                    idle_render_dumps, emuenv.display.setframe_accept_count.load(), renderer_idle_vblanks, renderer_idle_vblanks / 60, guest_idle_vblanks);
                emuenv.kernel.log_thread_hang_dump();
                renderer_heartbeat();
                LOG_ERROR("IDLE-RENDER DISPLAY QUEUE: depth={} worker_state={} entries_done={}",
                    emuenv.gxm.display_queue.size(), emuenv.gxm.display_worker_state.load(), emuenv.gxm.display_entries_done.load());
            }

            constexpr uint64_t LOST_SET_RESCUE_VBLANKS = 60;
            constexpr uint64_t LOST_SET_RESCUE_RETRY_VBLANKS = 30;
            if (!never_flipped && stall_vblanks > LOST_SET_RESCUE_VBLANKS && unpaused && renderer_idle_vblanks > LOST_SET_RESCUE_VBLANKS
                && (last_rescue_try_vblank == 0 || vblanks - last_rescue_try_vblank >= LOST_SET_RESCUE_RETRY_VBLANKS)) {
                last_rescue_try_vblank = vblanks;
                emuenv.kernel.rescue_lost_evf_sets();
            }

            // Cycle breaker
            constexpr uint64_t PROVABLE_DRYRUN_VBLANKS = 120;
            constexpr uint64_t PROVABLE_BREAK_VBLANKS = 300;
            constexpr uint64_t PROVABLE_RECOVERY_VBLANKS = 600;
            constexpr uint64_t FLIP_STREAK_MAX_GAP_VBLANKS = 30;
            const int64_t now_epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            const bool world_stop_quiet = (now_epoch_ms - emuenv.kernel.last_world_stop_epoch_ms.load(std::memory_order_relaxed)) >= 5000;
            // deferred-unmap collapses remaps WITHOUT world-stops, blinding the veto above; transitions are stamped regardless
            const bool mem_transition_quiet = !emuenv.renderer
                || (now_epoch_ms - emuenv.renderer->last_mem_transition_epoch_ms.load(std::memory_order_relaxed)) >= 5000;
            // ten seconds of steady frames ends a wedge the cycle breaker handed to the stall breaker
            if (stall_vblanks > FLIP_STREAK_MAX_GAP_VBLANKS)
                flip_streak_start_vblank = ~0ull;
            else if (flip_streak_start_vblank == ~0ull)
                flip_streak_start_vblank = vblanks;
            if (provable_handed_over && flip_streak_start_vblank != ~0ull && vblanks - flip_streak_start_vblank >= PROVABLE_RECOVERY_VBLANKS) {
                provable_handed_over = false;
                LOG_INFO("HANG WATCHDOG: frames flowed for {} vblanks, provable-cycle breaker re-armed", vblanks - flip_streak_start_vblank);
            }
            if (!never_flipped && stall_vblanks > PROVABLE_DRYRUN_VBLANKS && unpaused && renderer_idle_vblanks > PROVABLE_DRYRUN_VBLANKS && last_provable_dryrun_setframe != setframe) {
                last_provable_dryrun_setframe = setframe;
                emuenv.kernel.try_break_provable_evf_cycle(true);
            }
            if (!never_flipped && stall_vblanks > PROVABLE_BREAK_VBLANKS && unpaused && renderer_idle_vblanks > PROVABLE_BREAK_VBLANKS && world_stop_quiet && mem_transition_quiet && !guest_creating_threads && last_provable_break_setframe != setframe) {
#ifdef _WIN32
                // if (!IsDebuggerPresent())  // Debug speed can make a normal load look exactly like a wedge hang
#endif
                {
                    // a game that wedges again within 10s of a release was not recovered and each frame it draws restarts the stall breaker's 15 s clock
                    if (!provable_handed_over && last_provable_break_vblank != 0 && setframe >= last_provable_break_vblank && setframe - last_provable_break_vblank < PROVABLE_RECOVERY_VBLANKS) {
                        provable_handed_over = true;
                        LOG_ERROR("HANG WATCHDOG: the game wedged again {} vblanks after the last provable-cycle release, leaving this wedge to the stall breaker", setframe - last_provable_break_vblank);
                    }
                    std::string assert_note;
                    const bool held_for_assert = guest_assert_holds_breakers(assert_note);
                    if (!assert_note.empty())
                        LOG_ERROR("HANG WATCHDOG: breakers held for the rest of this boot - a guest library trapped on a broken invariant: {}", assert_note);
                    if (!provable_handed_over && !held_for_assert) {
                        const int broken = emuenv.kernel.try_break_provable_evf_cycle();
                        if (broken > 0) {
                            last_provable_break_setframe = setframe;
                            last_provable_break_vblank = vblanks;
                            LOG_ERROR("HANG WATCHDOG: provable-cycle breaker released {} dead event flag(s) after {} vblanks", broken, stall_vblanks);
                        }
                    }
                }
            }

            // Deadlock breaker for stuck event flags
            constexpr uint64_t BREAK_STALL_VBLANKS = 300; // ~5s at 60Hz
            constexpr uint64_t BREAK_SLOW_VBLANKS = 900; // ~15s fallback when guest threads still wake
            if (!never_flipped && stall_vblanks > BREAK_STALL_VBLANKS && unpaused
                && (last_break_vblanks == 0 || vblanks - last_break_vblanks > BREAK_STALL_VBLANKS)) {
                last_break_vblanks = vblanks;
                const bool full_wedge = renderer_idle_vblanks > BREAK_STALL_VBLANKS && guest_idle_vblanks > BREAK_STALL_VBLANKS;
                const bool partial_wedge = stall_vblanks > BREAK_SLOW_VBLANKS && renderer_idle_vblanks > BREAK_SLOW_VBLANKS;
                if (!full_wedge && !partial_wedge) {
                    LOG_INFO("HANG WATCHDOG: no flip for {} vblanks but still alive (renderer executed a command {} vblanks ago, a guest thread woke {} vblanks ago) — breaker suppressed", stall_vblanks, renderer_idle_vblanks, guest_idle_vblanks);
                } else if (guest_creating_threads) {
                    LOG_INFO("HANG WATCHDOG: no flip for {} vblanks, renderer idle {}, but the guest created a thread {} vblanks ago — loading, breakers held", stall_vblanks, renderer_idle_vblanks, create_idle_vblanks);
                } else {
                    constexpr int MAX_BREAK_DUMPS_PER_STALL = 3;
                    if (break_dumps_this_stall < MAX_BREAK_DUMPS_PER_STALL) {
                        ++break_dumps_this_stall;
                        LOG_ERROR("HANG WATCHDOG: no flip for {} vblanks, renderer idle {}, guest wake-idle {} — dumping guest threads ({}/{}), then breaking", stall_vblanks, renderer_idle_vblanks, guest_idle_vblanks, break_dumps_this_stall, MAX_BREAK_DUMPS_PER_STALL);
                        emuenv.kernel.log_thread_hang_dump();
                    } else if (break_dumps_this_stall == MAX_BREAK_DUMPS_PER_STALL) {
                        ++break_dumps_this_stall;
                        LOG_ERROR("HANG WATCHDOG: no flip for {} vblanks — further thread dumps suppressed for this stall", stall_vblanks);
                    }
#ifdef _WIN32
                    // Debug speed can make a normal load look exactly like a wedge hang
                    /* if (IsDebuggerPresent()) {
                        LOG_ERROR("HANG WATCHDOG: breaker SUPPRESSED - debugger attached; heuristics must not mutate guest state under a human. Break in and inspect instead.");
                        continue;
                    }*/
#endif
                    std::string assert_note;
                    const bool held_for_assert = guest_assert_holds_breakers(assert_note);
                    if (!assert_note.empty())
                        LOG_ERROR("HANG WATCHDOG: breakers held for the rest of this boot - a guest library trapped on a broken invariant: {}", assert_note);
                    const int nudged = held_for_assert ? 0 : emuenv.kernel.try_break_frame_sync_deadlock(nudged_this_stall);
                    if (held_for_assert) {
                        LOG_ERROR("HANG WATCHDOG: no flip for {} vblanks after a guest assertion - not forcing event flags or condition variables", stall_vblanks);
                    } else if (nudged > 0) {
                        LOG_ERROR("HANG WATCHDOG: deadlock breaker nudged {} stuck event flag(s) after {} vblanks stalled", nudged, stall_vblanks);
                    } else {
                        // No stuck event flag to nudge. Try the condvar path.
                        const int woke = emuenv.kernel.nudge_all_condvar_waiters();
                        if (woke == 0)
                            LOG_ERROR("HANG WATCHDOG: genuine-looking stall but nothing to nudge ({} flag(s) already nudged this stall, 0 condvar waiters)", nudged_this_stall.size());
                    }
                }
            }
            if (stall_vblanks == 0) {
                last_break_vblanks = 0;
                break_dumps_this_stall = 0;
                nudged_this_stall.clear();
            }
        }

        const auto time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        const auto time_left = VBLANK_PERIOD_NS - (time_ns % VBLANK_PERIOD_NS);
        if (display.fps_hack) {
            if (time_left > VBLANK_PERIOD_NS / 2) {
                std::this_thread::sleep_for(std::chrono::nanoseconds(time_left - VBLANK_PERIOD_NS / 2));
                wake_half_vblank_waiters(display);
            }
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
            if (time_ns + time_left > now_ns)
                std::this_thread::sleep_for(std::chrono::nanoseconds(time_ns + time_left - now_ns));
        } else {
            std::this_thread::sleep_for(std::chrono::nanoseconds(time_left));
        }
    }

    watchdog.join();
}

void start_sync_thread(EmuEnvState &emuenv) {
    emuenv.display.vblank_thread = std::make_unique<std::thread>(vblank_sync_thread, std::ref(emuenv));
}

void wait_vblank(DisplayState &display, KernelState &kernel, const ThreadStatePtr &wait_thread, const uint64_t target_vcount, const bool is_cb, const bool wake_at_half_vblank) {
    if (!wait_thread) {
        return;
    }

    {
        auto thread_lock = std::unique_lock(wait_thread->mutex);

        {
            const std::lock_guard<std::mutex> guard(display.mutex);

            if (target_vcount <= display.vblank_count)
                return;

            wait_thread->update_status(ThreadStatus::wait);
            display.vblank_wait_infos.push_back({ wait_thread, target_vcount, wake_at_half_vblank });
        }

        wait_thread->status_cond.wait(thread_lock, [&]() {
            return wait_thread->status == ThreadStatus::run;
        });
    }

    if (is_cb) {
        std::vector<CallbackPtr> owned;
        {
            const std::lock_guard<std::mutex> guard(display.mutex);
            for (const auto &[_, cb] : display.vblank_callbacks) {
                if (cb->get_owner_thread_id() == wait_thread->id)
                    owned.push_back(cb);
            }
        }
        for (const CallbackPtr &cb : owned)
            cb->execute(kernel, []() {});
    }
}

static void reset_swapchain_cycle(DisplayState &display, Address sync_object) {
    display.predicted_frames.resize(1);
    display.predicted_frames[0].sync_object = sync_object;
    display.predicted_frame_position = 0;
    display.predicted_cycles_seen = 0;
}

DisplayFrameInfo *predict_next_image(EmuEnvState &emuenv, Address sync_object) {
    auto &display = emuenv.display;
    std::lock_guard<std::mutex> lock(display.display_info_mutex);

    if (display.predicted_cycles_seen >= predict_threshold) {
        // just check that the next sync_object in line is the one we expect
        display.predicted_frame_position = (display.predicted_frame_position + 1) % display.predicted_frames.size();
        if (display.predicted_frames[display.predicted_frame_position].sync_object != sync_object)
            // bad, this isn't what we expect
            reset_swapchain_cycle(display, sync_object);

    } else if (display.predicted_cycles_seen >= 1) {
        display.predicted_frame_position = (display.predicted_frame_position + 1) % display.predicted_frames.size();

        if (display.predicted_frame_position == 0)
            display.predicted_cycles_seen++;

        if (display.predicted_frames[display.predicted_frame_position].sync_object != sync_object)
            // bad, this isn't what we expect
            reset_swapchain_cycle(display, sync_object);
    } else {
        // check if we have a cycle
        bool has_cycle = false;
        for (int idx = 0; idx < display.predicted_frames.size(); idx++) {
            if (display.predicted_frames[idx].sync_object == sync_object) {
                // we found a cycle
                has_cycle = true;
                display.predicted_frames.erase(display.predicted_frames.begin(), display.predicted_frames.begin() + idx);
                display.predicted_frame_position = 0;
                display.predicted_cycles_seen = 1;
                break;
            }
        }

        if (!has_cycle) {
            // predicted_frame_position is initialized to -1, so this is fine
            display.predicted_frame_position++;
            if (display.predicted_frame_position == display.predicted_frames.size()) {
                // keep the last max_expected_swapchain_size frames for the swapchain cycle
                if (display.predicted_frames.size() == max_expected_swapchain_size) {
                    display.predicted_frame_position = 0;
                } else {
                    display.predicted_frames.resize(display.predicted_frames.size() + 1);
                }
            }
            display.predicted_frames[display.predicted_frame_position].sync_object = sync_object;
        }
    }

    bool predict = display.predicted_cycles_seen >= predict_threshold;
    DisplayFrameInfo *frame = nullptr;
    if (predict) {
        // set the next framebuffer image here
        frame = new DisplayFrameInfo;
        *frame = display.predicted_frames[display.predicted_frame_position].frame_info;
    }

    return frame;
}

void update_prediction(EmuEnvState &emuenv, DisplayFrameInfo &frame) {
    auto &display = emuenv.display;
    std::lock_guard<std::mutex> lock(display.display_info_mutex);
    Address sync_object = display.current_sync_object;

    if (!display.predicting) {
        display.next_rendered_frame = frame;
        emuenv.renderer->should_display = true;
        emuenv.renderer->command_buffer_queue.wake();
    }

    for (auto &pred_frame : display.predicted_frames) {
        if (pred_frame.sync_object != sync_object)
            continue;

        if (memcmp(&pred_frame.frame_info, &frame, sizeof(DisplayFrameInfo)) == 0)
            // we got what we expected, fine
            return;

        pred_frame.frame_info = frame;
        break;
    }

    if (display.predicting) {
        LOG_TRACE("Mispredicted the next swapchain image");
        display.next_rendered_frame = frame;
        emuenv.renderer->should_display = true;
        emuenv.renderer->command_buffer_queue.wake();
    }

    // let predict_next_image reset the cycle if necessary
    display.predicted_cycles_seen = std::min(display.predicted_cycles_seen, 1U);
}

void DisplayState::deinit() {
    abort = true;
    if (vblank_thread && vblank_thread->joinable())
        vblank_thread->join();

    vblank_thread.reset();
    abort = false;

    {
        const std::lock_guard<std::mutex> guard(mutex);
        vblank_wait_infos.clear();
        vblank_callbacks.clear();
    }

    {
        const std::lock_guard<std::mutex> guard(display_info_mutex);
        sce_frame = {};
        next_rendered_frame = {};
    }

    predicted_frames.clear();
    predicted_frame_position = static_cast<uint32_t>(-1);
    predicted_cycles_seen = 0;
    predicting = false;
    current_sync_object = 0;

    vblank_count = 0;
    last_setframe_vblank_count = 0;
    setframe_call_count = 0;
    setframe_accept_count = 0;

    fps_hack = false;
    // pretty sure we set this on game boot
    fullscreen = false;
}