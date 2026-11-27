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

#ifdef TRACY_ENABLE
#include <tracy/Tracy.hpp>
#endif

#include <cpu/common.h>
#include <kernel/state.h>
#include <mem/functions.h>

#include <kernel/thread/thread_state.h>

#include <cpu/functions.h>
#include <cstring>
#include <kernel/sync_primitives.h>
#include <mem/ptr.h>
#include <nids/functions.h>
#include <util/lock_and_find.h>
#include <util/log.h>

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_mutex.h>
#include <SDL3/SDL_thread.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <unordered_set>

int CorenumAllocator::new_corenum() {
    const std::lock_guard<std::mutex> guard(lock);

    uint32_t size = 1;
    return alloc.allocate_from(0, size);
}

void CorenumAllocator::free_corenum(const int num) {
    const std::lock_guard<std::mutex> guard(lock);
    alloc.free(num, 1);
}

bool CorenumAllocator::claim_corenum(const int num) {
    const std::lock_guard<std::mutex> guard(lock);
    return num >= 0 && alloc.allocate_at(static_cast<std::uint32_t>(num), 1) == 0;
}

void CorenumAllocator::set_max_core_count(const std::size_t max) {
    const std::lock_guard<std::mutex> guard(lock);
    alloc.set_maximum(max);
}

void set_current_thread_state(SceUID id, const ThreadStatePtr &thread);
void clear_current_thread_state();

// TODO implement cross platform debug thread name setter and eliminate SDL thread
struct ThreadParams {
    KernelState *kernel = nullptr;
    SceUID thid = SCE_KERNEL_ERROR_ILLEGAL_THREAD_ID;
};

static int SDLCALL thread_function(void *data) {
    assert(data != nullptr);
    const ThreadParams params = *static_cast<const ThreadParams *>(data);
    delete static_cast<ThreadParams *>(data);
    const ThreadStatePtr thread = params.kernel->get_thread(params.thid);
    set_current_thread_state(params.thid, thread);
#ifdef TRACY_ENABLE
    if (!thread->name.empty()) {
        tracy::SetThreadName(thread->name.c_str());
    } else {
        std::string th_name = "TID:" + std::to_string(thread->id);
        tracy::SetThreadName(th_name.c_str());
    }
#endif

    thread->run_loop();
    const uint32_t r0 = read_reg(*thread->cpu, 0);
    clear_current_thread_state();

    {
        std::lock_guard<std::mutex> lock(params.kernel->mutex);
        params.kernel->threads.erase(thread->id);
        params.kernel->corenum_allocator.free_corenum(get_processor_id(*thread->cpu));
        params.kernel->thread_deleted_cond.notify_all();
    }

    return r0;
}

KernelState::KernelState()
    : debugger(*this) {
}

bool KernelState::init(MemState &mem, const CallImportFunc &call_import, bool cpu_opt) {
    corenum_allocator.set_max_core_count(MAX_CORE_COUNT);
    cpu_pool_open(*this);
    request_precise_host_timer();

    start_tick = rtc_get_ticks(rtc_base_ticks());
    base_tick = { rtc_base_ticks() };
    this->call_import = call_import;
    this->cpu_opt = cpu_opt;

    // Generate halt instruction (NOP + WFI)
    halt_instruction = alloc_block(mem, 4, "halt_instruction");
    const auto halt_ptr = halt_instruction.get_ptr<uint16_t>().get(mem);
    halt_ptr[0] = 0xBF00; // NOP
    halt_ptr[1] = 0xBF30; // WFI
    halt_instruction_pc = halt_instruction.get() | 1; // thumb mode pc

    process_exit_requested = false;

    return true;
}

void KernelState::load_process_param(MemState &mem, Ptr<uint32_t> ptr) {
    const SceProcessParam *param = ptr.cast<SceProcessParam>().get(mem);
    if (param->version == 0) {
        // Homebrews built with old vitasdk
        process_param = nullptr;
        return;
    }
    process_param = ptr.cast<SceProcessParam>();
    // VAR_NID(__sce_libcparam, 0xDF084DFA)
    // no memory leak because we don't allocate memory for this variable intially
    export_nids[0xDF084DFA] = process_param.get(mem)->sce_libc_param.address();
}

void KernelState::set_memory_watch(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto &thread : threads) {
        auto &cpu = *thread.second->cpu;
        if (enabled != get_log_mem(cpu)) {
            if (enabled)
                set_log_mem(cpu, true);
            else
                set_log_mem(cpu, false);
        }
    }
}

void KernelState::invalidate_jit_cache(Address start, size_t length) {
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto &[_, thread] : threads) {
        ::invalidate_jit_cache(*thread->cpu, start, length);
    }
    cpu_pool_invalidate(*this, start, length);
}

static thread_local SceUID tls_self_id = 0;
static thread_local ThreadStatePtr tls_self;

void set_current_thread_state(SceUID id, const ThreadStatePtr &thread) {
    tls_self_id = id;
    tls_self = thread;
}

void clear_current_thread_state() {
    tls_self_id = 0;
    tls_self.reset();
}

ThreadStatePtr KernelState::get_thread(SceUID thread_id) {
    if (thread_id == tls_self_id && tls_self)
        return tls_self;
    return lock_and_find(thread_id, threads, mutex);
}

ThreadStatePtr KernelState::create_thread(MemState &mem, const char *name, Ptr<const void> entry_point) {
    return create_thread(mem, name, entry_point, SCE_KERNEL_DEFAULT_PRIORITY, SCE_KERNEL_THREAD_CPU_AFFINITY_MASK_DEFAULT, SCE_KERNEL_STACK_SIZE_USER_MAIN, nullptr);
}

ThreadStatePtr KernelState::create_thread(MemState &mem, const char *name, Ptr<const void> entry_point, int init_priority, SceInt32 affinity_mask, int stack_size, const SceKernelThreadOptParam *option) {
    ThreadStatePtr thread = std::make_shared<ThreadState>(get_next_uid(), *this, mem);
    if (thread->init(name, entry_point, init_priority, affinity_mask, stack_size, option) < 0)
        return nullptr;

    {
        const std::lock_guard<std::mutex> lock(mutex);
        threads.emplace(thread->id, thread);
    }
    thread_create_counter.fetch_add(1, std::memory_order_relaxed);

    auto *params = new ThreadParams;
    params->kernel = this;
    params->thid = thread->id;
    SDL_Thread *const host_thread = SDL_CreateThread(&thread_function, thread->name.c_str(), params);
    if (!host_thread) {
        LOG_ERROR("Failed to create the host thread for {}: {}", thread->name, SDL_GetError());
        delete params;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            threads.erase(thread->id);
            corenum_allocator.free_corenum(get_processor_id(*thread->cpu));
            thread_deleted_cond.notify_all();
        }
        return nullptr;
    }
    SDL_DetachThread(host_thread);

    return thread;
}

Ptr<Ptr<void>> KernelState::get_thread_tls_addr(MemState &mem, SceUID thread_id, int key) {
    Ptr<Ptr<void>> address(0);
    // magic numbers taken from decompiled source. There is 0x400 unused bytes of unknown usage
    if (key <= 0x100 && key >= 0) {
        const ThreadStatePtr thread = get_thread(thread_id);
        address = thread->tls.get_ptr<Ptr<void>>() + key;
    } else {
        LOG_ERROR("Wrong tls slot index. TID:{} index:{}", thread_id, key);
    }
    return address;
}

void KernelState::request_process_exit(int res, std::optional<AppLaunchRequest> relaunch) {
    if (g_tls_guest_thread)
        g_tls_guest_thread->stop_for_process_exit();

    if (process_exit_requested.exchange(true))
        return;

    if (process_exit_callback)
        process_exit_callback(res, std::move(relaunch));
}

void KernelState::process_exit() {
    std::unique_lock<std::mutex> lock(mutex);
    for (auto &[_, timer] : timers)
        timer->condvar.notify_all();

    // a thread created during the exit joins the map after any single pass so keep asking new ones until it is empty
    std::unordered_set<SceUID> asked;
    while (!threads.empty()) {
        for (auto &[id, thread] : threads) {
            if (asked.insert(id).second)
                thread->exit_delete(false);
        }
        thread_deleted_cond.wait_for(lock, std::chrono::milliseconds(20));
    }
}

void KernelState::pause_threads() {
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto &[_, thread] : threads) {
        paused_threads_status[thread->id] = thread->status;
        if (thread->status == ThreadStatus::run)
            thread->suspend();
    }
}

void KernelState::resume_threads() {
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto &[_, thread] : threads) {
        const auto paused = paused_threads_status.find(thread->id);
        if (paused != paused_threads_status.end() && paused->second == ThreadStatus::run)
            thread->release_pause();
    }
    paused_threads_status.clear();
}

int KernelState::stop_world(SceUID except_id, std::chrono::milliseconds budget) {
    last_world_stop_epoch_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count(),
        std::memory_order_relaxed);
    {
        const std::lock_guard<std::mutex> lock(mutex);
        world_stopped_threads.clear();
        world_stopped_threads.reserve(threads.size());
        for (auto &[tid, thread] : threads) {
            if (tid != except_id)
                world_stopped_threads.push_back(thread);
        }
    }

    // Phase 1: flag + halt everyone first (halts latch, so none is lost)...
    for (const auto &thread : world_stopped_threads)
        thread->request_world_stop();

    // Phase 2: ...then wait for each to be provably outside the JIT, on a shared deadline.
    const auto deadline = std::chrono::steady_clock::now() + budget;
    int not_parked = 0;
    for (const auto &thread : world_stopped_threads) {
        if (!thread->wait_world_stopped(deadline))
            ++not_parked;
    }
    return not_parked;
}

static std::string describe_wait_target(KernelState &kernel, MemState &mem, const ThreadStatePtr &t) {
    const char *kind = t->wait_prim_kind;
    if (!kind)
        return {};
    const SceUID uid = t->wait_prim_uid;

    const auto describe_mutex = [&](const MutexPtr &m, const char *label) {
        std::unique_lock<std::mutex> guard(m->mutex, std::try_to_lock);
        const std::string waiters = (guard.owns_lock() && m->waiting_threads)
            ? std::to_string(m->waiting_threads->size())
            : std::string(guard.owns_lock() ? "0" : "?(busy)");
        std::string out = fmt::format("    [{} #{}] host lock_count={} owner={} waiters={}",
            label, uid, m->lock_count,
            m->owner ? fmt::format("{} ({})", m->owner->id, m->owner->name) : std::string("NONE"),
            waiters);
        if (m->lock_count > 0 && !m->owner)
            out += "  <== HELD WITH NO OWNER (host bookkeeping broke)";
        if (m->workarea) {
            if (const SceKernelLwMutexWork *w = m->workarea.get(mem)) {
                out += fmt::format("\n    [{} #{}] guest workarea owner={} lockCount={}",
                    label, uid, w->owner, w->lockCount);
                if (m->lock_count > 0 && w->lockCount == 0)
                    out += "  <== HOST HELD BUT GUEST RELEASED IT (lwmutex desync)";
            }
        }
        return out;
    };

    if (std::strcmp(kind, "mutex") == 0) {
        if (const auto it = kernel.mutexes.find(uid); it != kernel.mutexes.end())
            return describe_mutex(it->second, "mutex");
        if (const auto it = kernel.lwmutexes.find(uid); it != kernel.lwmutexes.end())
            return describe_mutex(it->second, "lwmutex");
        return fmt::format("    [mutex #{}] NOT FOUND in either mutex map", uid);
    }

    if (std::strcmp(kind, "cond") == 0) {
        const auto describe_cond = [&](const CondvarPtr &c, const char *label) {
            std::unique_lock<std::mutex> cguard(c->mutex, std::try_to_lock);
            const std::string cw = (cguard.owns_lock() && c->waiting_threads)
                ? std::to_string(c->waiting_threads->size())
                : std::string(cguard.owns_lock() ? "0" : "?(busy)");
            std::string out = fmt::format("    [{} #{}] waiters={}", label, uid, cw);
            if (c->associated_mutex)
                out += "\n" + describe_mutex(c->associated_mutex, "  assoc mutex");
            return out;
        };
        if (const auto it = kernel.condvars.find(uid); it != kernel.condvars.end())
            return describe_cond(it->second, "cond");
        if (const auto it = kernel.lwcondvars.find(uid); it != kernel.lwcondvars.end())
            return describe_cond(it->second, "lwcond");
        return fmt::format("    [cond #{}] NOT FOUND in either condvar map", uid);
    }

    if (std::strcmp(kind, "rwlock") == 0) {
        const auto it = kernel.rwlocks.find(uid);
        if (it == kernel.rwlocks.end())
            return fmt::format("    [rwlock #{}] NOT FOUND", uid);
        const RWLockPtr &rw = it->second;
        std::unique_lock<std::mutex> guard(rw->mutex, std::try_to_lock);
        if (!guard.owns_lock())
            return fmt::format("    [rwlock #{} '{}'] ?(busy)", uid, rw->name);
        std::string queued;
        for (auto q = rw->waiting_threads->begin(); q != rw->waiting_threads->end(); ++q) {
            const WaitingThreadData data = *q;
            queued += fmt::format(" {} {} ({})", data.is_write ? "W" : "R", data.thread->name, data.thread->id);
        }
        std::string readers;
        for (const auto &[tid, n] : rw->read_holds)
            readers += fmt::format(" {}x{}", tid, n);
        return fmt::format("    [rwlock #{} '{}'] lock_count={} writer={} queue:{} read holders:{}", uid, rw->name, rw->lock_count,
            rw->writer ? fmt::format("{} ({})", rw->writer->id, rw->writer->name) : std::string("NONE"),
            queued.empty() ? " none" : queued, readers.empty() ? " none" : readers);
    }

    return {};
}

static std::string guest_string_at(const MemState &mem, const uint32_t addr) {
    if (addr < 0x1000)
        return {};
    char text[257] = {};
    uint32_t size = 256;
    if (!debug_safe_copy_guest(mem, addr, text, size)) {
        // the string may end close to the end of its mapping
        const uint32_t to_page_end = 0x1000 - (addr & 0xFFF);
        size = to_page_end < size ? to_page_end : size;
        if (!debug_safe_copy_guest(mem, addr, text, size))
            return {};
    }
    const size_t length = strnlen(text, size);
    if (length < 2)
        return {};
    for (size_t i = 0; i < length; i++) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 0x20 || c == 0x7F)
            return {};
    }
    return std::string(text, length) + (length == size ? "..." : "");
}

static std::string register_strings(const MemState &mem, CPUState &cpu) {
    std::string out;
    for (int ri = 0; ri <= 7; ri++) {
        const std::string text = guest_string_at(mem, read_reg(cpu, ri));
        if (!text.empty())
            out += fmt::format(" r{}->\"{}\"", ri, text);
    }
    return out;
}

// Whether the thread is inside an HLE call now and how many it has made: an unchanged count across two dumps is one call that never returned.
static std::string hle_state(const ThreadState &t) {
    return fmt::format(" | inside an HLE call: {}, last HLE call {}, HLE calls so far {}", t.inside_hle() ? "yes" : "no", import_name(t.last_import_nid), t.hle_calls_entered());
}

static std::string recent_imports(const ThreadState &t) {
    std::string out;
    const uint8_t pos = t.import_ring_pos;
    for (int k = 0; k < 16; k++) {
        const uint32_t nid = t.import_ring[(pos + k) & 15];
        if (!nid)
            continue;
        const uint32_t lr = t.import_ring_lr[(pos + k) & 15];
        const char *name = import_name(nid);
        out += std::strcmp(name, "UNRECOGNISED") ? fmt::format(" {}@{:X}", name, lr) : fmt::format(" 0x{:08X}@{:X}", nid, lr);
    }
    return out.empty() ? std::string(" none") : out;
}

void KernelState::log_thread_hang_dump() {
    std::vector<ThreadStatePtr> snapshot;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto &[tid, t] : threads)
            snapshot.push_back(t);
    }

    std::string dump = fmt::format("HANG DUMP: {} guest thread(s)\n", snapshot.size());
    for (const auto &t : snapshot) {
        const ThreadStatus status = t->status;
        const char *status_str = (status == ThreadStatus::run) ? "run" : (status == ThreadStatus::wait) ? "wait"
            : (status == ThreadStatus::suspend)                                                         ? "suspend"
                                                                                                        : "dormant";
        std::string line;
        if (status == ThreadStatus::run) {
            const uint32_t run_pc = read_pc(*t->cpu) & ~1u;
            line = fmt::format("thread {} ({}) prio={} aff=0x{:X} status=run pc~0x{:X} lr~0x{:X} last_import_nid=0x{:08X} import_lr=0x{:X}", t->name, t->id, t->priority, static_cast<uint32_t>(t->affinity_mask), run_pc, read_lr(*t->cpu), t->last_import_nid, t->last_import_lr);
            for (int ri = 0; ri <= 7; ri++)
                line += fmt::format(" r{}=0x{:X}", ri, read_reg(*t->cpu, ri));
            line += hle_state(*t) + register_strings(t->get_mem(), *t->cpu);
            uint32_t code[16];
            if (debug_safe_copy_guest(t->get_mem(), run_pc >= 32 ? run_pc - 32 : 0, code, sizeof(code))) {
                line += fmt::format("\n  code @0x{:X}:", run_pc >= 32 ? run_pc - 32 : 0);
                for (const uint32_t w : code)
                    line += fmt::format(" {:08X}", w);
            }
            line += "\n" + t->log_stack_traceback();
        } else {
            line = fmt::format("thread {} ({}) prio={} aff=0x{:X} status={} PC=0x{:X} LR=0x{:X} last_import_nid=0x{:08X} import_lr=0x{:X} stack:\n{}", t->name, t->id, t->priority, static_cast<uint32_t>(t->affinity_mask), status_str, read_pc(*t->cpu), read_lr(*t->cpu), t->last_import_nid, t->last_import_lr, t->log_stack_traceback())
                + fmt::format(" waiting_on={}#{} extra=0x{:X}", t->wait_prim_kind ? t->wait_prim_kind : "?", t->wait_prim_uid, t->wait_extra);
            if (const std::string target = describe_wait_target(*this, t->get_mem(), t); !target.empty())
                line += "\n" + target;
            if (status == ThreadStatus::suspend) {
                // A suspended thread with no debugger is a freeze so name the flag that parked it and the instruction it sits on
                uint16_t insn_size = 2;
                const uint32_t spc = read_pc(*t->cpu) & ~1u;
                uint32_t probe = 0;
                line += fmt::format("\n    suspended: {} | at pc 0x{:08X}: {}", t->describe_suspend_state(), spc,
                    debug_safe_copy_guest(t->get_mem(), spc, &probe, sizeof(probe)) ? disassemble(*t->cpu, spc, &insn_size) : std::string("<unreadable>"));
            }
            {
                const MemState &tmem = t->get_mem();
                uint32_t rv[13];
                std::string regs = "\n    regs:";
                for (int ri = 0; ri <= 12; ri++) {
                    rv[ri] = read_reg(*t->cpu, ri);
                    regs += fmt::format(" r{}=0x{:X}", ri, rv[ri]);
                }
                regs += fmt::format(" sp=0x{:X} lr=0x{:X}", read_sp(*t->cpu), read_lr(*t->cpu));
                line += regs + hle_state(*t) + register_strings(tmem, *t->cpu);
                const auto dump_words = [&](uint32_t addr, int nwords, const std::string &label) {
                    std::vector<uint32_t> w(static_cast<size_t>(nwords));
                    if (addr < 0x1000 || (addr & 3) || !debug_safe_copy_guest(tmem, addr, w.data(), static_cast<uint32_t>(nwords * 4)))
                        return false;
                    line += fmt::format("\n    {} @0x{:X}:", label, addr);
                    for (int k = 0; k < nwords; k++)
                        line += fmt::format(" {:08X}", w[k]);
                    return true;
                };
                for (int ri = 4; ri <= 10; ri++)
                    dump_words(rv[ri], 16, fmt::format("r{}", ri));
                std::vector<uint32_t> fpw(64);
                if (rv[11] >= 0x1000 && !(rv[11] & 3) && debug_safe_copy_guest(tmem, rv[11], fpw.data(), 256)) {
                    dump_words(rv[11], 64, "fp");
                    int shown = 0;
                    for (int k = 0; k < 64 && shown < 12; k++) {
                        if (fpw[k] >= 0x1000 && !(fpw[k] & 3) && dump_words(fpw[k], 28, fmt::format("fp+0x{:X}->", k * 4)))
                            shown++;
                    }
                }
            }
        }
        line += fmt::format("\n    signal pending={} | last HLE calls (name@return address), oldest first:", t->signal.pending() ? 1 : 0) + recent_imports(*t);
        LOG_ERROR("HANG DUMP: {}", line);
        dump += line + "\n";
    }

    // Lock-cycle detector
    {
        const auto is_lock_import = [](uint32_t nid) {
            return nid == 0x1D8D7945u /* sceKernelLockMutex */ || nid == 0x2BDAA524u /* sceKernelLockMutexCB */
                || nid == 0x46E7BE7Bu /* sceKernelLockLwMutex */ || nid == 0x3148C6B6u /* sceKernelLockLwMutexCB */;
        };
        const auto owner_of = [&](const ThreadStatePtr &t) -> ThreadStatePtr {
            if (!t->wait_prim_kind || std::strcmp(t->wait_prim_kind, "mutex") != 0 || t->status != ThreadStatus::wait || !is_lock_import(t->last_import_nid))
                return nullptr;
            const std::lock_guard<std::mutex> lock(mutex);
            if (const auto it = mutexes.find(t->wait_prim_uid); it != mutexes.end() && it->second->lock_count > 0)
                return it->second->owner;
            if (const auto it = lwmutexes.find(t->wait_prim_uid); it != lwmutexes.end() && it->second->lock_count > 0)
                return it->second->owner;
            return nullptr;
        };
        for (const auto &t : snapshot) {
            ThreadStatePtr cur = owner_of(t);
            if (!cur)
                continue;
            std::string ring = fmt::format("{} ({}) waits mutex#{}", t->name, t->id, t->wait_prim_uid);
            for (int hops = 0; cur && hops < 8; ++hops) {
                ring += fmt::format(" held by {} ({})", cur->name, cur->id);
                if (cur->id == t->id) {
                    LOG_ERROR("HANG DUMP: LOCK CYCLE: {}", ring);
                    dump += "LOCK CYCLE: " + ring + "\n";
                    break;
                }
                const ThreadStatePtr next = owner_of(cur);
                if (next)
                    ring += fmt::format(", which waits mutex#{}", cur->wait_prim_uid);
                cur = next;
            }
        }
    }

    {
        const std::string core_lock = core_lock_report(*this);
        LOG_ERROR("HANG DUMP: CORE LOCK: {}", core_lock);
        dump += "CORE LOCK: " + core_lock;
    }

    {
        std::map<SceUID, std::string> names;
        for (const auto &t : snapshot)
            names[t->id] = t->name;
        const std::string signals = signal_event_report([&](const SceUID id) {
            const auto it = names.find(id);
            return it == names.end() ? std::string() : it->second;
        },
            256);
        LOG_ERROR("HANG DUMP: SIGNALS (sceKernelWaitSignal/SendSignal, oldest first):{}", signals);
        dump += "\nSIGNALS:" + signals;
    }

    // vita3k.log is truncated on relaunch, so also persist the dump where a restart cannot eat it
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::ofstream hang_file("vita3k_hangdump.log", std::ios::app);
    if (hang_file)
        hang_file << "==== " << std::put_time(std::localtime(&now), "%Y-%m-%d %H:%M:%S") << " ====\n"
                  << dump << std::endl;

    // a condvar hang looks identical whether the game never produced or we delivered a wake to nobody
    log_condvar_history();
}

void KernelState::resume_world() {
    for (const auto &thread : world_stopped_threads)
        thread->resume_from_world();
    world_stopped_threads.clear();
}

void KernelState::deinit(MemState &mem) {
    cpu_pool_close(*this);
    process_exit();
    threads.clear();

    simple_events.clear();
    timers.clear();
    semaphores.clear();
    condvars.clear();
    lwcondvars.clear();
    mutexes.clear();
    lwmutexes.clear();
    rwlocks.clear();
    eventflags.clear();
    clear_evf_cycle_history();
    msgpipes.clear();
    callbacks.clear();

    loaded_modules.clear();
    loaded_sysmodules.clear();
    loaded_internal_sysmodules.clear();

    {
        std::lock_guard<std::mutex> lock(export_nids_mutex);
        export_nids.clear();
        export_nids_by_lib.clear();
        func_binding_infos.clear();
        var_binding_infos.clear();
        module_uid_by_nid.clear();
    }

    corenum_allocator.alloc.reset();
    corenum_allocator.alloc.set_maximum(0);

    obj_store.clear();

    tls_address = Ptr<const void>(0);
    tls_psize = 0;
    tls_msize = 0;

    thread_event_start = Ptr<const void>(0);
    thread_event_start_arg = 0;
    thread_event_end = Ptr<const void>(0);
    thread_event_end_arg = 0;

    codec_blocks.clear();

    halt_instruction = nullptr;
    halt_instruction_pc = 0;

    process_param = nullptr;
    client_vtable = Ptr<void>(0);
    shellsvc_client = Ptr<Address>(0);
    libc_dso_handle_main = Ptr<void>(0);

    debugger.deinit();

    next_uid = 1;

    paused_threads_status.clear();
}

SceKernelModuleInfo *KernelState::find_module_by_addr(Address address) {
    const auto lock = std::lock_guard(mutex);
    for (auto &[_, mod] : loaded_modules) {
        for (auto &seg : mod->info.segments) {
            if (!seg.size)
                continue;
            if (seg.vaddr.address() <= address && address <= seg.vaddr.address() + seg.memsz) {
                return &mod->info;
            }
        }
    }
    return nullptr;
}
