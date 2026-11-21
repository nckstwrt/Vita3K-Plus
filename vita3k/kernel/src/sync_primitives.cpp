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

#include <chrono>
#include <cpu/functions.h>
#include <kernel/state.h>
#include <kernel/sync_primitives.h>
#include <kernel/thread/thread_state.h>
#include <mem/functions.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <kernel/types.h>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <util/lock_and_find.h>
#include <util/log.h>
#include <vector>

static constexpr bool LOG_SYNC_PRIMITIVES = false;

int kernel_refuse(const char *export_name, const char *what, const int error) {
    static std::mutex counts_mutex;
    static std::map<std::pair<const char *, int>, uint32_t> counts;
    uint32_t n;
    {
        const std::lock_guard<std::mutex> lock(counts_mutex);
        n = ++counts[{ export_name, error }];
    }
    if (n <= 8 || (n & (n - 1)) == 0)
        LOG_WARN("[KCHECK] {}: {} - returned {} (#{})", export_name, what, log_hex(static_cast<uint32_t>(error)), n);
    return error;
}

struct PreemptTarget {
    ThreadStatePtr thread;
    int priority;
    SceInt32 affinity;
    MutexPtr mutex;
    SceUID evf_uid;
    uint32_t wait_seq;
};

static bool preempt_turn_over(const PreemptTarget &t) {
    {
        const std::lock_guard<std::mutex> lock(t.thread->mutex);
        if (t.thread->status == ThreadStatus::dormant || t.thread->is_delete_requested())
            return true;
        if (t.thread->status != ThreadStatus::wait)
            return false;
        if (!t.mutex)
            return t.thread->wait_seq != t.wait_seq && t.thread->wait_prim_uid == t.evf_uid && t.thread->wait_prim_kind && std::strcmp(t.thread->wait_prim_kind, "evf") == 0;
    }
    const std::lock_guard<std::mutex> lock(t.mutex->mutex);
    return t.mutex->owner_id != t.thread->id;
}

static SceInt32 preempt_user_cores(const SceInt32 affinity) {
    const SceInt32 cores = affinity & SCE_KERNEL_CPU_MASK_USER_ALL;
    return cores ? cores : SCE_KERNEL_CPU_MASK_USER_ALL;
}

int preempt_core_count(const SceInt32 affinity) {
    const SceInt32 cores = preempt_user_cores(affinity);
    return ((cores & 0x10000) != 0) + ((cores & 0x20000) != 0) + ((cores & 0x40000) != 0);
}

std::vector<ThreadStatePtr> preempt_runnable_threads(KernelState &kernel, const ThreadState *caller) {
    std::vector<ThreadStatePtr> threads;
    {
        const std::lock_guard<std::mutex> lock(kernel.mutex);
        threads.reserve(kernel.threads.size());
        for (const auto &[id, thread] : kernel.threads) {
            if (thread && thread.get() != caller)
                threads.push_back(thread);
        }
    }
    std::vector<ThreadStatePtr> runnable;
    for (const ThreadStatePtr &thread : threads) {
        const std::lock_guard<std::mutex> lock(thread->mutex);
        if (thread->status == ThreadStatus::run && !thread->is_delete_requested())
            runnable.push_back(thread);
    }
    return runnable;
}

static void preempt_after_wake(KernelState &kernel, SceUID caller_tid, std::vector<PreemptTarget> &woken) {
    const ThreadStatePtr caller = kernel.get_thread(caller_tid);
    if (!caller || kernel.preempt_on_wake_us <= 0)
        return;
    const SceInt32 caller_cores = preempt_user_cores(caller->affinity_mask);
    woken.erase(std::remove_if(woken.begin(), woken.end(), [&](const PreemptTarget &t) { return t.priority >= caller->priority || !(preempt_user_cores(t.affinity) & caller_cores) || core_lock_shares_core(t.affinity, caller->affinity_mask); }), woken.end());
    if (woken.empty())
        return;
    std::vector<ThreadStatePtr> runnable;
    bool counted = false;
    const auto has_free_core = [&](const PreemptTarget &t) {
        const int cores = preempt_core_count(t.affinity);
        if (cores < 2)
            return false;
        if (!counted) {
            runnable = preempt_runnable_threads(kernel, caller.get());
            counted = true;
        }
        return std::count_if(runnable.begin(), runnable.end(), [&](const ThreadStatePtr &other) { return other != t.thread; }) <= cores - 2;
    };
    woken.erase(std::remove_if(woken.begin(), woken.end(), has_free_core), woken.end());
    if (woken.empty())
        return;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::microseconds(kernel.preempt_on_wake_us)) {
        if (std::all_of(woken.begin(), woken.end(), preempt_turn_over))
            return;
        std::this_thread::yield();
    }
}

// ***********
// * Helpers *
// ***********

inline static int unknown_mutex_id(const char *export_name, SyncWeight weight) {
    if (weight == SyncWeight::Light)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_LW_MUTEX_ID);
    return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
}

inline static int unknown_cond_id(const char *export_name, SyncWeight weight) {
    if (weight == SyncWeight::Light)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_LW_COND_ID);
    return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
}

inline static MutexPtrs &get_mutexes(KernelState &kernel, SyncWeight weight) {
    return weight == SyncWeight::Light ? kernel.lwmutexes : kernel.mutexes;
}

inline static CondvarPtrs &get_condvars(KernelState &kernel, SyncWeight weight) {
    return weight == SyncWeight::Light ? kernel.lwcondvars : kernel.condvars;
}

namespace {

struct EvfOp {
    uint64_t ms;
    SceUID evf;
    SceUID thread;
    uint8_t op; // 0=SET 1=CLEAR 2=WAIT_OK 3=WAIT_BLOCK 4=CANCEL
    uint32_t bits;
    uint32_t flags_after;
    uint32_t woken;
};
constexpr size_t EVF_RING_SIZE = 512;
std::array<EvfOp, EVF_RING_SIZE> evf_ring{};
std::atomic<uint64_t> evf_ring_next{ 0 };

// every thread that EVER set each flag: the provable-cycle breaker needs "who could wake this"
std::mutex evf_setters_mutex;
std::unordered_map<SceUID, std::set<SceUID>> evf_setters;
std::mutex evf_dead_since_mutex;
std::unordered_map<SceUID, uint64_t> evf_dead_since;

void evf_record(SceUID evf, SceUID thread, uint8_t op, uint32_t bits, uint32_t flags_after, uint32_t woken) {
    if (op == 0 && thread > 0) {
        const std::lock_guard<std::mutex> lock(evf_setters_mutex);
        evf_setters[evf].insert(thread);
    }
    const uint64_t idx = evf_ring_next.fetch_add(1, std::memory_order_relaxed);
    const uint64_t ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    evf_ring[idx % EVF_RING_SIZE] = EvfOp{ ms, evf, thread, op, bits, flags_after, woken };
}

uint64_t evf_now_ms() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

SceUID evf_calling_thread() {
    return g_tls_guest_thread ? g_tls_guest_thread->id : 0;
}

// A condvar hang is either the game never producing or a signal we delivered to nobody
struct CondOp {
    uint64_t ms;
    SceUID cond;
    SceUID thread;
    uint8_t op; // 0=WAIT_BLOCK 1=WAIT_DONE 2=SIGNAL 3=SIGNAL_UNDELIVERED
    uint32_t waiters;
    int32_t result;
};
constexpr size_t COND_RING_SIZE = 512;
std::array<CondOp, COND_RING_SIZE> cond_ring{};
std::atomic<uint64_t> cond_ring_next{ 0 };

void cond_record(SceUID cond, SceUID thread, uint8_t op, uint32_t waiters, int32_t result) {
    const uint64_t idx = cond_ring_next.fetch_add(1, std::memory_order_relaxed);
    const uint64_t ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    cond_ring[idx % COND_RING_SIZE] = CondOp{ ms, cond, thread, op, waiters, result };
}

struct MutexCacheEntry {
    SceUID uid = 0;
    SyncWeight weight = SyncWeight::Light;
    MutexPtr ptr;
};
thread_local std::array<MutexCacheEntry, 8> g_mutex_cache;
thread_local uint32_t g_mutex_cache_next = 0;
} // namespace

inline static int find_mutex(MutexPtr &mutex_out, MutexPtrs **mutexes_out, KernelState &kernel, const char *export_name, SceUID mutexid, SyncWeight weight) {
    MutexPtrs &mutexes = get_mutexes(kernel, weight);

    for (auto &entry : g_mutex_cache) {
        if (entry.uid == mutexid && entry.weight == weight && entry.ptr
            && !entry.ptr->deleted.load(std::memory_order_relaxed)) {
            mutex_out = entry.ptr;
            if (mutexes_out)
                *mutexes_out = &mutexes;
            return SCE_KERNEL_OK;
        }
    }

    mutex_out = lock_and_find(mutexid, mutexes, kernel.mutex);
    if (!mutex_out) {
        return unknown_mutex_id(export_name, weight);
    }

    auto &slot = g_mutex_cache[g_mutex_cache_next++ % g_mutex_cache.size()];
    slot = { mutexid, weight, mutex_out };

    if (mutexes_out)
        *mutexes_out = &mutexes;

    return SCE_KERNEL_OK;
}

inline static int find_condvar(CondvarPtr &condvar_out, CondvarPtrs **condvars_out, KernelState &kernel, const char *export_name, SceUID condid, SyncWeight weight) {
    CondvarPtrs &condvars = get_condvars(kernel, weight);
    condvar_out = lock_and_find(condid, condvars, kernel.mutex);
    if (!condvar_out) {
        return unknown_cond_id(export_name, weight);
    }

    if (condvars_out)
        *condvars_out = &condvars;

    return SCE_KERNEL_OK;
}

// A callback notified while its owner is already blocked cannot wake it
inline static bool callback_pending(const std::vector<CallbackPtr> &callbacks) {
    for (const CallbackPtr &cb : callbacks) {
        if (cb->is_executable())
            return true;
    }
    return false;
}

// TODO: Write remaining time to timeout ptr when it's successfully signaled
// Assumes primitive_lock is locked and thread_lock is unlocked
inline static int handle_timeout(KernelState &kernel, const ThreadStatePtr &thread, std::unique_lock<std::mutex> &thread_lock,
    std::unique_lock<std::mutex> &primitive_lock, WaitingThreadQueuePtr &queue,
    const ThreadDataQueueInterator<WaitingThreadData> &data_it, const char *export_name,
    SceUInt *const timeout) {
    guest_sched_release_for_block();

    // the kernel runs a callback on a blocked thread and then resumes its wait
    const std::vector<CallbackPtr> callbacks = thread_in_callback_wait() ? thread->callbacks : std::vector<CallbackPtr>();
    const bool cb_wait = !callbacks.empty();
    constexpr uint32_t CALLBACK_POLL_US = 2000;
    // A waker holding only thread->mutex can miss this condition variable so rechecking it on a timer
    constexpr uint32_t WAKE_RECHECK_US = 20000;

    auto unwind = [&]() {
        thread_lock.lock();
        thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        thread_lock.unlock();

        queue->erase(data_it);
    };

    if (timeout) {
        const uint32_t budget = *timeout;
        const auto start = std::chrono::steady_clock::now();
        bool status = false;
        bool interrupted = false;
        uint32_t used = 0;

        while (used < budget) {
            const uint32_t slice = cb_wait ? std::min(budget - used, CALLBACK_POLL_US) : (budget - used);
            status = thread->wait_for_run_precise(primitive_lock, static_cast<int64_t>(slice));
            used = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
            if (status)
                break;
            if (cb_wait && callback_pending(callbacks)) {
                interrupted = true;
                break;
            }
        }

        *timeout = (used >= budget) ? 0 : budget - used;

        if (!status) {
            unwind();

            return interrupted ? VITA3K_WAIT_INTERRUPTED_BY_CB : RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        }
    } else {
        const auto recheck = std::chrono::microseconds(cb_wait ? CALLBACK_POLL_US : WAKE_RECHECK_US);
        while (thread->status != ThreadStatus::run) {
            thread->status_cond.wait_for(primitive_lock, recheck);

            if (cb_wait && thread->status != ThreadStatus::run && callback_pending(callbacks)) {
                unwind();

                return VITA3K_WAIT_INTERRUPTED_BY_CB;
            }
        }
    }

    if (thread->is_delete_requested()) {
        const auto queued = queue->find(thread);
        if (queued != queue->end())
            queue->erase(queued);
    }

    return SCE_KERNEL_OK;
}

static constexpr SceUInt64 HLE_PROCESS_ID = 1;

template <typename F>
static std::string wake_waiters(WaitingThreadQueuePtr &queue, const int error, F &&before) {
    std::string woken;
    while (!queue->empty()) {
        const WaitingThreadData data = *queue->begin();
        queue->pop();
        before(data);
        if (data.wake_error)
            *data.wake_error = error;
        const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
        if (data.thread->status == ThreadStatus::wait)
            data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        woken += fmt::format(" '{}' ({})", data.thread->name, data.thread->id);
    }
    return woken;
}

static std::string wake_waiters(WaitingThreadQueuePtr &queue, const int error) {
    return wake_waiters(queue, error, [](const WaitingThreadData &) {});
}

static void log_delete_wakes(const char *export_name, const char *what, const SyncPrimitive &object, const std::string &woken, const int error) {
    if (!woken.empty())
        LOG_WARN("[SYNCDEL] {}: {} #{} '{}' - ended the waits of{} with {}", export_name, what, object.uid, object.name, woken, log_hex(static_cast<uint32_t>(error)));
}

// *****************
// * Simple events *
// *****************

SceUID simple_event_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr, SceUInt32 init_pattern) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_EVENT_ATTR_AUTO_RESET | SCE_KERNEL_ATTR_TH_PRIO | SCE_KERNEL_ATTR_NOTIFY_CB_WAKEUP_ONLY | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "simple event attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);
    if (init_pattern & ~SCE_KERNEL_EVENT_USER_DEFINED_MASK)
        return kernel_refuse(export_name, "simple event created with system bits", SCE_KERNEL_ERROR_ILLEGAL_PATTERN);

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} pattern: {:#b}",
            export_name, uid, thread_id, name, attr, init_pattern);
    }

    const SimpleEventPtr event = std::make_shared<SimpleEvent>();
    event->uid = uid;
    event->pattern = init_pattern | SCE_KERNEL_EVENT_CREATE;
    strncpy(event->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    event->attr = attr;
    if (event->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        event->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        event->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    event->last_user_data = (static_cast<SceUInt64>(thread_id) << 32) | HLE_PROCESS_ID;
    event->auto_reset = (event->attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET);
    event->cb_wakeup_only = (event->attr & SCE_KERNEL_ATTR_NOTIFY_CB_WAKEUP_ONLY);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.simple_events.emplace(uid, event);

    return uid;
}

SceUID simple_event_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.simple_events.begin(), kernel.simple_events.end(), [=](const auto &event) {
        return strncmp(event.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.simple_events.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

SceInt32 simple_event_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 wait_pattern, SceUInt32 *result_pattern, SceUInt64 *user_data, SceUInt32 *timeout, bool is_wait) {
    if (result_pattern)
        *result_pattern = 0;
    if (user_data)
        *user_data = 0;

    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        // this may also be a timer event
        return timer_waitorpoll(kernel, export_name, thread_id, event_id, wait_pattern, result_pattern, user_data, timeout, is_wait);
    }
    if (wait_pattern == 0)
        return kernel_refuse(export_name, "wait for pattern 0", SCE_KERNEL_ERROR_INVALID_ARGUMENT);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} wait_pattern: {:#b} timeout: {}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, wait_pattern, timeout ? *timeout : 0,
            event->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    std::unique_lock<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);

    if (event->pattern & wait_pattern) {
        if (result_pattern)
            *result_pattern = event->pattern & wait_pattern;

        if (user_data)
            *user_data = event->last_user_data;

        if (event->auto_reset)
            // all common bits are zeroed but DATA_EXIST
            event->pattern &= ~(wait_pattern & ~SCE_KERNEL_EVENT_DATA_EXIST);

        return SCE_KERNEL_OK;
    } else if (is_wait) {
        thread->set_wait_reason("event", event_id, wait_pattern);
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        int32_t wake_error = 0;
        WaitingThreadData data;
        data.thread = thread;
        data.result_pattern = result_pattern;
        data.user_data = user_data;
        data.pattern = wait_pattern;
        data.priority = thread->priority;
        data.wake_error = &wake_error;

        const auto data_it = event->waiting_threads->push(data);
        thread_lock.unlock();

        const int err = handle_timeout(kernel, thread, thread_lock, event_lock, event->waiting_threads, data_it, export_name, timeout);
        if (err == SCE_KERNEL_OK && wake_error)
            return wake_error;
        return err;
    } else {
        return SCE_KERNEL_ERROR_EVENT_COND;
    }
}

static void simple_event_notify(SimpleEvent &event, const SceUInt32 bits, const SceUInt64 user_data) {
    event.pattern |= bits;
    event.last_user_data = user_data;

    for (auto it = event.waiting_threads->begin(); it != event.waiting_threads->end();) {
        const WaitingThreadData waiting_thread_data = *it;
        const SceUInt32 waiting_pattern = waiting_thread_data.pattern;
        if (!(event.pattern & waiting_pattern)) {
            ++it;
            continue;
        }

        if (waiting_thread_data.result_pattern)
            *waiting_thread_data.result_pattern = event.pattern & waiting_pattern;

        if (waiting_thread_data.user_data)
            *waiting_thread_data.user_data = user_data;

        if (event.auto_reset)
            event.pattern &= ~(waiting_pattern & ~SCE_KERNEL_EVENT_DATA_EXIST);

        {
            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread_data.thread->mutex);
            if (waiting_thread_data.thread->status == ThreadStatus::wait)
                waiting_thread_data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        }

        event.waiting_threads->erase(it++);
    }
}

SceInt32 simple_event_setorpulse(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 pattern, SceUInt64 user_data, bool is_set) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }
    if (pattern & ~SCE_KERNEL_EVENT_USER_DEFINED_MASK)
        return kernel_refuse(export_name, is_set ? "set of system bits" : "pulse of system bits", SCE_KERNEL_ERROR_ILLEGAL_PATTERN);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} set_pattern: {:#b}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, pattern,
            event->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);
    const SceUInt32 old_pattern = event->pattern;
    const SceUInt64 old_user_data = event->last_user_data;

    simple_event_notify(*event, pattern, user_data);

    if (!is_set) {
        event->pattern = old_pattern;
        event->last_user_data = old_user_data;
    }

    return SCE_KERNEL_OK;
}

SceInt32 simple_event_clear(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 clear_pattern) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        // this may also be a timer event
        return timer_clear(kernel, export_name, thread_id, event_id, clear_pattern);
    }
    if (clear_pattern & ~SCE_KERNEL_EVENT_USER_DEFINED_MASK)
        return kernel_refuse(export_name, "clear keeping system bits", SCE_KERNEL_ERROR_ILLEGAL_PATTERN);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} clear_pattern: {:#b}",
            export_name, event_id, thread_id, clear_pattern);
    }

    const std::lock_guard<std::mutex> event_lock(event->mutex);

    event->pattern &= clear_pattern;

    return SCE_KERNEL_OK;
}

SceInt32 simple_event_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id) {
    const SimpleEventPtr event = lock_and_find(event_id, kernel.simple_events, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_pattern: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->pattern, event->waiting_threads->size());
    }

    {
        const std::lock_guard<std::mutex> event_lock(event->mutex);
        event->deleted = true;
        const size_t queued = event->waiting_threads->size();
        simple_event_notify(*event, SCE_KERNEL_EVENT_DELETE, (static_cast<SceUInt64>(thread_id) << 32) | HLE_PROCESS_ID);
        const size_t notified = queued - event->waiting_threads->size();
        if (notified)
            LOG_WARN("[SYNCDEL] {}: deleted event #{} '{}' - ended {} wait(s) for its delete event with the event", export_name, event->uid, event->name, notified);
        const std::string woken = wake_waiters(event->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE, [](const WaitingThreadData &data) {
            if (data.result_pattern)
                *data.result_pattern = SCE_KERNEL_EVENT_ERROR;
            if (data.user_data)
                *data.user_data = 0;
        });
        log_delete_wakes(export_name, "deleted event", *event, woken, SCE_KERNEL_ERROR_WAIT_DELETE);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.simple_events.erase(event_id);

    return SCE_KERNEL_OK;
}

SceInt32 simple_event_wait_multiple(KernelState &kernel, const char *export_name, SceUID thread_id, const SceKernelWaitEvent *wait_list, SceUInt32 num_events, SceUInt32 wait_mode, SceKernelResultEvent *result_list, SceUInt32 *timeout, bool callbacks) {
    constexpr SceUInt32 MAX_EVENTS = 64;
    constexpr auto WAKE_RECHECK = std::chrono::microseconds(20000);
    constexpr auto CALLBACK_POLL = std::chrono::microseconds(2000);

    if (!wait_list)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_ADDR);
    if (num_events > MAX_EVENTS)
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_SIZE);
    if (wait_mode & ~(SCE_KERNEL_EVENT_WAIT_MODE_OR | SCE_KERNEL_EVENT_WAIT_MODE_AND))
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_MODE);

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    struct Entry {
        SimpleEventPtr event;
        bool done = false;
        bool queued = false;
        SceUInt32 woken_pattern = 0;
        SceUInt64 woken_user_data = 0;
        int32_t woken_error = 0;
    };
    std::vector<Entry> entries(num_events);
    for (SceUInt32 i = 0; i < num_events; i++) {
        entries[i].event = lock_and_find(wait_list[i].eventId, kernel.simple_events, kernel.mutex);
        if (!entries[i].event && lock_and_find(wait_list[i].eventId, kernel.timers, kernel.mutex))
            LOG_WARN_ONCE("{}: timer {} is not supported in a multiple event wait", export_name, log_hex(wait_list[i].eventId));
    }

    const bool wait_any = wait_mode & SCE_KERNEL_EVENT_WAIT_MODE_OR;
    SceInt32 results = 0;
    const auto record = [&](SceUInt32 i, SceInt32 result, SceUInt32 pattern, SceUInt64 user_data) {
        entries[i].done = true;
        if (result_list)
            result_list[results++] = { wait_list[i].eventId, result, pattern, 0, user_data };
    };
    const auto take = [&](SceUInt32 i) {
        SimpleEvent &event = *entries[i].event;
        const SceUInt32 wait_pattern = wait_list[i].eventPattern;
        if (!(event.pattern & wait_pattern)) {
            // deleted while this thread was not queued on it
            if (!event.deleted)
                return false;
            record(i, SCE_KERNEL_ERROR_WAIT_DELETE, SCE_KERNEL_EVENT_ERROR, 0);
            return true;
        }
        record(i, SCE_KERNEL_OK, event.pattern & wait_pattern, event.last_user_data);
        if (event.auto_reset)
            event.pattern &= ~(wait_pattern & ~SCE_KERNEL_EVENT_DATA_EXIST);
        return true;
    };

    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(timeout ? *timeout : 0);
    const auto finish = [&](SceInt32 res) {
        if (timeout) {
            const auto left = std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now()).count();
            *timeout = left > 0 ? static_cast<SceUInt32>(left) : 0;
        }
        return res;
    };

    while (true) {
        if (callbacks)
            process_callbacks(kernel, thread_id);

        for (SceUInt32 i = 0; i < num_events; i++) {
            if (entries[i].done)
                continue;
            if (!entries[i].event) {
                record(i, SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID, SCE_KERNEL_EVENT_ERROR, 0);
                continue;
            }
            const std::lock_guard<std::mutex> event_lock(entries[i].event->mutex);
            take(i);
        }

        const auto pending = static_cast<SceUInt32>(std::count_if(entries.begin(), entries.end(), [](const Entry &e) { return !e.done; }));
        if (pending == 0 || (wait_any && pending < num_events) || thread->is_delete_requested())
            return finish(results);
        if (timeout && std::chrono::steady_clock::now() >= deadline)
            return finish(RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT));

        const auto first = std::find_if(entries.begin(), entries.end(), [](const Entry &e) { return !e.done; }) - entries.begin();
        thread->set_wait_reason("event", wait_list[first].eventId, wait_list[first].eventPattern);
        {
            const std::lock_guard<std::mutex> thread_lock(thread->mutex);
            thread->update_status(ThreadStatus::wait, ThreadStatus::run);
        }

        bool satisfied = false;
        bool queued = false;
        for (SceUInt32 i = 0; i < num_events && !(wait_any && satisfied); i++) {
            Entry &entry = entries[i];
            if (entry.done || std::any_of(entries.begin(), entries.begin() + i, [&](const Entry &e) { return e.queued && e.event == entry.event; }))
                continue;
            const std::lock_guard<std::mutex> event_lock(entry.event->mutex);
            if (take(i)) {
                satisfied = true;
                continue;
            }
            WaitingThreadData data;
            data.thread = thread;
            data.priority = thread->priority;
            data.was_canceled = nullptr;
            data.pattern = static_cast<int32_t>(wait_list[i].eventPattern);
            data.result_pattern = &entry.woken_pattern;
            data.user_data = &entry.woken_user_data;
            data.wake_error = &entry.woken_error;
            entry.event->waiting_threads->push(data);
            entry.queued = true;
            queued = true;
        }

        if (queued && !(wait_any && satisfied)) {
            const bool poll_callbacks = callbacks && !thread->is_processing_callbacks;
            std::vector<CallbackPtr> thread_callbacks;
            if (poll_callbacks) {
                const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
                thread_callbacks = thread->callbacks;
            }
            std::unique_lock<std::mutex> thread_lock(thread->mutex);
            while (thread->status != ThreadStatus::run) {
                std::chrono::steady_clock::time_point until = std::chrono::steady_clock::now() + (poll_callbacks ? CALLBACK_POLL : WAKE_RECHECK);
                if (timeout)
                    until = std::min(until, deadline);
                thread->status_cond.wait_until(thread_lock, until);
                if (thread->status == ThreadStatus::run || (timeout && std::chrono::steady_clock::now() >= deadline))
                    break;
                if (poll_callbacks && callback_pending(thread_callbacks))
                    break;
            }
        }

        for (SceUInt32 i = 0; i < num_events; i++) {
            Entry &entry = entries[i];
            if (!entry.queued)
                continue;
            entry.queued = false;
            const std::lock_guard<std::mutex> event_lock(entry.event->mutex);
            const auto it = entry.event->waiting_threads->find(thread);
            if (it != entry.event->waiting_threads->end())
                entry.event->waiting_threads->erase(it);
            else if (entry.woken_error)
                record(i, entry.woken_error, entry.woken_pattern, entry.woken_user_data);
            else
                record(i, SCE_KERNEL_OK, entry.woken_pattern & wait_list[i].eventPattern, entry.woken_user_data);
        }
        {
            const std::lock_guard<std::mutex> thread_lock(thread->mutex);
            if (thread->status == ThreadStatus::wait)
                thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        }
    }
}

// *********
// * Timer *
// *********

inline uint64_t get_current_time() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

SceUID timer_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    const TimerPtr timer = std::make_shared<Timer>();
    timer->uid = uid;
    timer->next_event = std::numeric_limits<uint64_t>::max();
    strncpy(timer->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    timer->attr = attr;
    if (attr & SCE_KERNEL_ATTR_TH_PRIO) {
        timer->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        timer->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.timers.emplace(uid, timer);

    return uid;
}

SceUID timer_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.timers.begin(), kernel.timers.end(), [=](const auto &timer) {
        return strncmp(timer.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.timers.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

static void timer_schedule_event(TimerPtr &timer) {
    uint64_t curr_time = get_current_time();
    timer->next_event = curr_time + timer->event_interval;

    timer->condvar.notify_all();
}

SceInt32 timer_set(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle, SceUID type, SceKernelSysClock *interval, SceInt32 repeats) {
    TimerPtr timer = lock_and_find(timer_handle, kernel.timers, kernel.mutex);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    if (!interval)
        return kernel_refuse(export_name, "timer event with no interval", SCE_KERNEL_ERROR_ILLEGAL_ADDR);
    if (type != SCE_KERNEL_TIMER_TYPE_SET_EVENT && type != SCE_KERNEL_TIMER_TYPE_PULSE_EVENT)
        return kernel_refuse(export_name, "timer event type", SCE_KERNEL_ERROR_ILLEGAL_TYPE);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} type: {} interval: {} repeats: {}"
                  " waiting_threads: {}",
            export_name, timer->uid, thread_id, timer->name, timer->attr, type, *interval,
            repeats, timer->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    timer->is_pulse = type == SCE_KERNEL_TIMER_TYPE_PULSE_EVENT;
    timer->is_repeat = repeats != 0;
    timer->event_interval = *interval;

    if (timer->is_started)
        timer_schedule_event(timer);

    return SCE_KERNEL_OK;
}

// this function is actually only called by simple_event_waitorpoll
// as the only way to wait for a timer is using the event function (a timer is an event)
SceInt32 timer_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 bit_pattern, SceUInt32 *result_pattern, SceUInt64 *user_data, SceUInt32 *timeout, bool is_wait) {
    TimerPtr timer = lock_and_find(event_id, kernel.timers, kernel.mutex);
    if (!timer) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} timeout: {}"
                  " waiting_threads: {}",
            export_name, timer->uid, thread_id, timer->name, timer->attr, timeout ? *timeout : 0,
            timer->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    std::unique_lock<std::mutex> lock(timer->mutex);

    uint64_t current_time = get_current_time();
    auto set_next_event = [&]() {
        if (timer->is_repeat) {
            // the event repeats every timer->event_interval, go to the next one after current_time
            timer->next_event += ((current_time - timer->next_event - 1) / timer->event_interval + 1) * timer->event_interval;
        } else {
            timer->next_event = std::numeric_limits<uint64_t>::max();
        }
    };

    if (timer->next_event < current_time) {
        if (!timer->is_pulse) {
            // we can reach pulse event only by waiting
            timer->event_set = true;
        }

        set_next_event();
    }

    if (timer->event_set) {
        if (timer->attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET) {
            timer->event_set = false;
        }

        if (result_pattern)
            *result_pattern = SCE_KERNEL_EVENT_TIMER;
        return SCE_KERNEL_OK;
    } else if (is_wait) {
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.result_pattern = result_pattern;
        data.user_data = user_data;
        data.priority = thread->priority;

        const auto data_it = timer->waiting_threads->push(data);

        const auto guest_deadline = timeout ? std::chrono::steady_clock::now() + std::chrono::microseconds(*timeout) : std::chrono::steady_clock::time_point::max();
        const auto write_back = [&] {
            if (timeout)
                *timeout = static_cast<SceUInt32>(std::max<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(guest_deadline - std::chrono::steady_clock::now()).count(), 0));
        };
        const auto is_first = [&] { return (*timer->waiting_threads->begin()).thread->id == thread_id; };
        constexpr auto CALLBACK_POLL = std::chrono::microseconds(2000);
        const std::vector<CallbackPtr> callbacks = thread_in_callback_wait() ? thread->callbacks : std::vector<CallbackPtr>();
        while (true) {
            auto deadline = guest_deadline;
            if (is_first() && timer->next_event != std::numeric_limits<uint64_t>::max()) {
                const uint64_t wait_time = std::min<uint64_t>(timer->next_event > current_time ? timer->next_event - current_time : 0, 3'600'000'000ull);
                deadline = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::microseconds(wait_time));
            }
            if (!callbacks.empty())
                deadline = std::min(deadline, std::chrono::steady_clock::now() + CALLBACK_POLL);
            if (deadline == std::chrono::steady_clock::time_point::max())
                timer->condvar.wait(lock);
            else
                timer->condvar.wait_until(lock, deadline);
            if (thread->status == ThreadStatus::run) {
                timer->waiting_threads->erase(data_it);
                timer->condvar.notify_all();
                write_back();
                return SCE_KERNEL_ERROR_WAIT_CANCEL;
            }
            current_time = get_current_time();
            if (is_first() && (timer->event_set || current_time > timer->next_event))
                break;
            if (std::chrono::steady_clock::now() >= guest_deadline) {
                timer->waiting_threads->erase(data_it);
                timer->condvar.notify_all();
                thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                write_back();
                return SCE_KERNEL_ERROR_WAIT_TIMEOUT;
            }
            if (callback_pending(callbacks)) {
                timer->waiting_threads->erase(data_it);
                timer->condvar.notify_all();
                thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                write_back();
                return VITA3K_WAIT_INTERRUPTED_BY_CB;
            }
        }

        timer->waiting_threads->erase(data_it);
        thread->update_status(ThreadStatus::run, ThreadStatus::wait);
        write_back();

        timer->event_set = !timer->is_pulse && !(timer->attr & SCE_KERNEL_EVENT_ATTR_AUTO_RESET);
        set_next_event();
        // notify the other waiting threads
        timer->condvar.notify_all();

        if (result_pattern)
            *result_pattern = SCE_KERNEL_EVENT_TIMER;
        return SCE_KERNEL_OK;
    } else {
        return SCE_KERNEL_ERROR_EVENT_COND;
    }
}

// this function is actually only called by simple_event_clear
SceInt32 timer_clear(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 clear_pattern) {
    TimerPtr timer = lock_and_find(event_id, kernel.timers, kernel.mutex);
    if (!timer) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVENT_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {}",
            export_name, event_id, thread_id);
    }

    std::lock_guard<std::mutex> guard(timer->mutex);
    timer->event_set = false;
    return SCE_KERNEL_OK;
}

SceInt32 timer_start(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle) {
    TimerPtr timer = lock_and_find(timer_handle, kernel.timers, kernel.mutex);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    if (timer->is_started)
        return 1;

    const std::lock_guard<std::mutex> guard(timer->mutex);
    timer->is_started = true;
    timer->time = get_current_time();

    if (timer->event_interval != 0)
        timer_schedule_event(timer);

    return SCE_KERNEL_OK;
}

SceInt32 timer_stop(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID timer_handle) {
    const TimerPtr timer = lock_and_find(timer_handle, kernel.timers, kernel.mutex);
    if (!timer)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);

    const std::lock_guard<std::mutex> timer_lock(timer->mutex);
    bool was_stopped = !timer->is_started;
    timer->is_started = false;
    timer->time = get_current_time();
    timer->next_event = std::numeric_limits<uint64_t>::max();

    return static_cast<int>(was_stopped);
}

// *********
// * Mutex *
// *********

SceUID mutex_create(SceUID *uid_out, KernelState &kernel, MemState &mem, const char *export_name, const char *mutex_name, SceUID thread_id, SceUInt attr, int init_count, Ptr<SceKernelLwMutexWork> workarea, SyncWeight weight) {
    if ((strlen(mutex_name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_MUTEX_ATTR_RECURSIVE | SCE_KERNEL_MUTEX_ATTR_CEILING | SCE_KERNEL_ATTR_TH_PRIO | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "mutex attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);
    if (init_count < 0) {
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    }
    if (init_count > 1 && !(attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE)) {
        return kernel_refuse(export_name, "count above 1 on a mutex that is not recursive", SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    }

    const MutexPtr mutex = std::make_shared<Mutex>();
    const SceUID uid = kernel.get_next_uid();
    mutex->uid = uid;
    mutex->init_count = init_count;
    mutex->lock_count = init_count;
    mutex->workarea = workarea;
    strncpy(mutex->name, mutex_name, KERNELOBJECT_MAX_NAME_LENGTH);
    mutex->attr = attr;
    mutex->owner = nullptr;
    mutex->owner_id = 0;
    if (init_count > 0) {
        const ThreadStatePtr thread = kernel.get_thread(thread_id);
        if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
            return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
        mutex->owner = thread;
        mutex->owner_id = thread_id;
    }
    if (mutex->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        mutex->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        mutex->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    if (weight == SyncWeight::Light) {
        SceKernelLwMutexWork *workarea_mem = workarea.get(mem);
        workarea_mem->lockCount = init_count;
        if (workarea_mem->lockCount)
            workarea_mem->owner = thread_id;
        workarea_mem->attr = attr;
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    auto &mutexes = get_mutexes(kernel, weight);
    mutexes.emplace(uid, mutex);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} init_count: {}",
            export_name, uid, thread_id, mutex_name, attr, init_count);
    }

    if (uid_out) {
        *uid_out = uid;
    }

    return SCE_KERNEL_OK;
}

SceUID mutex_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.mutexes.begin(), kernel.mutexes.end(), [=](const auto &mutex) {
        return strncmp(mutex.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.mutexes.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

inline static int mutex_lock_impl(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, int lock_count, MutexPtr &mutex, SyncWeight weight, SceUInt *timeout, bool only_try, SceUID relock_cond = 0) {
    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} timeout: {} waiting_threads: {}",
            export_name, mutex->uid, thread_id, mutex->name, mutex->attr, mutex->lock_count, timeout ? *timeout : 0,
            mutex->waiting_threads->size());
    }

    if (lock_count <= 0 || (lock_count > 1 && !(mutex->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE)))
        return kernel_refuse(export_name, "lock count", SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    // The thread handle and the wait bookkeeping are only needed once a thread has to block or take
    // ownership and this is the hottest call in the emulator
    std::unique_lock<std::mutex> mutex_lock(mutex->mutex);
    // deleted after the lookup
    if (mutex->deleted.load(std::memory_order_relaxed))
        return unknown_mutex_id(export_name, weight);

    const bool is_recursive = (mutex->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE);

    // Already owned
    if (mutex->lock_count > 0) {
        // Owned by ourselves
        if (mutex->owner_id == thread_id) {
            if (is_recursive) {
                if (weight == SyncWeight::Light) {
                    mutex->lock_count = static_cast<int>(static_cast<uint32_t>(mutex->lock_count) + static_cast<uint32_t>(lock_count));
                    mutex->workarea.get(mem)->lockCount = mutex->lock_count;
                    return SCE_KERNEL_OK;
                }
                if (lock_count > std::numeric_limits<int>::max() - mutex->lock_count)
                    return kernel_refuse(export_name, "lock count overflow", SCE_KERNEL_ERROR_MUTEX_LOCK_OVF);
                mutex->lock_count += lock_count;
                return SCE_KERNEL_OK;
            }
            if (weight == SyncWeight::Light)
                return RET_ERROR(SCE_KERNEL_ERROR_LW_MUTEX_RECURSIVE);

            return RET_ERROR(SCE_KERNEL_ERROR_MUTEX_RECURSIVE);
        }
        // Owned by someone else

        // Don't sleep if only_try is set
        if (only_try) {
            if (weight == SyncWeight::Light)
                return RET_ERROR(SCE_KERNEL_ERROR_LW_MUTEX_FAILED_TO_OWN);

            return RET_ERROR(SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN);
        }

        // Sleep thread!
        const ThreadStatePtr thread = kernel.get_thread(thread_id);
        if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
            return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
        thread->set_wait_reason("mutex", mutex->uid, mutex->owner_id);

        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        int32_t wake_error = 0;
        WaitingThreadData data;
        data.thread = thread;
        data.lock_count = lock_count;
        data.priority = thread->priority;
        data.wake_error = &wake_error;
        data.relock_cond = relock_cond;

        const auto data_it = mutex->waiting_threads->push(data);
        thread_lock.unlock();

        int res;
        while (true) {
            res = handle_timeout(kernel, thread, thread_lock, mutex_lock, mutex->waiting_threads, data_it, export_name, timeout);

            if (res != SCE_KERNEL_OK || wake_error || mutex->owner_id == thread_id || thread->is_delete_requested())
                break;

            thread_lock.lock();
            thread->update_status(ThreadStatus::wait, ThreadStatus::run);
            thread_lock.unlock();
        }
        if (res == SCE_KERNEL_OK && wake_error)
            return wake_error;

        if (weight == SyncWeight::Light) {
            mutex->workarea.get(mem)->lockCount = mutex->lock_count;
            if (mutex->owner_id == thread_id) {
                mutex->workarea.get(mem)->owner = thread_id;
            }
        }

        return res;
    }
    // Not owned so take ownership i.e. The one place an uncontended lock needs the handle
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    mutex->lock_count += lock_count;
    mutex->owner = thread;
    mutex->owner_id = thread_id;

    if (weight == SyncWeight::Light) {
        mutex->workarea.get(mem)->lockCount = mutex->lock_count;
        mutex->workarea.get(mem)->owner = thread_id;
    }

    return SCE_KERNEL_OK;
}

int mutex_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID mutexid, int lock_count, unsigned int *timeout, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    if (auto error = find_mutex(mutex, nullptr, kernel, export_name, mutexid, weight))
        return error;

    return mutex_lock_impl(kernel, mem, export_name, thread_id, lock_count, mutex, weight, timeout, false);
}

int mutex_try_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID mutexid, int lock_count, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    if (auto error = find_mutex(mutex, nullptr, kernel, export_name, mutexid, weight))
        return error;

    return mutex_lock_impl(kernel, mem, export_name, thread_id, lock_count, mutex, weight, nullptr, true);
}

inline static int mutex_unlock_impl(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, int unlock_count, MutexPtr &mutex) {
    const bool light = static_cast<bool>(mutex->workarea);
    if (unlock_count <= 0 || (unlock_count > 1 && !(mutex->attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE)))
        return kernel_refuse(export_name, "unlock count", SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    std::vector<PreemptTarget> woken;
    {
        const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);

        if (mutex->owner_id == thread_id) {
            if (unlock_count > mutex->lock_count) {
                return kernel_refuse(export_name, "unlock below zero", light ? SCE_KERNEL_ERROR_LW_MUTEX_UNLOCK_UDF : SCE_KERNEL_ERROR_MUTEX_UNLOCK_UDF);
            }

            mutex->lock_count -= unlock_count;

            if (mutex->lock_count == 0) {
                mutex->owner = nullptr;
                mutex->owner_id = 0;

                if (!mutex->waiting_threads->empty()) {
                    const auto waiting_thread_data = *mutex->waiting_threads->begin();
                    const auto waiting_thread = waiting_thread_data.thread;
                    const auto waiting_lock_count = waiting_thread_data.lock_count;

                    const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
                    waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                    if (kernel.preempt_on_wake)
                        woken.push_back({ waiting_thread, waiting_thread->priority, waiting_thread->affinity_mask, mutex, 0, 0 });

                    mutex->waiting_threads->pop();
                    mutex->lock_count += waiting_lock_count;
                    mutex->owner = waiting_thread;
                    mutex->owner_id = waiting_thread->id;
                }
            }

            // keep the lwmutex workarea in sync
            if (mutex->workarea) {
                SceKernelLwMutexWork *workarea_mem = mutex->workarea.get(mem);
                workarea_mem->lockCount = mutex->lock_count;
                workarea_mem->owner = mutex->owner ? mutex->owner->id : 0;
            }
        } else {
            // The kernel rejects an unlock by a thread that does not own the mutex
            static std::atomic<uint32_t> foreign_unlocks{ 0 };
            const uint32_t n = foreign_unlocks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || (n & 1023) == 0)
                LOG_WARN("[LWMUTEX] {}: thread {} unlocked mutex#{} '{}' it does not own (owner {}, lock_count {}) - returned NOT_OWNED (#{})",
                    export_name, thread_id, mutex->uid, mutex->name,
                    mutex->owner ? fmt::format("'{}' ({})", mutex->owner->name, mutex->owner->id) : std::string("nobody"), mutex->lock_count, n);
            return light ? SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED : SCE_KERNEL_ERROR_MUTEX_NOT_OWNED;
        }
    }

    if (!woken.empty())
        preempt_after_wake(kernel, thread_id, woken);

    return SCE_KERNEL_OK;
}

int mutex_unlock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID mutexid, int unlock_count, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    if (auto error = find_mutex(mutex, nullptr, kernel, export_name, mutexid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count, unlock_count,
            mutex->waiting_threads->size());
    }

    return mutex_unlock_impl(kernel, mem, export_name, thread_id, unlock_count, mutex);
}

int mutex_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    MutexPtrs *mutexes;
    if (auto error = find_mutex(mutex, &mutexes, kernel, export_name, mutexid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count,
            mutex->waiting_threads->size());
    }

    {
        const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
        mutex->deleted.store(true, std::memory_order_relaxed);
        log_delete_wakes(export_name, weight == SyncWeight::Light ? "deleted lightweight mutex" : "deleted mutex", *mutex, wake_waiters(mutex->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE), SCE_KERNEL_ERROR_WAIT_DELETE);
    }

    const int cond_error = static_cast<int>(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX : SCE_KERNEL_ERROR_WAIT_DELETE_MUTEX);
    std::vector<CondvarPtr> conds;
    {
        const std::lock_guard<std::mutex> kernel_guard(kernel.mutex);
        for (const auto &[uid, condvar] : get_condvars(kernel, weight)) {
            if (condvar->associated_mutex == mutex)
                conds.push_back(condvar);
        }
    }
    for (const CondvarPtr &condvar : conds) {
        const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
        log_delete_wakes(export_name, "deleted the mutex of cond", *condvar, wake_waiters(condvar->waiting_threads, cond_error), cond_error);
    }

    const std::lock_guard<std::mutex> kernel_guard(kernel.mutex);
    mutexes->erase(mutexid);

    return SCE_KERNEL_OK;
}

MutexPtr mutex_get(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID mutexid, SyncWeight weight) {
    assert(mutexid >= 0);

    MutexPtr mutex;
    MutexPtrs *mutexes;
    if (auto error = find_mutex(mutex, &mutexes, kernel, export_name, mutexid, weight))
        return nullptr;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} lock_count: {} waiting_threads: {}",
            export_name, mutexid, thread_id, mutex->name, mutex->attr, mutex->lock_count,
            mutex->waiting_threads->size());
    }
    return mutex;
}

// **************
// * RWLock *
// **************

SceUID rwlock_create(KernelState &kernel, MemState &mem, const char *export_name, const char *name, SceUID thread_id, SceUInt32 attr) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_RW_LOCK_ATTR_RECURSIVE | SCE_KERNEL_RW_LOCK_ATTR_CEILING | SCE_KERNEL_ATTR_TH_PRIO | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "reader/writer lock attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);

    const RWLockPtr rwlock = std::make_shared<RWLock>();
    const SceUID uid = kernel.get_next_uid();
    rwlock->uid = uid;
    strncpy(rwlock->name, name, KERNELOBJECT_MAX_NAME_LENGTH);
    rwlock->attr = attr;

    if (rwlock->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        rwlock->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        rwlock->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.rwlocks.emplace(uid, rwlock);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    return uid;
}

static bool rwlock_traced(std::atomic<uint32_t> &count, uint32_t &n) {
    n = count.fetch_add(1, std::memory_order_relaxed) + 1;
    return n <= 16 || (n & (n - 1)) == 0;
}

static std::string rwlock_caller(const MemState &mem, const ThreadState &thread) {
    std::string caller = fmt::format("lr 0x{:08X}, stack", thread.last_import_lr);
    const Address sp = read_sp(*thread.cpu);
    for (uint32_t k = 0; k < 16; k++) {
        uint32_t word;
        if (!debug_safe_copy_guest(mem, sp + k * 4, &word, sizeof(word)))
            break;
        caller += fmt::format(" {:08X}", word);
    }
    return caller;
}

static std::string rwlock_state(const RWLock &rwlock) {
    uint32_t readers = 0;
    uint32_t writers = 0;
    for (auto it = rwlock.waiting_threads->begin(); it != rwlock.waiting_threads->end(); ++it)
        ++((*it).is_write ? writers : readers);
    return fmt::format("lock count {}, writer {}, queued readers {} writers {}", rwlock.lock_count,
        rwlock.writer ? fmt::format("'{}' ({})", rwlock.writer->name, rwlock.writer->id) : std::string("none"), readers, writers);
}

static std::string rwlock_grant(RWLock &rwlock, ThreadDataQueueInterator<WaitingThreadData> it) {
    const WaitingThreadData data = *it;
    rwlock.waiting_threads->erase(it);
    if (data.is_write)
        rwlock.writer = data.thread;
    else
        rwlock.read_holds[data.thread->id]++;
    rwlock.lock_count++;
    const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
    data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
    return fmt::format(" '{}' ({}) to {}", data.thread->name, data.thread->id, data.is_write ? "write" : "read");
}

static std::string rwlock_hand_over(RWLock &rwlock, const bool wake_readers) {
    std::string woken;
    if (rwlock.writer || rwlock.waiting_threads->empty())
        return woken;
    for (auto it = rwlock.waiting_threads->begin(); it != rwlock.waiting_threads->end(); ++it) {
        if ((*it).is_write) {
            if (rwlock.lock_count == 0)
                woken = rwlock_grant(rwlock, it);
            return woken;
        }
    }
    while (wake_readers && !rwlock.waiting_threads->empty())
        woken += rwlock_grant(rwlock, rwlock.waiting_threads->begin());
    return woken;
}

SceInt32 rwlock_lock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID lock_id, uint32_t *timeout, bool is_write) {
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} timeout: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr, timeout ? *timeout : 0,
            rwlock->waiting_threads->size());
    }

    std::unique_lock<std::mutex> rwlock_lock(rwlock->mutex);
    if (rwlock->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (rwlock->writer == thread) {
        if (!is_write)
            return kernel_refuse(export_name, "read lock while holding the write lock", SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_LOCK);
        if (!(rwlock->attr & SCE_KERNEL_RW_LOCK_ATTR_RECURSIVE))
            return RET_ERROR(SCE_KERNEL_ERROR_RW_LOCK_RECURSIVE);
        if (rwlock->lock_count == std::numeric_limits<int32_t>::max())
            return kernel_refuse(export_name, "write lock count overflow", SCE_KERNEL_ERROR_RW_LOCK_LOCK_OVF);
        rwlock->lock_count++;
        return SCE_KERNEL_OK;
    }

    if (is_write ? (!rwlock->writer && rwlock->lock_count == 0) : (!rwlock->writer && rwlock->waiting_threads->empty())) {
        if (rwlock->lock_count == std::numeric_limits<int32_t>::max())
            return kernel_refuse(export_name, "read lock count overflow", SCE_KERNEL_ERROR_RW_LOCK_LOCK_OVF);
        if (is_write)
            rwlock->writer = thread;
        else
            rwlock->read_holds[thread_id]++;
        rwlock->lock_count++;
        return SCE_KERNEL_OK;
    }

    const auto own = rwlock->read_holds.find(thread_id);
    const int32_t own_reads = own == rwlock->read_holds.end() ? 0 : own->second;
    bool traced = false;
    if (own_reads > 0) {
        static std::atomic<uint32_t> own_write_waits{ 0 };
        static std::atomic<uint32_t> own_read_waits{ 0 };
        uint32_t n;
        if (rwlock_traced(is_write ? own_write_waits : own_read_waits, n)) {
            traced = true;
            LOG_WARN("[RWLOCK] {}: '{}' ({}) waits for {} lock of #{} '{}' holding {} read locks itself, timeout {}; {} (#{}) - {}",
                export_name, thread->name, thread_id, is_write ? "the write" : "another read", rwlock->uid, rwlock->name, own_reads,
                timeout ? fmt::format("{} us", *timeout) : std::string("none"), rwlock_state(*rwlock), n, rwlock_caller(mem, *thread));
        }
    }

    thread->set_wait_reason("rwlock", rwlock->uid, is_write);

    std::unique_lock<std::mutex> thread_lock(thread->mutex);
    thread->update_status(ThreadStatus::wait, ThreadStatus::run);

    int32_t wake_error = 0;
    WaitingThreadData data;
    data.thread = thread;
    data.is_write = is_write;
    data.priority = thread->priority;
    data.wake_error = &wake_error;

    const auto data_it = rwlock->waiting_threads->push(data);
    thread_lock.unlock();

    const auto wait_start = std::chrono::steady_clock::now();
    const int res = handle_timeout(kernel, thread, thread_lock, rwlock_lock, rwlock->waiting_threads, data_it, export_name, timeout);
    const int result = (res == SCE_KERNEL_OK && wake_error) ? wake_error : res;
    const std::string handed = (res != SCE_KERNEL_OK) ? rwlock_hand_over(*rwlock, true) : std::string();
    if (traced) {
        const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - wait_start).count();
        LOG_WARN("[RWLOCK] {}: '{}' ({}) wait for {} lock of #{} '{}' ended with {} after {} us{}; {}", export_name, thread->name,
            thread_id, is_write ? "the write" : "another read", rwlock->uid, rwlock->name, log_hex(static_cast<uint32_t>(result)), waited,
            handed.empty() ? std::string() : ", handed the lock to" + handed, rwlock_state(*rwlock));
    } else if (!handed.empty()) {
        static std::atomic<uint32_t> hand_overs{ 0 };
        uint32_t n;
        if (rwlock_traced(hand_overs, n))
            LOG_INFO("[RWLOCK] {}: '{}' ({}) left the queue of #{} '{}' without the lock ({}), handed it to{} (#{})", export_name,
                thread->name, thread_id, rwlock->uid, rwlock->name, log_hex(static_cast<uint32_t>(result)), handed, n);
    }
    return result;
}

SceInt32 rwlock_try_lock(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID lock_id, bool is_write) {
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    const std::lock_guard<std::mutex> rwlock_lock(rwlock->mutex);
    if (rwlock->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    const int res = [&]() -> int {
        if (is_write && rwlock->writer == thread) {
            if (!(rwlock->attr & SCE_KERNEL_RW_LOCK_ATTR_RECURSIVE))
                return SCE_KERNEL_ERROR_RW_LOCK_RECURSIVE;
            if (rwlock->lock_count == std::numeric_limits<int32_t>::max())
                return SCE_KERNEL_ERROR_RW_LOCK_LOCK_OVF;
            rwlock->lock_count++;
            return SCE_KERNEL_OK;
        }
        if (rwlock->writer || (is_write ? rwlock->lock_count != 0 : !rwlock->waiting_threads->empty()))
            return SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_LOCK;
        if (rwlock->lock_count == std::numeric_limits<int32_t>::max())
            return SCE_KERNEL_ERROR_RW_LOCK_LOCK_OVF;
        if (is_write)
            rwlock->writer = thread;
        else
            rwlock->read_holds[thread_id]++;
        rwlock->lock_count++;
        return SCE_KERNEL_OK;
    }();

    static std::atomic<uint32_t> read_tries{ 0 };
    static std::atomic<uint32_t> write_tries{ 0 };
    uint32_t n;
    if (rwlock_traced(is_write ? write_tries : read_tries, n))
        LOG_INFO("[RWLOCK] {}: '{}' ({}) on #{} '{}' returned {}; {} (#{})", export_name, thread->name, thread_id, rwlock->uid, rwlock->name, log_hex(static_cast<uint32_t>(res)), rwlock_state(*rwlock), n);
    return res;
}

SceInt32 rwlock_unlock(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID lock_id, bool is_write) {
    const ThreadStatePtr current_thread = kernel.get_thread(thread_id);
    if (!current_thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr,
            rwlock->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> rwlock_lock(rwlock->mutex);

    if (is_write) {
        if (rwlock->writer != current_thread)
            return kernel_refuse(export_name, "write unlock without the write lock", SCE_KERNEL_ERROR_RW_LOCK_NOT_OWNED);
        if (--rwlock->lock_count > 0)
            return SCE_KERNEL_OK;
        rwlock->writer.reset();

        const size_t queued = rwlock->waiting_threads->size();
        size_t readers_ahead = 0;
        for (auto it = rwlock->waiting_threads->begin(); it != rwlock->waiting_threads->end() && !(*it).is_write; ++it)
            readers_ahead++;
        const std::string handed = rwlock_hand_over(*rwlock, true);
        if (readers_ahead > 0 && readers_ahead < queued) {
            static std::atomic<uint32_t> writer_first{ 0 };
            uint32_t n;
            if (rwlock_traced(writer_first, n))
                LOG_INFO("[RWLOCK] {}: '{}' ({}) released #{} '{}' to{} ahead of {} queued readers (#{})", export_name,
                    current_thread->name, thread_id, rwlock->uid, rwlock->name, handed, readers_ahead, n);
        }
        return SCE_KERNEL_OK;
    }

    if (rwlock->writer)
        return kernel_refuse(export_name, "read unlock of a write-locked lock", SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_UNLOCK);
    if (rwlock->lock_count <= 0)
        return kernel_refuse(export_name, "read unlock of an unlocked lock", SCE_KERNEL_ERROR_RW_LOCK_UNLOCK_UDF);
    rwlock->lock_count--;

    const auto held = rwlock->read_holds.find(thread_id);
    if (held != rwlock->read_holds.end()) {
        if (--held->second == 0)
            rwlock->read_holds.erase(held);
    } else {
        static std::atomic<uint32_t> foreign_unlocks{ 0 };
        uint32_t n;
        if (rwlock_traced(foreign_unlocks, n))
            LOG_WARN("[RWLOCK] {}: '{}' ({}) read unlocked #{} '{}' holding no read lock itself (the Vita allows it); {} (#{}) - {}",
                export_name, current_thread->name, thread_id, rwlock->uid, rwlock->name, rwlock_state(*rwlock), n,
                rwlock_caller(mem, *current_thread));
    }

    if (rwlock->lock_count == 0)
        rwlock_hand_over(*rwlock, false);
    return SCE_KERNEL_OK;
}

SceInt32 rwlock_delete(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID lock_id) {
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
    const RWLockPtr rwlock = lock_and_find(lock_id, kernel.rwlocks, kernel.mutex);

    if (!rwlock)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} waiting_threads: {}",
            export_name, lock_id, thread_id, rwlock->name, rwlock->attr,
            rwlock->waiting_threads->size());
    }

    {
        const std::lock_guard<std::mutex> rwlock_lock(rwlock->mutex);
        rwlock->deleted = true;
        log_delete_wakes(export_name, "deleted reader/writer lock", *rwlock, wake_waiters(rwlock->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE), SCE_KERNEL_ERROR_WAIT_DELETE);
    }

    const std::lock_guard<std::mutex> kernel_guard(kernel.mutex);
    kernel.rwlocks.erase(lock_id);

    return SCE_KERNEL_OK;
}

// **************
// * Semaphore *
// **************

SceUID semaphore_create(KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, int init_val, int max_val) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_ATTR_TH_PRIO | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "semaphore attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);
    if (init_val < 0 || max_val <= 0 || init_val > max_val)
        return kernel_refuse(export_name, "semaphore count", SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    const SemaphorePtr semaphore = std::make_shared<Semaphore>();
    const SceUID uid = kernel.get_next_uid();
    semaphore->uid = uid;
    semaphore->init_val = init_val;
    semaphore->val = init_val;
    semaphore->max = max_val;
    semaphore->attr = attr;
    strncpy(semaphore->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (semaphore->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        semaphore->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        semaphore->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} init_val: {} max_val: {}",
            export_name, uid, thread_id, name, attr, init_val, max_val);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.semaphores.emplace(uid, semaphore);

    return uid;
}

SceUID semaphore_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.semaphores.begin(), kernel.semaphores.end(), [=](const auto &sema) {
        return strncmp(sema.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.semaphores.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

SceInt32 semaphore_wait(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaId, SceInt32 needCount, SceUInt32 *pTimeout) {
    assert(semaId >= 0);

    // TODO Don't lock twice.
    const SemaphorePtr semaphore = lock_and_find(semaId, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }
    if (needCount <= 0 || needCount > semaphore->max)
        return kernel_refuse(export_name, "wait count", SCE_KERNEL_ERROR_ILLEGAL_COUNT);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} timeout: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            pTimeout ? *pTimeout : 0, semaphore->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    thread->set_wait_reason("sema", semaId, needCount);
    std::unique_lock<std::mutex> semaphore_lock(semaphore->mutex);
    if (semaphore->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);

    if (semaphore->val < needCount) {
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.priority = thread->priority;
        data.signal = needCount;

        bool was_canceled = false;
        data.was_canceled = &was_canceled;
        int32_t wake_error = 0;
        data.wake_error = &wake_error;

        const auto data_it = semaphore->waiting_threads->push(data);
        thread_lock.unlock();

        auto res = handle_timeout(kernel, thread, thread_lock, semaphore_lock, semaphore->waiting_threads, data_it, export_name, pTimeout);
        if (was_canceled)
            res = SCE_KERNEL_ERROR_WAIT_CANCEL;
        else if (res == SCE_KERNEL_OK && wake_error)
            res = wake_error;
        return res;
    } else {
        semaphore->val -= needCount;
    }

    return SCE_KERNEL_OK;
}

int semaphore_signal(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid, int signal) {
    assert(semaid >= 0);

    // TODO Don't lock twice.
    const SemaphorePtr semaphore = lock_and_find(semaid, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} signal: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val, signal,
            semaphore->waiting_threads->size());
    }

    const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);

    if (signal < 0)
        return kernel_refuse(export_name, "signal count", SCE_KERNEL_ERROR_ILLEGAL_COUNT);
    if (signal > semaphore->max - semaphore->val) {
        return RET_ERROR(SCE_KERNEL_ERROR_SEMA_OVF);
    }
    semaphore->val += signal;

    while (!semaphore->waiting_threads->empty()) {
        const auto waiting_thread_data = *semaphore->waiting_threads->begin();
        const auto waiting_thread = waiting_thread_data.thread;
        const auto waiting_signal_count = waiting_thread_data.signal;

        if (semaphore->val < waiting_signal_count)
            break;

        const std::unique_lock<std::mutex> waiting_thread_lock(waiting_thread->mutex);

        waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

        semaphore->waiting_threads->pop();
        semaphore->val -= waiting_signal_count;
    }

    return SCE_KERNEL_OK;
}

int semaphore_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid) {
    assert(semaid >= 0);

    // TODO: Don't lock twice
    const SemaphorePtr semaphore = lock_and_find(semaid, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            semaphore->waiting_threads->size());
    }

    {
        const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);
        semaphore->deleted = true;
        log_delete_wakes(export_name, "deleted semaphore", *semaphore, wake_waiters(semaphore->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE), SCE_KERNEL_ERROR_WAIT_DELETE);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.semaphores.erase(semaid);

    return SCE_KERNEL_OK;
}

int semaphore_cancel(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID semaid, SceInt32 setCount, SceUInt32 *pNumWaitThreads) {
    assert(semaid >= 0);

    // TODO: Don't lock twice
    const SemaphorePtr semaphore = lock_and_find(semaid, kernel.semaphores, kernel.mutex);
    if (!semaphore) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} val: {} waiting_threads: {}",
            export_name, semaphore->uid, thread_id, semaphore->name, semaphore->attr, semaphore->val,
            semaphore->waiting_threads->size());
    }

    SceUInt32 nb_threads = 0;
    const std::lock_guard<std::mutex> semaphore_lock(semaphore->mutex);
    while (!semaphore->waiting_threads->empty()) {
        const auto &waiting_thread_data = *semaphore->waiting_threads->begin();
        const auto waiting_thread = waiting_thread_data.thread;

        const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);

        if (waiting_thread_data.was_canceled) {
            *waiting_thread_data.was_canceled = true;
        }

        waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

        semaphore->waiting_threads->erase(semaphore->waiting_threads->begin());
        nb_threads++;
    }

    if (semaphore->val < setCount) {
        return SCE_KERNEL_ERROR_ILLEGAL_COUNT;
    }
    if (setCount < 0) {
        semaphore->val = semaphore->init_val;
    } else {
        semaphore->val = setCount;
    }
    if (pNumWaitThreads)
        *pNumWaitThreads = nb_threads;
    return SCE_KERNEL_OK;
}

// **********************
// * Condition Variable *
// **********************

SceUID condvar_create(SceUID *uid_out, KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, SceUID assoc_mutexid, SyncWeight weight) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    MutexPtr assoc_mutex;
    if (auto error = find_mutex(assoc_mutex, nullptr, kernel, export_name, assoc_mutexid, weight))
        return error;

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} assoc_mutexid: {}",
            export_name, uid, thread_id, name, attr, assoc_mutexid);
    }

    const CondvarPtr condvar = std::make_shared<Condvar>();
    condvar->uid = uid;
    condvar->attr = attr;
    condvar->associated_mutex = std::move(assoc_mutex);
    strncpy(condvar->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (condvar->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        condvar->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        condvar->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    auto &condvars = get_condvars(kernel, weight);
    condvars.emplace(uid, condvar);

    if (uid_out)
        *uid_out = uid;
    return SCE_KERNEL_OK;
}

int condvar_wait(KernelState &kernel, MemState &mem, const char *export_name, SceUID thread_id, SceUID condid, SceUInt *timeout, SyncWeight weight) {
    assert(condid >= 0);

    CondvarPtr condvar;
    CondvarPtrs *condvars;
    if (auto error = find_condvar(condvar, &condvars, kernel, export_name, condid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} name: \"{}\" attr: {} assoc_mutexid: {} timeout: {} waiting_threads: {}",
            export_name, condvar->uid, condvar->name, condvar->attr, condvar->associated_mutex->uid,
            timeout ? *timeout : 0, condvar->waiting_threads->size());
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    const int delete_mutex_error = static_cast<int>(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX : SCE_KERNEL_ERROR_WAIT_DELETE_MUTEX);
    if (const MutexPtr &assoc = condvar->associated_mutex) {
        std::unique_lock<std::mutex> assoc_lock(assoc->mutex);
        if (assoc->deleted.load(std::memory_order_relaxed))
            return kernel_refuse(export_name, "wait on a cond whose mutex was deleted", delete_mutex_error);
        if (assoc->owner_id != thread_id) {
            const std::string owner = assoc->owner ? fmt::format("'{}' ({})", assoc->owner->name, assoc->owner_id) : std::string("nobody");
            const int lock_count = assoc->lock_count;
            assoc_lock.unlock();
            const int error = static_cast<int>(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED : SCE_KERNEL_ERROR_MUTEX_NOT_OWNED);
            static std::atomic<uint32_t> rejected{ 0 };
            static std::atomic<int64_t> last_log_us{ 0 };
            const uint32_t n = rejected.fetch_add(1, std::memory_order_relaxed) + 1;
            const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (n <= 16 || now_us - last_log_us.load(std::memory_order_relaxed) >= 1'000'000) {
                last_log_us.store(now_us, std::memory_order_relaxed);
                LOG_WARN("[LWCOND] {}: '{}' ({}) waited on cond#{} '{}' without owning its mutex#{} '{}' (owner {}, lock_count {}, timeout {}) - returned 0x{:X} at once, no wait (#{})",
                    export_name, thread->name, thread_id, condvar->uid, condvar->name, assoc->uid, assoc->name, owner, lock_count,
                    timeout ? std::to_string(*timeout) : std::string("none"), static_cast<uint32_t>(error), n);
            }
            return error;
        }
    }

    thread->set_wait_reason("cond", condvar->uid, condvar->associated_mutex ? condvar->associated_mutex->uid : 0);
    std::unique_lock<std::mutex> condition_variable_lock(condvar->mutex);
    if (condvar->deleted)
        return unknown_cond_id(export_name, weight);
    if (condvar->associated_mutex && condvar->associated_mutex->deleted.load(std::memory_order_relaxed))
        return kernel_refuse(export_name, "wait on a cond whose mutex was deleted", delete_mutex_error);

    if (auto error = mutex_unlock_impl(kernel, mem, export_name, thread_id, 1, condvar->associated_mutex))
        return error;

    std::unique_lock<std::mutex> thread_lock(thread->mutex);
    thread->update_status(ThreadStatus::wait, ThreadStatus::run);

    int32_t wake_error = 0;
    WaitingThreadData data;
    data.thread = thread;
    data.priority = thread->priority;
    data.wake_error = &wake_error;

    const auto data_it = condvar->waiting_threads->push(data);
    thread_lock.unlock();
    cond_record(condvar->uid, thread_id, 0, static_cast<uint32_t>(condvar->waiting_threads->size()), 0);

    const int wait_res = handle_timeout(kernel, thread, thread_lock, condition_variable_lock, condvar->waiting_threads, data_it, export_name, timeout);
    condition_variable_lock.unlock();
    cond_record(condvar->uid, thread_id, 1, static_cast<uint32_t>(condvar->waiting_threads->size()), wake_error ? wake_error : wait_res);

    if (wait_res == SCE_KERNEL_OK && wake_error)
        return wake_error;

    // as on a Vita, the woken thread re-takes the mutex only once it is back on its core
    core_lock_take_current();
    const CallbackWaitScope no_callbacks(false);
    const auto relock = [&] {
        const int res = mutex_lock_impl(kernel, mem, export_name, thread_id, 1, condvar->associated_mutex, weight, nullptr, false, condid);
        if (res == static_cast<int>(SCE_KERNEL_ERROR_WAIT_DELETE) || res == static_cast<int>(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_UNKNOWN_LW_MUTEX_ID : SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID))
            return delete_mutex_error;
        return res;
    };

    // The kernel hands the associated mutex back to the waiter before returning no matter how the wait
    // ended, and Sony's own libraries depend on that: the Fios scheduler records itself as the owner of
    // its lock after every return from sceKernelWaitLwCond, timeout included, and traps on a later unlock
    // by a thread that is not the recorded owner. Returning WAIT_TIMEOUT without the mutex let another
    // thread take and release it in between, which is exactly that trap. The re-lock is untimed; a
    // waiter that times out still comes back owning the mutex.
    if (wait_res != SCE_KERNEL_OK) {
        ThreadStatePtr holder;
        {
            const std::lock_guard<std::mutex> owner_guard(condvar->associated_mutex->mutex);
            holder = condvar->associated_mutex->owner;
        }
        const auto relock_start = std::chrono::steady_clock::now();
        const int lock_res = relock();
        const auto relock_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - relock_start).count();
        static std::atomic<uint32_t> timeouts{ 0 };
        static std::atomic<int64_t> last_log_us{ 0 };
        const uint32_t n = timeouts.fetch_add(1, std::memory_order_relaxed) + 1;
        const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (n <= 8 || holder || lock_res != SCE_KERNEL_OK || now_us - last_log_us.load(std::memory_order_relaxed) >= 60'000'000) {
            last_log_us.store(now_us, std::memory_order_relaxed);
            LOG_DEBUG("[LWCOND] {}: timed wait on cond#{} '{}' by '{}' ({}) timed out; re-acquired mutex#{} (held by {} at the timeout, re-lock took {} us, result 0x{:X}) - timeout #{}",
                export_name, condvar->uid, condvar->name, thread->name, thread_id, condvar->associated_mutex->uid,
                holder ? fmt::format("'{}' ({})", holder->name, holder->id) : std::string("nobody"), relock_us, static_cast<uint32_t>(lock_res), n);
        }
        return lock_res < 0 ? lock_res : wait_res;
    }
    return relock();
}

int condvar_signal(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID condid, Condvar::SignalTarget signal_target, SyncWeight weight) {
    assert(condid >= 0);

    CondvarPtr condvar;
    CondvarPtrs *condvars;
    if (auto error = find_condvar(condvar, &condvars, kernel, export_name, condid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} name: \"{}\" attr: {} assoc_mutexid: {} waiting_threads: {}",
            export_name, condvar->uid, condvar->name, condvar->attr, condvar->associated_mutex->uid,
            condvar->waiting_threads->size());
    }

    const auto target_type = signal_target.type;

    const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
    auto &waiting_threads = condvar->waiting_threads;

    if (target_type == Condvar::SignalTarget::Type::Specific) {
        ThreadStatePtr waiting_thread = lock_and_find(signal_target.thread_id, kernel.threads, kernel.mutex);
        // Search for specified waiting thread
        auto waiting_thread_iter = waiting_threads->find(waiting_thread);
        if (waiting_thread_iter != waiting_threads->end()) {
            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);

            waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
            waiting_threads->erase(waiting_thread_iter);
        } else {
            // Returning ok here silently dropped the wake
            cond_record(condid, thread_id, 3, 0, 0);
            LOG_ERROR("[SYNCLOST] {}: SignalCondTo target '{}' (tid {}) is NOT waiting on cv {} - signal undeliverable, returning error", export_name, waiting_thread ? waiting_thread->name : "?", signal_target.thread_id, condid);
            if (!waiting_thread)
                return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
            return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_THREAD_ID);
        }
        cond_record(condid, thread_id, 2, 1, 0);
    } else {
        const bool wake_all = (target_type == Condvar::SignalTarget::Type::All);
        uint32_t woken = 0;
        while (!waiting_threads->empty()) {
            const auto waiting_thread_data = *waiting_threads->begin();
            auto waiting_thread = waiting_thread_data.thread;
            const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);
            waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
            waiting_threads->pop();
            woken++;
            if (!wake_all)
                break;
        }
        cond_record(condid, thread_id, woken ? 2 : 3, woken, 0);
    }

    return SCE_KERNEL_OK;
}

int condvar_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID condid, SyncWeight weight) {
    assert(condid >= 0);

    CondvarPtr condvar;
    CondvarPtrs *condvars;
    if (auto error = find_condvar(condvar, &condvars, kernel, export_name, condid, weight))
        return error;

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} assoc_mutexid: {} waiting_threads: {}",
            export_name, condvar->uid, thread_id, condvar->name, condvar->attr, condvar->associated_mutex->uid,
            condvar->waiting_threads->size());
    }

    const int error = static_cast<int>(weight == SyncWeight::Light ? SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND : SCE_KERNEL_ERROR_WAIT_DELETE_COND);
    {
        const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
        condvar->deleted = true;
        log_delete_wakes(export_name, "deleted cond", *condvar, wake_waiters(condvar->waiting_threads, error), error);

        if (const MutexPtr &mutex = condvar->associated_mutex) {
            const std::lock_guard<std::mutex> mutex_lock(mutex->mutex);
            std::string relocking;
            for (auto it = mutex->waiting_threads->begin(); it != mutex->waiting_threads->end();) {
                const WaitingThreadData data = *it;
                if (data.relock_cond != condid) {
                    ++it;
                    continue;
                }
                mutex->waiting_threads->erase(it++);
                if (data.wake_error)
                    *data.wake_error = error;
                const std::lock_guard<std::mutex> thread_lock(data.thread->mutex);
                if (data.thread->status == ThreadStatus::wait)
                    data.thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                relocking += fmt::format(" '{}' ({})", data.thread->name, data.thread->id);
            }
            log_delete_wakes(export_name, "deleted cond (threads taking its mutex back)", *condvar, relocking, error);
        }
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    condvars->erase(condid);

    return SCE_KERNEL_OK;
}

// **************
// * Event Flag *
// **************

SceUID eventflag_clear(KernelState &kernel, const char *export_name, SceUID evfId, SceUInt32 bitPattern) {
    const EventFlagPtr event = lock_and_find(evfId, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} bitPattern: {:#b}",
            export_name, evfId, bitPattern);
    }

    const SceUID clearer = evf_calling_thread();
    const std::lock_guard<std::mutex> event_lock(event->mutex);

    const uint32_t erased = static_cast<uint32_t>(event->flags) & ~bitPattern & event->pending_bits;
    if (erased) {
        event->lost_bits |= erased;
        event->lost_setter = event->pending_setter;
        event->lost_clearer = clearer;
        event->lost_ms = evf_now_ms();
    }
    event->pending_bits &= bitPattern;
    event->flags &= bitPattern;
    evf_record(evfId, clearer, 1, bitPattern, event->flags, 0);

    return SCE_KERNEL_OK;
}

SceUID eventflag_create(KernelState &kernel, const char *export_name, SceUID thread_id, const char *pName, SceUInt32 attr, SceUInt32 initPattern) {
    if (((attr & 0x80) == 0x80) && (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_ATTR_MULTI | SCE_KERNEL_ATTR_TH_PRIO | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "event flag attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} bitPattern: {:#b}",
            export_name, uid, thread_id, pName, attr, initPattern);
    }

    const EventFlagPtr event = std::make_shared<EventFlag>();
    event->uid = uid;
    event->flags = initPattern;
    strncpy(event->name, pName, KERNELOBJECT_MAX_NAME_LENGTH);
    event->attr = attr;
    if (event->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        event->waiting_threads = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        event->waiting_threads = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.eventflags.emplace(uid, event);

    return uid;
}

SceUID eventflag_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.eventflags.begin(), kernel.eventflags.end(), [=](const auto &evf) {
        return strncmp(evf.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.eventflags.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

static int eventflag_waitorpoll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, unsigned int flags, unsigned int wait, unsigned int *outBits, SceUInt *timeout, bool dowait) {
    assert(event_id >= 0);

    if (outBits)
        *outBits = 0;

    // TODO Don't lock twice.
    const EventFlagPtr event = lock_and_find(event_id, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }
    if (flags == 0)
        return kernel_refuse(export_name, "wait for pattern 0", SCE_KERNEL_ERROR_INVALID_ARGUMENT);
    if ((wait & ~(SCE_EVENT_WAITOR | SCE_EVENT_WAITCLEAR | SCE_EVENT_WAITCLEAR_PAT)) || ((wait & SCE_EVENT_WAITCLEAR) && (wait & SCE_EVENT_WAITCLEAR_PAT)))
        return kernel_refuse(export_name, "wait mode", SCE_KERNEL_ERROR_ILLEGAL_MODE);

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} wait_flags: {:#b} timeout: {}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, flags, timeout ? *timeout : 0,
            event->waiting_threads->size());
    }

    if ((event->attr & 0x1000) == 0 && event->waiting_threads->size() > 0) {
        return RET_ERROR(SCE_KERNEL_ERROR_EVF_MULTI);
    }

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    std::unique_lock<std::mutex> event_lock(event->mutex);
    if (event->deleted)
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);

    bool condition;
    if (wait & SCE_EVENT_WAITOR) {
        condition = event->flags & flags;
    } else {
        condition = (event->flags & flags) == flags;
    }

    if (outBits && (condition || !dowait)) {
        *outBits = event->flags;
    }

    if (condition) {
        const uint32_t taken = static_cast<uint32_t>(event->flags) & flags;
        if (wait & SCE_EVENT_WAITCLEAR) {
            event->flags = 0;
        }

        if (wait & SCE_EVENT_WAITCLEAR_PAT) {
            event->flags &= ~flags;
        }
        event->pending_bits &= ~taken & static_cast<uint32_t>(event->flags);
        evf_record(event_id, thread_id, 2, flags, event->flags, 0);

        return SCE_KERNEL_OK;
    } else if (dowait) {
        evf_record(event_id, thread_id, 3, flags, event->flags, static_cast<uint32_t>(wait));
        thread->set_wait_reason("evf", event->uid, flags);
        std::unique_lock<std::mutex> thread_lock(thread->mutex);
        thread->update_status(ThreadStatus::wait, ThreadStatus::run);

        WaitingThreadData data;
        data.thread = thread;
        data.wait = wait;
        data.flags = flags;
        data.outBits = outBits;
        data.priority = thread->priority;

        bool was_canceled = false;
        data.was_canceled = &was_canceled;
        int32_t wake_error = 0;
        data.wake_error = &wake_error;

        const auto data_it = event->waiting_threads->push(data);
        thread_lock.unlock();

        int err = handle_timeout(kernel, thread, thread_lock, event_lock, event->waiting_threads, data_it, export_name, timeout);
        if (err < 0 && outBits)
            *outBits = 0;
        if (was_canceled)
            err = SCE_KERNEL_ERROR_WAIT_CANCEL;
        else if (err == SCE_KERNEL_OK && wake_error)
            err = wake_error;

        return err;
    } else {
        return SCE_KERNEL_ERROR_EVF_COND;
    }
}

SceInt32 eventflag_wait(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID evfId, SceUInt32 bitPattern, SceUInt32 waitMode, SceUInt32 *pResultPat, SceUInt32 *pTimeout) {
    return eventflag_waitorpoll(kernel, export_name, thread_id, evfId, bitPattern, waitMode, pResultPat, pTimeout, true);
}

int eventflag_poll(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, unsigned int flags, unsigned int wait, unsigned int *outBits) {
    return eventflag_waitorpoll(kernel, export_name, thread_id, event_id, flags, wait, outBits, 0, false);
}

int KernelState::try_break_provable_evf_cycle(bool dry_run) {
    struct FlagInfo {
        EventFlagPtr event;
        std::set<SceUID> waiter_tids;
        uint32_t wanted_union = 0;
    };
    std::unordered_map<SceUID, FlagInfo> flags;
    std::unordered_map<SceUID, SceUID> thread_waits_on;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (const auto &[uid, event] : eventflags) {
            const std::lock_guard<std::mutex> evlock(event->mutex);
            if (event->waiting_threads->empty())
                continue;
            FlagInfo fi;
            fi.event = event;
            for (const auto &w : *event->waiting_threads) {
                if (!w.thread)
                    continue;
                fi.waiter_tids.insert(w.thread->id);
                fi.wanted_union |= w.flags;
                thread_waits_on[w.thread->id] = uid;
            }
            flags.emplace(uid, std::move(fi));
        }
    }
    if (flags.empty())
        return 0;

    std::unordered_map<SceUID, std::set<SceUID>> setters_snapshot;
    {
        const std::lock_guard<std::mutex> lock(evf_setters_mutex);
        setters_snapshot = evf_setters;
    }

    constexpr uint64_t PROVABLE_DEAD_STABLE_MS = 3000;
    const uint64_t now_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());

    int broken = 0;
    std::set<SceUID> dead_now;
    for (auto &[uid, fi] : flags) {
        const auto st = setters_snapshot.find(uid);
        bool all_setters_blocked_here = st != setters_snapshot.end() && !st->second.empty();
        if (all_setters_blocked_here) {
            for (const SceUID setter : st->second) {
                const auto w = thread_waits_on.find(setter);
                if (w == thread_waits_on.end() || !flags.count(w->second)) {
                    all_setters_blocked_here = false;
                    break;
                }
            }
        }
        if (!all_setters_blocked_here)
            continue;
        dead_now.insert(uid);
        uint64_t dead_for_ms = 0;
        {
            const std::lock_guard<std::mutex> lock(evf_dead_since_mutex);
            dead_for_ms = now_ms - evf_dead_since.try_emplace(uid, now_ms).first->second;
        }
        const bool stable = dead_for_ms >= PROVABLE_DEAD_STABLE_MS;
        LOG_WARN("[EVFCYCLE]{} flag {} '{}' looks PROVABLY dead for {} ms: every historical setter is itself blocked on a flag with waiters - {} bits 0x{:X}",
            dry_run ? " (DRY-RUN)" : "", uid, fi.event->name, dead_for_ms,
            dry_run ? "would set" : (stable ? "setting" : "waiting for the verdict to hold before setting"), fi.wanted_union);
        if (dry_run || !stable)
            continue;
        eventflag_set(*this, "provable_cycle_breaker", 0, uid, fi.wanted_union);
        broken++;
    }
    {
        const std::lock_guard<std::mutex> lock(evf_dead_since_mutex);
        std::erase_if(evf_dead_since, [&dead_now](const auto &entry) { return !dead_now.count(entry.first); });
    }
    return broken;
}

int KernelState::rescue_lost_evf_sets(uint64_t min_age_ms) {
    struct Waiter {
        SceUID tid;
        uint32_t wanted;
        uint32_t mode;
    };
    struct FlagSnap {
        std::string name;
        uint32_t flags = 0;
        std::vector<Waiter> waiters;
        uint32_t lost = 0;
        SceUID lost_setter = 0;
        SceUID lost_clearer = 0;
        uint64_t lost_ms = 0;
    };
    std::unordered_map<SceUID, FlagSnap> waited;
    std::unordered_map<SceUID, SceUID> thread_waits_on;
    bool any_lost = false;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (const auto &[uid, event] : eventflags) {
            const std::lock_guard<std::mutex> evlock(event->mutex);
            if (event->waiting_threads->empty())
                continue;
            FlagSnap snap;
            snap.name = event->name;
            snap.flags = static_cast<uint32_t>(event->flags);
            for (const auto &w : *event->waiting_threads) {
                if (!w.thread)
                    continue;
                snap.waiters.push_back({ w.thread->id, static_cast<uint32_t>(w.flags), static_cast<uint32_t>(w.wait) });
                thread_waits_on[w.thread->id] = uid;
            }
            snap.lost = event->lost_bits;
            snap.lost_setter = event->lost_setter;
            snap.lost_clearer = event->lost_clearer;
            snap.lost_ms = event->lost_ms;
            any_lost |= snap.lost != 0;
            waited.emplace(uid, std::move(snap));
        }
    }
    if (!any_lost)
        return 0;

    std::unordered_map<SceUID, std::set<SceUID>> setters_snapshot;
    {
        const std::lock_guard<std::mutex> lock(evf_setters_mutex);
        setters_snapshot = evf_setters;
    }
    const auto thread_name = [this](const SceUID tid) {
        const ThreadStatePtr t = get_thread(tid);
        return t ? t->name : std::string("?");
    };

    const uint64_t now_ms = evf_now_ms();
    int rescued = 0;
    for (const auto &[uid, snap] : waited) {
        if (!snap.lost || now_ms - snap.lost_ms < min_age_ms)
            continue;
        const auto st = setters_snapshot.find(uid);
        if (st == setters_snapshot.end() || st->second.empty()
            || std::any_of(st->second.begin(), st->second.end(), [&](const SceUID setter) { return !thread_waits_on.count(setter); }))
            continue;
        for (const Waiter &w : snap.waiters) {
            const uint32_t give = snap.lost & w.wanted;
            if (!give || w.tid == snap.lost_setter)
                continue;
            const uint32_t have = snap.flags | give;
            if ((w.mode & SCE_EVENT_WAITOR) ? !(have & w.wanted) : (have & w.wanted) != w.wanted)
                continue;
            LOG_WARN("Event flag {} '{}': '{}' ({}) cleared bits 0x{:X} that '{}' ({}) had set before any thread took them, and '{}' ({}) would wait for them forever (every thread that ever set this flag is blocked), ignoring the clear for those bits",
                uid, snap.name, thread_name(snap.lost_clearer), snap.lost_clearer, give, thread_name(snap.lost_setter), snap.lost_setter,
                thread_name(w.tid), w.tid);
            {
                const EventFlagPtr event = lock_and_find(uid, eventflags, mutex);
                if (!event)
                    break;
                const std::lock_guard<std::mutex> evlock(event->mutex);
                event->lost_bits &= ~give;
            }
            eventflag_set(*this, "lost_set_rescue", 0, uid, give);
            rescued++;
            break;
        }
    }
    return rescued;
}

void KernelState::clear_evf_cycle_history() {
    {
        const std::lock_guard<std::mutex> lock(evf_setters_mutex);
        evf_setters.clear();
    }
    const std::lock_guard<std::mutex> lock(evf_dead_since_mutex);
    evf_dead_since.clear();
}

void KernelState::log_eventflag_history() {
    std::vector<std::pair<SceUID, EventFlagPtr>> evsnap;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (const auto &[uid, event] : eventflags)
            evsnap.emplace_back(uid, event);
    }
    for (const auto &[uid, event] : evsnap) {
        if (!event)
            continue;
        std::unique_lock<std::mutex> evlock(event->mutex, std::try_to_lock);
        if (!evlock.owns_lock())
            continue;
        if (event->waiting_threads->empty())
            continue;
        std::string waiters;
        for (const auto &w : *event->waiting_threads)
            waiters += fmt::format(" [tid={} wants=0x{:X} mode=0x{:X}]", w.thread ? w.thread->id : -1, w.flags, w.wait);
        LOG_ERROR("HANG EVF: flag {} '{}' current=0x{:X} waiters:{}", uid, event->name, event->flags, waiters);
    }
    const uint64_t next = evf_ring_next.load(std::memory_order_relaxed);
    const uint64_t count = std::min<uint64_t>(next, EVF_RING_SIZE);
    static const char *op_names[] = { "SET", "CLEAR", "WAIT_OK", "WAIT_BLOCK", "CANCEL" };
    std::string hist;
    for (uint64_t k = next - count; k < next; k++) {
        const EvfOp &e = evf_ring[k % EVF_RING_SIZE];
        hist += fmt::format("{} ms={} evf={} tid={} bits=0x{:X} after=0x{:X} woken_or_mode={}\n",
            op_names[e.op <= 4 ? e.op : 4], e.ms, e.evf, e.thread, e.bits, e.flags_after, e.woken);
    }
    LOG_ERROR("HANG EVF HISTORY ({} op(s), oldest first):\n{}", count, hist);
}

void KernelState::log_condvar_history() {
    const uint64_t next = cond_ring_next.load(std::memory_order_relaxed);
    const uint64_t count = std::min<uint64_t>(next, COND_RING_SIZE);
    static const char *op_names[] = { "WAIT_BLOCK", "WAIT_DONE", "SIGNAL", "SIGNAL_TO_NOBODY" };
    std::string hist;
    uint32_t undelivered = 0;
    for (uint64_t k = next - count; k < next; k++) {
        const CondOp &c = cond_ring[k % COND_RING_SIZE];
        if (c.op == 3)
            undelivered++;
        hist += fmt::format("{} ms={} cond={} tid={} waiters={} res=0x{:X}\n",
            op_names[c.op <= 3 ? c.op : 3], c.ms, c.cond, c.thread, c.waiters, static_cast<uint32_t>(c.result));
    }
    LOG_ERROR("HANG COND HISTORY ({} op(s), {} delivered to nobody, oldest first):\n{}", count, undelivered, hist);
}

int KernelState::nudge_all_condvar_waiters() {
    // Snapshot the condvars under the kernel lock, then wake outside it (matches the event-flag
    // breaker's collect-then-act ordering so we never hold the kernel lock across a thread wake).
    std::vector<CondvarPtr> targets;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto &[uid, c] : condvars)
            if (c && c->waiting_threads && !c->waiting_threads->empty())
                targets.push_back(c);
        for (auto &[uid, c] : lwcondvars)
            if (c && c->waiting_threads && !c->waiting_threads->empty())
                targets.push_back(c);
    }
    int woken = 0;
    std::string names;
    for (const CondvarPtr &condvar : targets) {
        const std::lock_guard<std::mutex> condvar_lock(condvar->mutex);
        int here = 0;
        while (!condvar->waiting_threads->empty()) {
            const auto data = *condvar->waiting_threads->begin();
            const auto t = data.thread;
            const std::lock_guard<std::mutex> tl(t->mutex);
            if (t->status == ThreadStatus::wait)
                t->update_status(ThreadStatus::run, ThreadStatus::wait);
            condvar->waiting_threads->pop();
            ++here;
        }
        if (here) {
            woken += here;
            if (names.size() < 200)
                names += fmt::format("{}#{}({}) ", condvar->uid == 0 ? "cond" : "cond", condvar->uid, here);
        }
    }
    if (woken) {
        static int logged = 0;
        static std::chrono::steady_clock::time_point last_log{};
        const auto now = std::chrono::steady_clock::now();
        if (logged < 3 || now - last_log >= std::chrono::seconds(60)) {
            ++logged;
            last_log = now;
            LOG_ERROR("HANG WATCHDOG: spurious-woke {} condvar waiter(s) to break a possible lost-signal stall: {}", woken, names);
        }
    }
    return woken;
}

int KernelState::try_break_frame_sync_deadlock(std::vector<SceUID> &already_nudged) {
    std::vector<std::pair<SceUID, SceUInt32>> nudges;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto &[uid, event] : eventflags) {
            if (std::find(already_nudged.begin(), already_nudged.end(), uid) != already_nudged.end())
                continue;
            const std::lock_guard<std::mutex> ev_lock(event->mutex);
            if (!event->waiting_threads || event->waiting_threads->size() == 0)
                continue;
            bool any_satisfiable = false;
            SceUInt32 need = 0;
            int best_prio = 0x7fffffff;
            for (auto it = event->waiting_threads->begin(); it != event->waiting_threads->end(); ++it) {
                const auto &w = *it;
                const bool cond = (w.wait & SCE_EVENT_WAITOR)
                    ? ((static_cast<SceUInt32>(event->flags) & static_cast<SceUInt32>(w.flags)) != 0)
                    : ((static_cast<SceUInt32>(event->flags) & static_cast<SceUInt32>(w.flags)) == static_cast<SceUInt32>(w.flags));
                if (cond) {
                    any_satisfiable = true;
                    break;
                }
                if (w.priority < best_prio) {
                    best_prio = w.priority;
                    need = static_cast<SceUInt32>(w.flags);
                }
            }
            if (!any_satisfiable && need != 0)
                nudges.emplace_back(uid, need);
        }
    }
    for (const auto &[uid, bits] : nudges) {
        LOG_WARN("DEADLOCK BREAKER: event flag {} has blocked waiter(s) with no satisfiable condition; setting bits {:#x} to break a frame-sync deadlock (once per flag per stall)", uid, bits);
        already_nudged.push_back(uid);
        eventflag_set(*this, "deadlock_breaker", 0, uid, bits);
    }
    return static_cast<int>(nudges.size());
}

SceInt32 eventflag_set(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID evfId, SceUInt32 bitPattern) {
    assert(evfId >= 0);

    // TODO Don't lock twice.
    const EventFlagPtr event = lock_and_find(evfId, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} set_flags: {:#b}"
                  " waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, bitPattern,
            event->waiting_threads->size());
    }

    uint32_t woken_count = 0;
    std::vector<PreemptTarget> woken;
    {
        const std::lock_guard<std::mutex> event_lock(event->mutex);
        event->flags |= bitPattern;
        uint32_t taken = 0;

        for (auto it = event->waiting_threads->begin(); it != event->waiting_threads->end();) {
            const auto waiting_thread_data = *it;
            const auto waiting_thread = waiting_thread_data.thread;
            const auto waiting_flags = waiting_thread_data.flags;

            bool condition;
            if (waiting_thread_data.wait & SCE_EVENT_WAITOR) {
                condition = event->flags & waiting_flags;
            } else {
                condition = (event->flags & waiting_flags) == waiting_flags;
            }

            if (condition) {
                taken |= static_cast<uint32_t>(event->flags) & waiting_flags;
                if (waiting_thread_data.outBits) {
                    *waiting_thread_data.outBits = event->flags;
                }

                if (waiting_thread_data.wait & SCE_EVENT_WAITCLEAR) {
                    event->flags = 0;
                }

                if (waiting_thread_data.wait & SCE_EVENT_WAITCLEAR_PAT) {
                    event->flags &= ~waiting_flags;
                }

                const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);

                waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);
                if (kernel.preempt_on_wake)
                    woken.push_back({ waiting_thread, waiting_thread->priority, waiting_thread->affinity_mask, nullptr, event->uid, waiting_thread->wait_seq });
                woken_count++;

                event->waiting_threads->erase(it++);
            } else {
                ++it;
            }
        }
        event->lost_bits &= ~bitPattern;
        if (thread_id > 0) {
            event->pending_bits |= bitPattern;
            event->pending_setter = thread_id;
        }
        event->pending_bits &= ~taken & static_cast<uint32_t>(event->flags);
        evf_record(evfId, thread_id, 0, bitPattern, event->flags, woken_count);
    }

    if (!woken.empty())
        preempt_after_wake(kernel, thread_id, woken);

    return 0;
}

SceInt32 eventflag_cancel(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id, SceUInt32 pattern, SceUInt32 *num_wait_threads) {
    assert(event_id >= 0);

    const EventFlagPtr event = lock_and_find(event_id, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, event->waiting_threads->size());
    }

    SceUInt32 nb_threads = 0;

    const std::lock_guard<std::mutex> event_lock(event->mutex);

    while (!event->waiting_threads->empty()) {
        const auto &waiting_thread_data = *event->waiting_threads->begin();
        const auto waiting_thread = waiting_thread_data.thread;

        const std::lock_guard<std::mutex> waiting_thread_lock(waiting_thread->mutex);

        *waiting_thread_data.was_canceled = true;
        if (waiting_thread_data.outBits)
            *waiting_thread_data.outBits = pattern;

        waiting_thread->update_status(ThreadStatus::run, ThreadStatus::wait);

        event->waiting_threads->erase(event->waiting_threads->begin());
        nb_threads++;
    }

    event->flags = pattern;
    event->pending_bits = 0;
    event->lost_bits = 0;

    if (num_wait_threads)
        *num_wait_threads = nb_threads;

    return SCE_KERNEL_OK;
}

int eventflag_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID event_id) {
    assert(event_id >= 0);

    const EventFlagPtr event = lock_and_find(event_id, kernel.eventflags, kernel.mutex);
    if (!event) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {} existing_flags: {:#b} waiting_threads: {}",
            export_name, event->uid, thread_id, event->name, event->attr, event->flags, event->waiting_threads->size());
    }

    {
        const std::lock_guard<std::mutex> event_lock(event->mutex);
        event->deleted = true;
        const std::string woken = wake_waiters(event->waiting_threads, SCE_KERNEL_ERROR_WAIT_DELETE, [](const WaitingThreadData &data) {
            if (data.outBits)
                *data.outBits = 0;
        });
        log_delete_wakes(export_name, "deleted event flag", *event, woken, SCE_KERNEL_ERROR_WAIT_DELETE);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.eventflags.erase(event_id);

    return SCE_KERNEL_OK;
}

// *************
// * Msg Pipe  *
// *************

SceUID msgpipe_create(KernelState &kernel, const char *export_name, const char *name, SceUID thread_id, SceUInt attr, SceSize bufSize) {
    if ((strlen(name) > 31) && ((attr & 0x80) == 0x80)) {
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);
    }
    if (attr & ~(SCE_KERNEL_MSG_PIPE_ATTR_TH_PRIO | SCE_KERNEL_MSG_PIPE_ATTR_TH_FIFO | SCE_KERNEL_EVENT_ATTR_AUTO_RESET | SCE_KERNEL_ATTR_NOTIFY_CB_WAKEUP_ONLY | SCE_KERNEL_ATTR_OPENABLE))
        return kernel_refuse(export_name, "message pipe attribute", SCE_KERNEL_ERROR_ILLEGAL_ATTR);
    if (bufSize == 0)
        return kernel_refuse(export_name, "message pipe of size 0", SCE_KERNEL_ERROR_ILLEGAL_SIZE);

    const SceUID uid = kernel.get_next_uid();

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, uid, thread_id, name, attr);
    }

    const MsgPipePtr msgpipe = std::make_shared<MsgPipe>(bufSize);

    msgpipe->attr = attr;
    msgpipe->uid = uid;
    strncpy(msgpipe->name, name, KERNELOBJECT_MAX_NAME_LENGTH);

    if (msgpipe->attr & SCE_KERNEL_ATTR_TH_PRIO) {
        msgpipe->receivers = std::make_unique<PriorityThreadDataQueue<WaitingThreadData>>();
    } else {
        msgpipe->receivers = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();
    }

    // TODO do senders respect priority?
    msgpipe->senders = std::make_unique<FIFOThreadDataQueue<WaitingThreadData>>();

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.msgpipes.emplace(uid, msgpipe);

    return uid;
}

SceUID msgpipe_find(KernelState &kernel, const char *export_name, const char *pName) {
    if (strlen(pName) > KERNELOBJECT_MAX_NAME_LENGTH)
        return RET_ERROR(SCE_KERNEL_ERROR_UID_NAME_TOO_LONG);

    if (LOG_SYNC_PRIMITIVES)
        LOG_DEBUG("{}: name: \"{}\"", export_name, pName);

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);

    const auto it = std::find_if(kernel.msgpipes.begin(), kernel.msgpipes.end(), [=](const auto &msg_pipe) {
        return strncmp(msg_pipe.second->name, pName, KERNELOBJECT_MAX_NAME_LENGTH) == 0;
    });

    if (it != kernel.msgpipes.end())
        return it->first;

    return RET_ERROR(SCE_KERNEL_ERROR_UID_CANNOT_FIND_BY_NAME);
}

SceSize msgpipe_recv(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgPipeId, SceUInt32 waitMode, void *pRecvBuf, SceSize recvSize, SceUInt32 *pTimeout) {
    assert(msgPipeId >= 0);

    const bool ASAP = !(waitMode & SCE_KERNEL_MSG_PIPE_MODE_FULL);

    const MsgPipePtr msgpipe = lock_and_find(msgPipeId, kernel.msgpipes, kernel.mutex);
    if (!msgpipe) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" pipe attr: {} wait_mode: {:#b} ({})"
                  " senders: {} receivers: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr, waitMode, ASAP ? "ASAP" : "FULL",
            msgpipe->senders->size(), msgpipe->receivers->size());
    }

    if (waitMode & ~(SCE_KERNEL_MSG_PIPE_MODE_FULL | SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT | SCE_KERNEL_MSG_PIPE_MODE_DONT_REMOVE))
        return static_cast<SceSize>(kernel_refuse(export_name, "message pipe wait mode", SCE_KERNEL_ERROR_ILLEGAL_MODE));
    if (recvSize > msgpipe->data_buffer.Capacity())
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_SIZE);

    const auto copyOut = [&] {
        if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_REMOVE) {
            return msgpipe->data_buffer.Peek(pRecvBuf, recvSize);
        } else {
            return msgpipe->data_buffer.Remove(pRecvBuf, recvSize);
        }
    };

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
    std::unique_lock msgpipe_lock(msgpipe->mutex);
    // check in case of delete happens while waiting (un)lock
    if (msgpipe->beingDeleted) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    const auto wake_up = [&](const ThreadStatePtr &target) {
        if (target == thread) {
            target->update_status(ThreadStatus::run); // our own mutex is already held
        } else {
            const std::lock_guard<std::mutex> target_lock(target->mutex);
            target->update_status(ThreadStatus::run);
        }
    };

    const auto wakeup_senders = [&] {
        if (!msgpipe->senders->empty()) {
            for (auto it = msgpipe->senders->begin(); it != msgpipe->senders->end(); ++it) {
                auto threadInfo = (*it);
                if (threadInfo.mp.request_size <= msgpipe->data_buffer.Free()) { // Found a thread we can service
                    wake_up(threadInfo.thread);

                    msgpipe->senders->erase(it); // Erase other thread's info - done here to avoid race
                    break; // Should we try to signal other threads, too?
                }
            }
        }
    };

    std::size_t availableSize = msgpipe->data_buffer.Used();
    const auto can_receive = [&] { return ASAP ? recvSize >= 1 && availableSize >= 1 : availableSize >= recvSize; };
    if (can_receive()) { // Copy out and return.
        SceSize copied_size = (SceSize)copyOut();
        wakeup_senders();
        return copied_size;
    } else if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT) {
        return SCE_KERNEL_ERROR_MSG_PIPE_EMPTY;
    } else { // sleep until we can insert
        WaitingThreadData wait_data;
        wait_data.thread = thread;
        wait_data.priority = thread->priority;
        wait_data.mp.request_size = (ASAP) ? 1 : recvSize; // If ASAP, we can read as low as 1 byte

        msgpipe->receivers->push(wait_data);

        std::unique_lock thread_lock(thread->mutex); // Lock thread - needed for condition variable
        thread->update_status(ThreadStatus::wait, ThreadStatus::run); // Mark ourselves as sleeping

        const auto finish = [&] {
            thread->update_status(ThreadStatus::run); // Wake up

            SceSize readSize = (SceSize)copyOut();
            // msgpipe->receivers->erase(wait_data); //we've already been erased by the sender
            wakeup_senders();
            return readSize;
        };

        if (!pTimeout) { // No timeout - loop forever until we can fill the buffer
            do {
                // FIXME sleep on SimpleEvent
                msgpipe_lock.unlock(); // Unlock message pipe object, else we'll deadlock
                thread->status_cond.wait(thread_lock, [&] {
                    return thread->status == ThreadStatus::run;
                });
                thread_lock.unlock();
                msgpipe_lock.lock(); // Lock message pipe again
                thread_lock.lock();
                if (msgpipe->beingDeleted)
                    return SCE_KERNEL_ERROR_WAIT_DELETE;
                availableSize = msgpipe->data_buffer.Used();
                if (!(can_receive())) {
                    if (thread->is_delete_requested()) {
                        auto it = msgpipe->receivers->find(thread);
                        if (it != msgpipe->receivers->end())
                            msgpipe->receivers->erase(it);
                        return 0;
                    }
                    if (msgpipe->receivers->find(thread) == msgpipe->receivers->end())
                        msgpipe->receivers->push(wait_data);
                    thread->update_status(ThreadStatus::wait, ThreadStatus::run);
                }
            } while (!(can_receive()));

            return finish();
        } else { // There's a timeout - wait until we can fill buffer or timeout
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(*pTimeout);
            const auto remaining_us = [&] {
                return std::max<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now()).count(), 0);
            };
            while (true) {
                msgpipe_lock.unlock(); // Unlock message pipe object, else we'll deadlock
                thread->wait_for_run_precise(thread_lock, remaining_us());

                thread_lock.unlock();
                msgpipe_lock.lock();
                thread_lock.lock();
                *pTimeout = static_cast<SceUInt32>(remaining_us());
                if (msgpipe->beingDeleted) {
                    thread->update_status(ThreadStatus::run);
                    return SCE_KERNEL_ERROR_WAIT_DELETE;
                }

                availableSize = msgpipe->data_buffer.Used();
                if (can_receive())
                    return finish();

                if (*pTimeout == 0 || thread->is_delete_requested()) {
                    auto it = msgpipe->receivers->find(thread);
                    if (it != msgpipe->receivers->end())
                        msgpipe->receivers->erase(it);
                    thread->update_status(ThreadStatus::run);
                    if (thread->is_delete_requested())
                        return 0;
                    return RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                }
                if (msgpipe->receivers->find(thread) == msgpipe->receivers->end())
                    msgpipe->receivers->push(wait_data);
                if (thread->status == ThreadStatus::run)
                    thread->update_status(ThreadStatus::wait);
            }
        }
    }
}

// FIXME this should be SendVector!
SceSize msgpipe_send(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgPipeId, SceUInt32 waitMode, const void *pSendBuf, SceSize sendSize, SceUInt32 *pTimeout) {
    assert(msgPipeId >= 0);

    const bool ASAP = !(waitMode & SCE_KERNEL_MSG_PIPE_MODE_FULL);

    const MsgPipePtr msgpipe = lock_and_find(msgPipeId, kernel.msgpipes, kernel.mutex);
    if (!msgpipe) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" pipe attr: {} wait_mode: {:#b}"
                  " senders: {} receivers: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr, waitMode,
            msgpipe->senders->size(), msgpipe->receivers->size());
    }

    if (waitMode & ~(SCE_KERNEL_MSG_PIPE_MODE_FULL | SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT | SCE_KERNEL_MSG_PIPE_MODE_DONT_REMOVE))
        return static_cast<SceSize>(kernel_refuse(export_name, "message pipe wait mode", SCE_KERNEL_ERROR_ILLEGAL_MODE));
    if (sendSize > msgpipe->data_buffer.Capacity())
        return RET_ERROR(SCE_KERNEL_ERROR_ILLEGAL_SIZE);

    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) // the thread is being torn down so fail its last import instead of crashing the process
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);

    const auto wake_up = [&](const ThreadStatePtr &target) {
        if (target == thread) {
            target->update_status(ThreadStatus::run); // our own mutex is already held
        } else {
            const std::lock_guard<std::mutex> target_lock(target->mutex);
            target->update_status(ThreadStatus::run);
        }
    };

    const auto wakeup_receivers = [&] { // TODO is this correct?
        if (!msgpipe->receivers->empty()) {
            for (auto it = msgpipe->receivers->begin(); it != msgpipe->receivers->end(); ++it) {
                if ((*it).mp.request_size <= msgpipe->data_buffer.Used()) { // Found a thread we can service
                    wake_up((*it).thread);

                    msgpipe->receivers->erase(it); // Erase other thread's info - done here to avoid race
                    break; // Should we try to signal other threads, too?
                }
            }
        }
    };
    std::unique_lock<std::mutex> msgpipe_lock(msgpipe->mutex);
    // check in case of delete happens while waiting (un)lock
    if (msgpipe->beingDeleted) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    std::size_t freeSize = msgpipe->data_buffer.Free();
    const auto can_send = [&] { return ASAP ? sendSize >= 1 && freeSize >= 1 : freeSize >= sendSize; };
    if (can_send()) {
        SceSize copied_size = (SceSize)msgpipe->data_buffer.Insert(pSendBuf, sendSize);

        wakeup_receivers();

        return copied_size;
    } else if (waitMode & SCE_KERNEL_MSG_PIPE_MODE_DONT_WAIT) {
        return SCE_KERNEL_ERROR_MSG_PIPE_FULL;
    } else { // Go to sleep until there's more space
        WaitingThreadData wait_data;
        wait_data.thread = thread;
        wait_data.priority = thread->priority;
        wait_data.mp.request_size = (ASAP) ? 1 : sendSize; // If ASAP, we can insert as low as 1 byte

        msgpipe->senders->push(wait_data);

        std::unique_lock thread_lock(thread->mutex); // Lock thread - needed for condition variable
        thread->update_status(ThreadStatus::wait, ThreadStatus::run); // Mark ourselves as sleeping

        const auto finish = [&] {
            thread->update_status(ThreadStatus::run); // Wake up

            SceSize insertedSize = (SceSize)msgpipe->data_buffer.Insert(pSendBuf, sendSize);
            // msgpipe->senders->erase(wait_data); //Don't erase ourselves - recv will do it
            wakeup_receivers();
            return (int)insertedSize;
        };

        if (!pTimeout) { // No timeout - loop forever until we can fill the buffer
            do {
                // FIXME sleep on SimpleEvent
                msgpipe_lock.unlock(); // Unlock message pipe object, else we'll deadlock
                thread->status_cond.wait(thread_lock, [&] {
                    return thread->status == ThreadStatus::run;
                });
                thread_lock.unlock();
                msgpipe_lock.lock(); // Lock message pipe before read from data_buffer
                thread_lock.lock();
                if (msgpipe->beingDeleted)
                    return SCE_KERNEL_ERROR_WAIT_DELETE;
                freeSize = msgpipe->data_buffer.Free();
                if (!(can_send())) {
                    if (thread->is_delete_requested()) {
                        auto it = msgpipe->senders->find(thread);
                        if (it != msgpipe->senders->end())
                            msgpipe->senders->erase(it);
                        return 0;
                    }
                    if (msgpipe->senders->find(thread) == msgpipe->senders->end())
                        msgpipe->senders->push(wait_data);
                    thread->update_status(ThreadStatus::wait, ThreadStatus::run);
                }
            } while (!(can_send()));

            // Message pipe is still locked here, so we can read from data_buffer in finish()
            return finish();
        } else { // There's a timeout - wait until we can fill buffer or timeout
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(*pTimeout);
            const auto remaining_us = [&] {
                return std::max<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now()).count(), 0);
            };
            while (true) {
                msgpipe_lock.unlock(); // Unlock message pipe object, else we'll deadlock
                thread->wait_for_run_precise(thread_lock, remaining_us());

                thread_lock.unlock();
                msgpipe_lock.lock();
                thread_lock.lock();
                *pTimeout = static_cast<SceUInt32>(remaining_us());
                if (msgpipe->beingDeleted) {
                    thread->update_status(ThreadStatus::run);
                    return SCE_KERNEL_ERROR_WAIT_DELETE;
                }

                freeSize = msgpipe->data_buffer.Free();
                if (can_send())
                    return finish();

                if (*pTimeout == 0 || thread->is_delete_requested()) {
                    auto it = msgpipe->senders->find(thread);
                    if (it != msgpipe->senders->end())
                        msgpipe->senders->erase(it);
                    thread->update_status(ThreadStatus::run);
                    if (thread->is_delete_requested())
                        return 0;
                    return RET_ERROR(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                }
                if (msgpipe->senders->find(thread) == msgpipe->senders->end())
                    msgpipe->senders->push(wait_data);
                if (thread->status == ThreadStatus::run)
                    thread->update_status(ThreadStatus::wait);
            }
        }
    }
}

SceInt32 msgpipe_delete(KernelState &kernel, const char *export_name, SceUID thread_id, SceUID msgpipe_id) {
    assert(msgpipe_id >= 0);

    const MsgPipePtr msgpipe = lock_and_find(msgpipe_id, kernel.msgpipes, kernel.mutex);
    if (!msgpipe) {
        return RET_ERROR(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
    }

    if (LOG_SYNC_PRIMITIVES) {
        LOG_DEBUG("{}: uid: {} thread_id: {} name: \"{}\" attr: {}",
            export_name, msgpipe->uid, thread_id, msgpipe->name, msgpipe->attr);
    }

    std::vector<ThreadStatePtr> waiters;
    {
        const std::lock_guard<std::mutex> event_lock(msgpipe->mutex);
        msgpipe->beingDeleted = true;
        std::atomic_thread_fence(std::memory_order_release);
        for (const auto &it : *msgpipe->senders)
            waiters.push_back(it.thread);
        for (const auto &it : *msgpipe->receivers)
            waiters.push_back(it.thread);
    }
    for (const ThreadStatePtr &waiter : waiters) {
        const std::lock_guard<std::mutex> waiter_lock(waiter->mutex);
        if (waiter->status == ThreadStatus::wait)
            waiter->update_status(ThreadStatus::run);
    }

    const std::lock_guard<std::mutex> kernel_lock(kernel.mutex);
    kernel.msgpipes.erase(msgpipe->uid);

    return SCE_KERNEL_OK;
}
