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

#include <mem/write_watch.h>

#include <mem/functions.h>
#include <mem/state.h>

#include <util/log.h>

#include <algorithm>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <cerrno>
#include <csignal>
#include <sys/mman.h>
#endif

// a write to the page raises a fault
static constexpr uint64_t WATCHED = 1;
// protect_tree decides about the page's protection
static constexpr uint64_t HELD = 2;
static constexpr uint32_t MOMENT_SHIFT = 2;

// opened together (a texture being replaced would raise a fault for each page otherwise)
static constexpr uint32_t OPENED_TOGETHER = KiB(64);
// each stretch can add two mappings to the process and Linux allows 65530
static constexpr int64_t MAX_RUNS = 8192;

static std::atomic<WriteWatch *> active_watch{ nullptr };

static bool set_writable(uint8_t *start, const uint64_t size, const bool writable) {
#ifdef _WIN32
    DWORD old_protect = 0;
    return VirtualProtect(start, size, writable ? PAGE_READWRITE : PAGE_READONLY, &old_protect) != 0;
#else
    return mprotect(start, size, writable ? (PROT_READ | PROT_WRITE) : PROT_READ) == 0;
#endif
}

void WriteWatch::start(const MemState &state) {
#ifndef __APPLE__
    owner = &state;
    base = state.memory.get();
    page_size = state.host_page_size;
    page_count = GiB(4) / page_size;
    // the parts never used cost no memory
    pages.reset(static_cast<std::atomic<uint64_t> *>(std::calloc(page_count, sizeof(std::atomic<uint64_t>))));
    if (!pages)
        return;
    clock = 1;
    runs = 0;
    watching = true;
    active_watch.store(this, std::memory_order_release);
#endif
}

void WriteWatch::stop() {
    WriteWatch *running = this;
    active_watch.compare_exchange_strong(running, nullptr);
    const std::lock_guard<std::mutex> lock(mutex);
    watching = false;
    pages.reset();
    kernel_writes.clear();
}

std::pair<uint64_t, uint64_t> WriteWatch::page_range(const Address addr, const uint64_t size) const {
    return { addr / page_size, std::min((addr + size + page_size - 1) / page_size, page_count) };
}

void WriteWatch::set_watched(const uint64_t page, const bool watched) {
    const uint64_t entry = pages[page].load(std::memory_order_relaxed);
    const int neighbours = (page > 0 && (pages[page - 1].load(std::memory_order_relaxed) & WATCHED) ? 1 : 0)
        + (page + 1 < page_count && (pages[page + 1].load(std::memory_order_relaxed) & WATCHED) ? 1 : 0);
    runs += watched ? 1 - neighbours : neighbours - 1;
    pages[page].store(watched ? entry | WATCHED : (clock << MOMENT_SHIFT) | (entry & HELD), std::memory_order_release);
}

// the entries say that a page is open before a write can get through
bool WriteWatch::open_pages(const uint64_t first, const uint64_t end, const bool held_too) {
    const uint64_t now = clock + 1;
    for (uint64_t page = first; page < end;) {
        const uint64_t state = pages[page].load(std::memory_order_relaxed) & (WATCHED | HELD);
        if (state == (WATCHED | HELD) && held_too) {
            clock = now;
            set_watched(page, false);
        }
        if (state != WATCHED) {
            page++;
            continue;
        }
        clock = now;
        uint64_t run_end = page;
        while (run_end < end && (pages[run_end].load(std::memory_order_relaxed) & (WATCHED | HELD)) == WATCHED)
            set_watched(run_end++, false);
        uint8_t *const start = base + page * page_size;
        const uint64_t bytes = (run_end - page) * page_size;
        if (!set_writable(start, bytes, true)) {
            open_everything();
            return set_writable(start, bytes, true);
        }
        page = run_end;
    }
    return true;
}

void WriteWatch::open_everything() {
    watching = false;
    clock++;
    for (uint64_t page = 0; page < page_count;) {
        const uint64_t entry = pages[page].load(std::memory_order_relaxed);
        if (!(entry & WATCHED)) {
            page++;
            continue;
        }
        uint64_t run_end = page;
        while (run_end < page_count && (pages[run_end].load(std::memory_order_relaxed) & (WATCHED | HELD)) == (entry & (WATCHED | HELD)))
            set_watched(run_end++, false);
        if (!(entry & HELD))
            set_writable(base + page * page_size, (run_end - page) * page_size, true);
        page = run_end;
    }
}

void WriteWatch::give_up() {
    const std::lock_guard<std::mutex> lock(mutex);
    if (pages && watching)
        open_everything();
}

uint64_t WriteWatch::watch(const Address addr, const uint32_t size) {
    if (size == 0)
        return 0;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!active())
        return 0;
    if (runs >= MAX_RUNS)
        return 0;
    const auto [first, end] = page_range(addr, size);
    for (const auto &[from, to] : kernel_writes) {
        if (from < end && first < to)
            return 0;
    }
    for (uint64_t page = first; page < end;) {
        const uint64_t state = pages[page].load(std::memory_order_relaxed) & (WATCHED | HELD);
        if (state != 0) {
            if (state == HELD)
                set_watched(page, true);
            page++;
            continue;
        }
        uint64_t run_end = page;
        while (run_end < end && (pages[run_end].load(std::memory_order_relaxed) & (WATCHED | HELD)) == 0)
            set_watched(run_end++, true);
        if (!set_writable(base + page * page_size, (run_end - page) * page_size, false)) {
            open_pages(page, run_end, false);
            return 0;
        }
        page = run_end;
    }
    return clock;
}

bool WriteWatch::unwritten_since(const uint64_t moment, const Address addr, const uint32_t size) const {
    if (!pages)
        return false;
    const auto [first, end] = page_range(addr, size);
    for (uint64_t page = first; page < end; page++) {
        const uint64_t entry = pages[page].load(std::memory_order_acquire);
        if (!(entry & WATCHED) || (entry >> MOMENT_SHIFT) > moment)
            return false;
    }
    return true;
}

bool WriteWatch::open_after_fault(const void *host) noexcept {
    const uint8_t *const fault = static_cast<const uint8_t *>(host);
    if (!pages || fault < base || fault >= base + GiB(4))
        return false;
    const Address addr = static_cast<Address>(fault - base);
    const uint64_t page = addr / page_size;
    const auto is_ours = [&] {
        const uint64_t entry = pages[page].load(std::memory_order_acquire);
        return entry != 0 && !(entry & HELD);
    };
    if (!is_ours())
        return false;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!is_ours())
        return false;
    if (pages[page].load(std::memory_order_relaxed) & WATCHED) {
        const uint64_t together = std::max<uint64_t>(OPENED_TOGETHER / page_size, 1);
        const uint64_t first = page / together * together;
        return open_pages(first, first + together, false);
    }
    // another thread has opened the page since
    return is_valid_addr(*owner, addr) && set_writable(base + page * page_size, page_size, true);
}

void WriteWatch::forget(const Address addr, const uint64_t size) {
    if (!pages)
        return;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto [first, end] = page_range(addr, size);
    open_pages(first, end, true);
}

std::unique_lock<std::mutex> WriteWatch::before_protection(const Address addr, const uint64_t size, const MemPerm perm) {
    if (!pages)
        return {};
    std::unique_lock<std::mutex> lock(mutex);
    if (perm == MemPerm::None || perm == MemPerm::ReadOnly) {
        // protect_tree wants to know of the next read, so nobody may skip it
        if (perm == MemPerm::None)
            mark_open(addr, size);
        const auto [first, end] = page_range(addr, size);
        for (uint64_t page = first; page < end; page++)
            pages[page].store(pages[page].load(std::memory_order_relaxed) | HELD, std::memory_order_release);
    } else {
        mark_open(addr, size);
    }
    return lock;
}

void WriteWatch::protection_failed(const Address addr, const uint64_t size) {
    if (pages)
        mark_open(addr, size);
}

void WriteWatch::mark_open(const Address addr, const uint64_t size) {
    const auto [first, end] = page_range(addr, size);
    const uint64_t now = clock + 1;
    for (uint64_t page = first; page < end; page++) {
        if (pages[page].load(std::memory_order_relaxed) & WATCHED) {
            clock = now;
            set_watched(page, false);
        }
        pages[page].store(pages[page].load(std::memory_order_relaxed) & ~HELD, std::memory_order_release);
    }
}

bool WriteWatch::begin_kernel_write(const void *host, const size_t size) {
    const uint8_t *const start = static_cast<const uint8_t *>(host);
    if (size == 0 || start < base || start >= base + GiB(4))
        return false;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!pages)
        return false;
    const auto range = page_range(static_cast<Address>(start - base), size);
    kernel_writes.push_back(range);
    open_pages(range.first, range.second, false);
    return true;
}

void WriteWatch::end_kernel_write(const void *host, const size_t size) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (!pages)
        return;
    const auto range = page_range(static_cast<Address>(static_cast<const uint8_t *>(host) - base), size);
    const auto found = std::find(kernel_writes.begin(), kernel_writes.end(), range);
    if (found != kernel_writes.end())
        kernel_writes.erase(found);
}

GuestKernelWrite::GuestKernelWrite(const void *host, const size_t size)
    : host(host)
    , size(size) {
    WriteWatch *const running = active_watch.load(std::memory_order_acquire);
    if (running && running->begin_kernel_write(host, size))
        watch = running;
}

GuestKernelWrite::~GuestKernelWrite() {
    if (watch)
        watch->end_kernel_write(host, size);
}

#if defined(_WIN32) || defined(__APPLE__)

// the vectored handler already comes before the translator's
void look_at_faults_first() {}

#else

static struct sigaction next_action;

static void first_look(const int sig, siginfo_t *info, void *context) {
    const int saved_errno = errno;
    WriteWatch *const running = active_watch.load(std::memory_order_acquire);
    const bool opened = running && running->open_after_fault(info->si_addr);
    errno = saved_errno;
    if (opened)
        return;
    if (next_action.sa_flags & SA_SIGINFO)
        next_action.sa_sigaction(sig, info, context);
    else if (next_action.sa_handler == SIG_DFL || next_action.sa_handler == SIG_IGN)
        signal(sig, SIG_DFL);
    else
        next_action.sa_handler(sig);
}

void look_at_faults_first() {
    static std::mutex installing;
    const std::lock_guard<std::mutex> lock(installing);
    struct sigaction current;
    if (sigaction(SIGSEGV, nullptr, &current) == -1 || ((current.sa_flags & SA_SIGINFO) && current.sa_sigaction == first_look))
        return;
    next_action = current;
    struct sigaction action = current;
    action.sa_flags |= SA_SIGINFO;
    action.sa_sigaction = first_look;
    if (sigaction(SIGSEGV, &action, nullptr) == -1)
        LOG_ERROR("Could not look at faults before the translator, its stores into watched memory will get slow");
}

#endif
