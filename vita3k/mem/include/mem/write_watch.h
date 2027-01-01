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

#pragma once

#include <mem/util.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

struct MemState;
enum struct MemPerm;

// Tells whether guest memory was written since a given moment without reading it.
// A watched page is read-only until the first write to it, and every page keeps the moment it was last opened.
// Only used without a page table, where every change of a guest page's protection is announced here.
class WriteWatch {
public:
    ~WriteWatch() {
        stop();
    }

    void start(const MemState &state);
    void stop();
    // opens every page and watches no more
    void give_up();
    bool active() const {
        return watching.load(std::memory_order_relaxed);
    }
    bool started() const {
        return static_cast<bool>(pages);
    }

    // returns the moment to give to unwritten_since, 0 if the range cannot be watched (called by watch_guest_writes)
    uint64_t watch(Address addr, uint32_t size);
    bool unwritten_since(uint64_t moment, Address addr, uint32_t size) const;

    // true if a watched page caused the fault, the access can then be repeated
    bool open_after_fault(const void *host) noexcept;
    void forget(Address addr, uint64_t size);
    // the protection of the range changes while the returned lock is held
    [[nodiscard]] std::unique_lock<std::mutex> before_protection(Address addr, uint64_t size, MemPerm perm);
    // the change announced to before_protection failed, its lock is still held
    void protection_failed(Address addr, uint64_t size);

    bool begin_kernel_write(const void *host, size_t size);
    void end_kernel_write(const void *host, size_t size);

private:
    struct FreePages {
        void operator()(void *memory) const {
            std::free(memory);
        }
    };

    const MemState *owner = nullptr;
    uint8_t *base = nullptr;
    uint32_t page_size = 0;
    uint64_t page_count = 0;
    std::atomic<bool> watching{ false };

    // never held while guest memory is accessed
    std::mutex mutex;
    // (moment of the last opening << 2) | HELD | WATCHED
    std::unique_ptr<std::atomic<uint64_t>[], FreePages> pages;
    uint64_t clock = 1;
    // stretches of watched pages
    int64_t runs = 0;
    std::vector<std::pair<uint64_t, uint64_t>> kernel_writes;

    std::pair<uint64_t, uint64_t> page_range(Address addr, uint64_t size) const;
    void set_watched(uint64_t page, bool watched);
    void mark_open(Address addr, uint64_t size);
    bool open_pages(uint64_t first, uint64_t end, bool held_too);
    void open_everything();
};

// Around a system call that writes into guest memory: the kernel fails on a read-only page instead of raising a fault.
class GuestKernelWrite {
public:
    GuestKernelWrite(const void *host, size_t size);
    ~GuestKernelWrite();
    GuestKernelWrite(const GuestKernelWrite &) = delete;
    GuestKernelWrite &operator=(const GuestKernelWrite &) = delete;

private:
    WriteWatch *watch = nullptr;
    const void *host;
    size_t size;
};

// Puts the watch in front of the fault handler installed last (the translator would turn a store that hits a watched page into a slow call for good)
void look_at_faults_first();
