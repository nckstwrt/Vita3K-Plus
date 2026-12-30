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

#include <mem/functions.h>
#include <mem/state.h>

#include <util/align.h>
#include <util/log.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <vector>

static thread_local bool g_refused_guest_access = false;
static std::atomic<bool> g_emulate_refused_jit_access{ false };

#include <cassert>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <utility>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <csignal>
#include <dlfcn.h>
#include <setjmp.h>
#include <sys/mman.h>
#include <unistd.h>
#include <unwind.h>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#include <cstdio>
#endif

constexpr uint32_t STANDARD_PAGE_SIZE = KiB(4);
constexpr size_t TOTAL_MEM_SIZE = GiB(4);
constexpr bool LOG_PROTECT = false;
constexpr bool PAGE_NAME_TRACKING = true;

// TODO: support multiple handlers
static AccessViolationHandler access_violation_handler;
static void register_access_violation_handler(const AccessViolationHandler &handler);

static thread_local void *t_fault_host_context = nullptr;
static void fault_host_registers(std::vector<std::pair<const char *, uint64_t>> &out);
static bool fault_read_guest(const MemState &state, Address addr, void *dst, uint32_t size);

static Address alloc_inner(MemState &state, uint32_t start_page, uint32_t page_count, const char *name, const bool force);
static void delete_memory(uint8_t *memory);

#ifdef _WIN32
static std::string get_error_msg() {
    return std::system_category().message(GetLastError());
}
#else
static std::string get_error_msg() {
    return strerror(errno);
}
#endif

bool init(MemState &state, const bool use_page_table, const bool use_write_watch) {
#ifdef _WIN32
    SYSTEM_INFO system_info = {};
    GetSystemInfo(&system_info);
    state.host_page_size = system_info.dwPageSize;
#else
    state.host_page_size = static_cast<int>(sysconf(_SC_PAGESIZE));
#endif

    assert(state.host_page_size >= 4096); // Limit imposed by Unicorn.

    void *preferred_address = reinterpret_cast<void *>(1ULL << 34);

#ifdef _WIN32
    state.memory = Memory(static_cast<uint8_t *>(VirtualAlloc(preferred_address, TOTAL_MEM_SIZE, MEM_RESERVE, PAGE_NOACCESS)), delete_memory);
    if (!state.memory) {
        // fallback
        state.memory = Memory(static_cast<uint8_t *>(VirtualAlloc(nullptr, TOTAL_MEM_SIZE, MEM_RESERVE, PAGE_NOACCESS)), delete_memory);

        if (!state.memory) {
            LOG_CRITICAL("VirtualAlloc failed: {}", get_error_msg());
            return false;
        }
    }
#else
    // http://man7.org/linux/man-pages/man2/mmap.2.html
    const int prot = PROT_NONE;
    const int flags = MAP_PRIVATE | MAP_ANONYMOUS;
    const int fd = 0;
    const off_t offset = 0;
    // preferred_address is only a hint for mmap, if it can't use it, the kernel will choose itself the address
    state.memory = Memory(static_cast<uint8_t *>(mmap(preferred_address, TOTAL_MEM_SIZE, prot, flags, fd, offset)), delete_memory);
    if (state.memory.get() == MAP_FAILED) {
        LOG_CRITICAL("mmap failed {}", get_error_msg());
        return false;
    }
#endif

    const size_t table_length = TOTAL_MEM_SIZE / STANDARD_PAGE_SIZE;
    state.alloc_table = AllocPageTable(new AllocMemPage[table_length]);
    memset(state.alloc_table.get(), 0, sizeof(AllocMemPage) * table_length);

    state.allocator.set_maximum(table_length);

    const auto handler = [&state](uint8_t *addr, bool write) noexcept {
        return handle_access_violation(state, addr, write);
    };
    register_access_violation_handler(handler);

    const Address null_address = alloc_inner(state, 0, state.host_page_size / STANDARD_PAGE_SIZE, "null", true);
    assert(null_address == 0);
#ifdef _WIN32
    DWORD old_protect = 0;
    const BOOL ret = VirtualProtect(state.memory.get(), state.host_page_size, PAGE_NOACCESS, &old_protect);
    LOG_CRITICAL_IF(!ret, "VirtualAlloc failed: {}", get_error_msg());
#else
    const int ret = mprotect(state.memory.get(), state.host_page_size, PROT_NONE);
    LOG_CRITICAL_IF(ret == -1, "mprotect failed: {}", get_error_msg());
#endif

    state.use_page_table = use_page_table;
    g_emulate_refused_jit_access.store(use_page_table, std::memory_order_relaxed);
    if (use_page_table) {
        state.page_table = PageTable(new PagePtr[TOTAL_MEM_SIZE / KiB(4)]);
        // we use an absolute offset (it is faster), so each entry is the same
        std::fill_n(state.page_table.get(), TOTAL_MEM_SIZE / KiB(4), state.memory.get());
    } else if (use_write_watch) {
        state.write_watch.start(state);
    }

    return true;
}

static void delete_memory(uint8_t *memory) {
    if (memory != nullptr) {
#ifdef _WIN32
        const BOOL ret = VirtualFree(memory, 0, MEM_RELEASE);
        assert(ret);
#else
        munmap(memory, TOTAL_MEM_SIZE);
#endif
    }
}

bool is_valid_addr(const MemState &state, Address addr) {
    const uint32_t page_num = addr / STANDARD_PAGE_SIZE;
    return addr && state.allocator.free_slot_count(page_num, page_num + 1) == 0;
}

// re-check under the allocator's writer lock
bool is_valid_addr_synced(MemState &state, Address addr) {
    if (is_valid_addr(state, addr))
        return true;
    const std::lock_guard<std::mutex> lock(state.generation_mutex);
    return is_valid_addr(state, addr);
}

bool is_valid_addr_range(const MemState &state, Address start, Address end) {
    if (end < start)
        return false;
    const uint32_t start_page = start / STANDARD_PAGE_SIZE;
    const uint32_t end_page = static_cast<uint32_t>((static_cast<uint64_t>(end) + STANDARD_PAGE_SIZE - 1) / STANDARD_PAGE_SIZE);
    return state.allocator.free_slot_count(start_page, end_page) == 0;
}

static inline uint8_t *debug_host_ptr(const MemState &state, Address addr) {
    return state.use_page_table ? (state.page_table[addr / 4096u] + addr) : (&state.memory[addr]);
}

static void debug_copy_by_page(const MemState &state, Address addr, uint8_t *dst, const uint8_t *src, uint32_t size, bool to_guest) {
    uint32_t done = 0;
    while (done < size) {
        const Address cur = addr + done;
        const uint32_t in_page = 4096u - (cur & 4095u);
        const uint32_t chunk = std::min(in_page, size - done);
        uint8_t *host = debug_host_ptr(state, cur);
        if (to_guest)
            memcpy(host, src + done, chunk);
        else
            memcpy(dst + done, host, chunk);
        done += chunk;
    }
}

bool debug_safe_copy_guest(const MemState &state, Address addr, void *dst, uint32_t size) {
    if (!addr || addr + size < addr)
        return false;
    if (!is_valid_addr_range(state, addr, addr + size))
        return false;
#ifdef _WIN32
    __try {
        debug_copy_by_page(state, addr, static_cast<uint8_t *>(dst), nullptr, size, false);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    debug_copy_by_page(state, addr, static_cast<uint8_t *>(dst), nullptr, size, false);
    return true;
#endif
}

bool debug_safe_write_guest(MemState &state, Address addr, const void *src, uint32_t size) {
    if (!addr || addr + size < addr)
        return false;
    if (!is_valid_addr_range(state, addr, addr + size))
        return false;
#ifdef _WIN32
    __try {
        debug_copy_by_page(state, addr, nullptr, static_cast<const uint8_t *>(src), size, true);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
#else
    debug_copy_by_page(state, addr, nullptr, static_cast<const uint8_t *>(src), size, true);
    return true;
#endif
}

static void zero_shared_host_pages(MemState &state, Address addr, uint32_t size) {
    if (state.host_page_size <= STANDARD_PAGE_SIZE)
        return;
    const uint32_t guests_per_host = state.host_page_size / STANDARD_PAGE_SIZE;
    const uint64_t end = static_cast<uint64_t>(addr) + size;
    for (uint64_t host_page = align_down(addr, state.host_page_size); host_page < end; host_page += state.host_page_size) {
        const uint64_t first = std::max<uint64_t>(host_page, addr);
        const uint64_t last = std::min<uint64_t>(host_page + state.host_page_size, end);
        const uint32_t first_guest = static_cast<uint32_t>(host_page / STANDARD_PAGE_SIZE);
        const uint32_t used = guests_per_host - state.allocator.free_slot_count(first_guest, first_guest + guests_per_host);
        if (used > (last - first) / STANDARD_PAGE_SIZE)
            std::memset(&state.memory[first], 0, last - first);
    }
}

static Address alloc_inner(MemState &state, uint32_t start_page, uint32_t page_count, const char *name, const bool force) {
    int page_num;
    if (force) {
        if (state.allocator.allocate_at(start_page, page_count) < 0) {
            return 0;
        }
        page_num = start_page;
    } else {
        page_num = state.allocator.allocate_from(start_page, page_count, false);
        if (page_num < 0)
            return 0;
    }

    const uint32_t size = page_count * STANDARD_PAGE_SIZE;
    const Address addr = page_num * STANDARD_PAGE_SIZE;

    const Address commit_start = align_down(addr, state.host_page_size);
    const Address commit_end = align(addr + size, state.host_page_size);
    const uint32_t commit_size = commit_end - commit_start;
    uint8_t *const commit_ptr = &state.memory[commit_start];

    // Make memory chunk available to access
    {
        const auto watch_lock = state.write_watch.before_protection(commit_start, commit_size, MemPerm::ReadWrite);
#ifdef _WIN32
        const void *const ret = VirtualAlloc(commit_ptr, commit_size, MEM_COMMIT, PAGE_READWRITE);
        LOG_CRITICAL_IF(!ret, "VirtualAlloc failed: {}", get_error_msg());
#else
        const int ret = mprotect(commit_ptr, commit_size, PROT_READ | PROT_WRITE);
        LOG_CRITICAL_IF(ret == -1, "mprotect failed: {}", get_error_msg());
#endif
    }
    zero_shared_host_pages(state, addr, size);

    AllocMemPage &page = state.alloc_table[page_num];
    assert(!page.allocated);
    page.allocated = 1;
    page.size = page_count;

    if (PAGE_NAME_TRACKING) {
        state.page_name_map.emplace(page_num, name);
    }

    return addr;
}

static void decommit_free_host_pages(MemState &state, Address region_start, Address region_end) {
    if (!state.preserve_freed_pages) {
        Address host_page = align_down(region_start, state.host_page_size);
        Address batch_start = 0;
        uint32_t batch_size = 0;

        while (host_page < region_end) {
            Address host_page_end = host_page + state.host_page_size;
            uint32_t first_guest = host_page / STANDARD_PAGE_SIZE;
            uint32_t last_guest = host_page_end / STANDARD_PAGE_SIZE;

            if (state.allocator.free_slot_count(first_guest, last_guest) == (last_guest - first_guest)) {
                if (batch_size == 0)
                    batch_start = host_page;
                batch_size += state.host_page_size;
            } else if (batch_size > 0) {
                uint8_t *memory = &state.memory[batch_start];
#ifdef _WIN32
                const BOOL ret = VirtualFree(memory, batch_size, MEM_DECOMMIT);
                LOG_CRITICAL_IF(!ret, "VirtualFree failed: {}", get_error_msg());
#else
                int ret = mprotect(memory, batch_size, PROT_NONE);
                LOG_CRITICAL_IF(ret == -1, "mprotect failed: {}", get_error_msg());
                ret = madvise(memory, batch_size, MADV_DONTNEED);
                LOG_CRITICAL_IF(ret == -1, "madvise failed: {}", get_error_msg());
#endif
                batch_size = 0;
            }
            host_page = host_page_end;
        }

        if (batch_size > 0) {
            uint8_t *memory = &state.memory[batch_start];
#ifdef _WIN32
            const BOOL ret = VirtualFree(memory, batch_size, MEM_DECOMMIT);
            LOG_CRITICAL_IF(!ret, "VirtualFree failed: {}", get_error_msg());
#else
            int ret = mprotect(memory, batch_size, PROT_NONE);
            LOG_CRITICAL_IF(ret == -1, "mprotect failed: {}", get_error_msg());
            ret = madvise(memory, batch_size, MADV_DONTNEED);
            LOG_CRITICAL_IF(ret == -1, "madvise failed: {}", get_error_msg());
#endif
        }
    }
}

Address alloc_aligned(MemState &state, uint32_t size, const char *name, unsigned int alignment, Address start_addr) {
    if (alignment == 0)
        return alloc(state, size, name, start_addr);

    if (alignment > (1u << 31))
        return 0;
    alignment = std::bit_ceil(alignment);

    const uint64_t requested_pages = (static_cast<uint64_t>(size) + STANDARD_PAGE_SIZE - 1) / STANDARD_PAGE_SIZE;
    const uint64_t alignment_pages = std::max<uint64_t>(1, (static_cast<uint64_t>(alignment) + STANDARD_PAGE_SIZE - 1) / STANDARD_PAGE_SIZE);
    if (requested_pages == 0 || requested_pages + alignment_pages - 1 > UINT32_MAX)
        return 0;

    const std::lock_guard<std::mutex> lock(state.generation_mutex);
    // just enough pages that the aligned start still has the requested size after it
    const uint32_t page_count = static_cast<uint32_t>(requested_pages + alignment_pages - 1);
    const Address addr = alloc_inner(state, start_addr / STANDARD_PAGE_SIZE, page_count, name, false);
    if (!addr)
        return 0;

    const Address align_addr = align(addr, alignment);
    const uint32_t page_num = addr / STANDARD_PAGE_SIZE;
    const uint32_t align_page_num = align_addr / STANDARD_PAGE_SIZE;
    const uint32_t remnant_front = align_page_num - page_num;
    const uint32_t remnant_back = page_count - remnant_front - static_cast<uint32_t>(requested_pages);

    if (remnant_front) {
        state.allocator.free(page_num, remnant_front);
        state.alloc_table[page_num].allocated = 0;
        if (PAGE_NAME_TRACKING) {
            state.page_name_map.erase(page_num);
            state.page_name_map.emplace(align_page_num, name);
        }
    }
    if (remnant_back)
        state.allocator.free(align_page_num + static_cast<uint32_t>(requested_pages), remnant_back);

    AllocMemPage &align_page = state.alloc_table[align_page_num];
    align_page.allocated = 1;
    align_page.size = static_cast<uint32_t>(requested_pages);

    // alloc_inner committed the remnants along with the block
    decommit_free_host_pages(state, addr, align_addr);
    decommit_free_host_pages(state, align_addr + static_cast<Address>(requested_pages * STANDARD_PAGE_SIZE), addr + page_count * STANDARD_PAGE_SIZE);

    return align_addr;
}

static void align_to_page(MemState &state, Address &addr, Address &size) {
    const Address end = align(addr + size, STANDARD_PAGE_SIZE);
    addr = align_down(addr, STANDARD_PAGE_SIZE);
    size = end - addr;
}

static bool apply_host_protect(uint8_t *target, size_t size, const MemPerm perm, size_t host_page_size) {
    uint8_t *aligned_start = reinterpret_cast<uint8_t *>(
        align_down(reinterpret_cast<uintptr_t>(target), host_page_size));
    uint8_t *aligned_end = reinterpret_cast<uint8_t *>(align(reinterpret_cast<uintptr_t>(target + size), host_page_size));
    size_t aligned_size = aligned_end - aligned_start;

#ifdef _WIN32
    DWORD old_protect = 0;
    const BOOL ret = VirtualProtect(aligned_start, aligned_size, (perm == MemPerm::None) ? PAGE_NOACCESS : ((perm == MemPerm::ReadOnly) ? PAGE_READONLY : PAGE_READWRITE), &old_protect);
    LOG_CRITICAL_IF(!ret, "VirtualAlloc failed: {}", get_error_msg());
    return ret != 0;
#else
    const int ret = mprotect(aligned_start, aligned_size, (perm == MemPerm::None) ? PROT_NONE : ((perm == MemPerm::ReadOnly) ? PROT_READ : (PROT_READ | PROT_WRITE)));
    LOG_CRITICAL_IF(ret == -1, "mprotect failed: {}", get_error_msg());
    return ret == 0;
#endif
}

static void release_external_shadow_pages(uint8_t *target, size_t size, size_t host_page_size) {
    constexpr bool release_shadow_pages_when_mapped = true;
    if (!release_shadow_pages_when_mapped)
        return;
#ifndef _WIN32
    // Windows deliberately excluded here
    uint8_t *inner_start = reinterpret_cast<uint8_t *>(align(reinterpret_cast<uintptr_t>(target), host_page_size));
    uint8_t *inner_end = reinterpret_cast<uint8_t *>(align_down(reinterpret_cast<uintptr_t>(target + size), host_page_size));
    if (inner_end <= inner_start)
        return;

    const size_t inner_size = static_cast<size_t>(inner_end - inner_start);
    if (madvise(inner_start, inner_size, MADV_DONTNEED) == -1) {
        LOG_WARN_ONCE("madvise(MADV_DONTNEED) failed releasing externally mapped pages: {}", get_error_msg());
        return;
    }

    static std::atomic<uint64_t> released_total{ 0 };
    const uint64_t before = released_total.fetch_add(inner_size, std::memory_order_relaxed);
    const uint64_t after = before + inner_size;
    constexpr uint64_t step = MiB(64);
    if ((before / step) != (after / step))
        LOG_INFO("Released {} MiB of arena pages shadowed by external mappings", after / MiB(1));
#else
    (void)target;
    (void)size;
    (void)host_page_size;
#endif
}

static void apply_host_protect_paged(MemState &state, Address addr, uint32_t size, const MemPerm perm) {
    if (size == 0)
        return;
    if (!state.use_page_table) {
        const auto watch_lock = state.write_watch.before_protection(addr, size, perm);
        if (!apply_host_protect(&state.memory[addr], size, perm, state.host_page_size))
            state.write_watch.protection_failed(addr, size);
        return;
    }
    const uint64_t end = static_cast<uint64_t>(addr) + size;
    uint64_t run_start = addr;
    uint8_t *run_entry = state.page_table[addr / KiB(4)];
    for (uint64_t page = (static_cast<uint64_t>(addr) & ~static_cast<uint64_t>(0xFFF)) + KiB(4);; page += KiB(4)) {
        const bool last = page >= end;
        uint8_t *entry = last ? nullptr : state.page_table[page / KiB(4)];
        if (last || entry != run_entry) {
            const uint64_t run_end = last ? end : page;
            apply_host_protect(run_entry + run_start, static_cast<size_t>(run_end - run_start), perm, state.host_page_size);
            if (last)
                break;
            run_start = page;
            run_entry = entry;
        }
    }
}

void unprotect_inner(MemState &state, Address addr, uint32_t size) {
    if (LOG_PROTECT) {
        fmt::print("Unprotect: {} {}\n", log_hex(addr), size);
    }
    apply_host_protect_paged(state, addr, size, MemPerm::ReadWrite);
}

void protect_inner(MemState &state, Address addr, uint32_t size, const MemPerm perm) {
    apply_host_protect_paged(state, addr, size, perm);
}

std::string (*g_fault_context_provider)() = nullptr;

void set_fault_context_provider(std::string (*provider)()) {
    g_fault_context_provider = provider;
}

bool (*g_fault_guest_registers_provider)(uint32_t regs[16]) = nullptr;

void set_fault_guest_registers_provider(bool (*provider)(uint32_t regs[16])) {
    g_fault_guest_registers_provider = provider;
}

static inline uint8_t *guest_host_ptr(const MemState &mem, Address addr) {
    return mem.use_page_table ? mem.page_table[addr / KiB(4)] + addr : mem.memory.get() + addr;
}

static inline bool guest_range_contiguous(const MemState &mem, Address addr, uint32_t size) {
    if (!mem.use_page_table || size <= 1)
        return true;
    const uint8_t *const base = mem.page_table[addr / KiB(4)];
    for (Address page = (addr | 0xFFFu) + 1; page < addr + size; page += KiB(4)) {
        if (mem.page_table[page / KiB(4)] != base)
            return false;
    }
    return true;
}

void memcpy_to_guest(MemState &mem, Address dst, const void *src, uint32_t size) {
    if (!dst || size == 0)
        return;
    if (guest_range_contiguous(mem, dst, size)) {
        memcpy(guest_host_ptr(mem, dst), src, size);
        return;
    }
    const std::shared_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
    const uint8_t *s = static_cast<const uint8_t *>(src);
    uint32_t off = 0;
    while (off < size) {
        const Address cur = dst + off;
        const uint32_t chunk = std::min<uint32_t>(size - off, static_cast<uint32_t>(KiB(4) - (cur & 0xFFFu)));
        memcpy(guest_host_ptr(mem, cur), s + off, chunk);
        off += chunk;
    }
}

void memcpy_from_guest(MemState &mem, void *dst, Address src, uint32_t size) {
    if (!src || size == 0)
        return;
    if (guest_range_contiguous(mem, src, size)) {
        memcpy(dst, guest_host_ptr(mem, src), size);
        return;
    }
    const std::shared_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
    uint8_t *d = static_cast<uint8_t *>(dst);
    uint32_t off = 0;
    while (off < size) {
        const Address cur = src + off;
        const uint32_t chunk = std::min<uint32_t>(size - off, static_cast<uint32_t>(KiB(4) - (cur & 0xFFFu)));
        memcpy(d + off, guest_host_ptr(mem, cur), chunk);
        off += chunk;
    }
}

void memmove_guest(MemState &mem, Address dst, Address src, uint32_t size) {
    if (!dst || !src || size == 0)
        return;
    if (guest_range_contiguous(mem, dst, size) && guest_range_contiguous(mem, src, size)) {
        memmove(guest_host_ptr(mem, dst), guest_host_ptr(mem, src), size);
        return;
    }
    std::vector<uint8_t> temp(size);
    memcpy_from_guest(mem, temp.data(), src, size);
    memcpy_to_guest(mem, dst, temp.data(), size);
}

void memset_guest(MemState &mem, Address dst, int ch, uint32_t size) {
    if (!dst || size == 0)
        return;
    if (guest_range_contiguous(mem, dst, size)) {
        memset(guest_host_ptr(mem, dst), ch, size);
        return;
    }
    const std::shared_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
    uint32_t off = 0;
    while (off < size) {
        const Address cur = dst + off;
        const uint32_t chunk = std::min<uint32_t>(size - off, static_cast<uint32_t>(KiB(4) - (cur & 0xFFFu)));
        memset(guest_host_ptr(mem, cur), ch, chunk);
        off += chunk;
    }
}

static void log_fault_registers(MemState &state) {
    static std::atomic<uint32_t> dumps{ 0 };
    const uint32_t dump = dumps.fetch_add(1, std::memory_order_relaxed) + 1;
    if (dump > 3)
        return;

    std::vector<std::pair<Address, std::string>> addresses;
    const uint64_t arena = std::bit_cast<uint64_t>(state.memory.get());
    const auto note_address = [&](uint64_t value, const std::string &reg) {
        Address guest = 0;
        if (value < (1ULL << 32)) {
            guest = static_cast<Address>(value);
        } else if (value >= arena && value < arena + TOTAL_MEM_SIZE) {
            guest = static_cast<Address>(value - arena);
        } else if (state.use_page_table) {
            // try_lock: this thread may have faulted while holding it
            const std::unique_lock<std::mutex> lock(state.external_mapping_mutex, std::try_to_lock);
            if (!lock.owns_lock())
                return;
            const auto it = state.external_mapping.lower_bound(value);
            if (it == state.external_mapping.end() || value >= it->first + it->second.size)
                return;
            guest = it->second.address + static_cast<Address>(value - it->first);
        } else {
            return;
        }
        if (guest < 0x10000 || !is_valid_addr(state, guest))
            return;
        for (auto &[address, regs] : addresses) {
            if (address == guest) {
                regs += "," + reg;
                return;
            }
        }
        if (addresses.size() < 16)
            addresses.emplace_back(guest, reg);
    };

    uint32_t guest_regs[16] = {};
    if (g_fault_guest_registers_provider && g_fault_guest_registers_provider(guest_regs)) {
        std::string text;
        for (int i = 0; i < 16; i++) {
            text += fmt::format(" r{}=0x{:X}", i, guest_regs[i]);
            if (i != 15)
                note_address(guest_regs[i], fmt::format("r{}", i));
        }
        LOG_CRITICAL("[FAULTREGS] #{} guest registers as the JIT last stored them (r13 sp, r14 lr, r15 pc; the faulting block may have changed some since):{}", dump, text);
    }
    std::vector<std::pair<const char *, uint64_t>> host;
    fault_host_registers(host);
    if (!host.empty()) {
        std::string text;
        for (const auto &[name, value] : host) {
            text += fmt::format(" {}=0x{:X}", name, value);
            note_address(value, name);
        }
        LOG_CRITICAL("[FAULTREGS] #{} host registers (the JIT keeps live guest values in these):{}", dump, text);
    }

    std::vector<uint8_t> page(STANDARD_PAGE_SIZE);
    const auto page_state = [&](int64_t page_addr) {
        if (page_addr < 0 || page_addr >= static_cast<int64_t>(TOTAL_MEM_SIZE) || !is_valid_addr(state, static_cast<Address>(page_addr))
            || !fault_read_guest(state, static_cast<Address>(page_addr), page.data(), STANDARD_PAGE_SIZE))
            return ' ';
        return std::all_of(page.begin(), page.end(), [](uint8_t b) { return b == 0; }) ? '0' : '.';
    };
    const auto words_from = [&](Address start, uint32_t count) {
        std::string words;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t value = 0;
            words += fault_read_guest(state, start + i * 4, &value, sizeof(value)) ? fmt::format(" {:08X}", value) : std::string(" ????????");
        }
        return words;
    };
    std::sort(addresses.begin(), addresses.end());
    for (const auto &[address, regs] : addresses) {
        const int64_t page_addr = address & ~0xFFFu;
        std::string map;
        for (int i = -32; i <= 32; i++)
            map += page_state(page_addr + i * static_cast<int64_t>(STANDARD_PAGE_SIZE));
        const bool mapped = state.use_page_table && state.page_table[address / KiB(4)] != state.memory.get();
        const Address start = (address & ~3u) - 0x40;
        LOG_CRITICAL("[FAULTREGS] #{} guest 0x{:08X} in {}: its page {} ({}); pages -32..+32 ('0' all zero, '.' data, ' ' none): [{}]; words from 0x{:08X}:{}",
            dump, address, regs, map[32] == '0' ? "reads all zero" : (map[32] == '.' ? "has data" : "is unreadable"), mapped ? "GPU-mapped buffer" : "guest arena",
            map, start, words_from(start, 64));
    }
    const Address sp = guest_regs[13] & ~3u;
    if (sp >= 0x10000 && is_valid_addr(state, sp))
        LOG_CRITICAL("[FAULTREGS] #{} guest stack from sp 0x{:08X}:{}", dump, sp, words_from(sp, 128));
}

bool handle_access_violation(MemState &state, uint8_t *addr, bool write) noexcept {
    g_refused_guest_access = false;
    const uintptr_t memory_addr = reinterpret_cast<uintptr_t>(state.memory.get());
    const uintptr_t fault_addr = reinterpret_cast<uintptr_t>(addr);

    static thread_local bool handling_fault = false;
    if (handling_fault)
        return false;
    struct FaultGuard {
        bool &flag;
        explicit FaultGuard(bool &f)
            : flag(f) {
            flag = true;
        }
        ~FaultGuard() {
            flag = false;
        }
    } fault_guard(handling_fault);

    Address vaddr = 0;
    const std::unique_lock<std::mutex> lock(state.protect_mutex);
    if (fault_addr < memory_addr || fault_addr >= memory_addr + TOTAL_MEM_SIZE) {
        if (state.use_page_table) {
            // this may come from an external mapping
            uint64_t addr_val = std::bit_cast<uint64_t>(addr);
            auto it = state.external_mapping.lower_bound(addr_val);
            if (it != state.external_mapping.end() && addr_val < it->first + it->second.size) {
                vaddr = static_cast<Address>(addr_val - it->first + it->second.address);
            } else {
                return false;
            }
        } else {
            return false;
        }
    } else {
        vaddr = static_cast<Address>(fault_addr - memory_addr);
    }

    if (state.write_watch.open_after_fault(addr))
        return true;

    if (!is_valid_addr(state, vaddr)) {
        static std::atomic<uint32_t> invalid_count{ 0 };
        if (invalid_count.fetch_add(1, std::memory_order_relaxed) < 8)
            LOG_CRITICAL("Refused {} to INVALID guest address 0x{:X} (host 0x{:X}){}", write ? "write" : "read", vaddr, fault_addr,
                g_fault_context_provider ? g_fault_context_provider() : std::string());
        log_fault_registers(state);
        g_refused_guest_access = true;
        return false;
    }
    if (LOG_PROTECT) {
        fmt::print("Access: {}\n", log_hex(vaddr));
    }

    // never allow accesses to the null guard page - letting them through silently corrupts low memory
    if (vaddr < 0x1000) {
        static std::atomic<uint32_t> null_count{ 0 };
        if (null_count.fetch_add(1, std::memory_order_relaxed) < 8)
            LOG_CRITICAL("Refused {} to the NULL guard page (guest 0x{:X}){}", write ? "write" : "read", vaddr,
                g_fault_context_provider ? g_fault_context_provider() : std::string());
        log_fault_registers(state);
        g_refused_guest_access = true;
        return false;
    }

    // HACK: keep going recovery for faults with no covering protect_tree entry
    const auto unhandled_but_valid = [&]() {
        {
            const auto watch_lock = state.write_watch.before_protection(vaddr, 1, MemPerm::ReadWrite);
            apply_host_protect(reinterpret_cast<uint8_t *>(align_down(fault_addr, state.host_page_size)),
                state.host_page_size, MemPerm::ReadWrite, state.host_page_size);
        }
        const bool arena_fault = fault_addr >= memory_addr && fault_addr < memory_addr + TOTAL_MEM_SIZE;
        const bool stale_host_pointer = arena_fault && state.use_page_table && state.page_table[vaddr / KiB(4)] != state.memory.get();
        if (stale_host_pointer) {
            static std::atomic<uint32_t> stale_count{ 0 };
            const uint32_t n = stale_count.fetch_add(1, std::memory_order_relaxed);
            if (n < 8 || (n & 63) == 0)
                LOG_CRITICAL("STALE HOST POINTER: host-side {} into the ARENA of guest 0x{:X} whose live backing is a mapped buffer -- the data will diverge from what the guest reads (#{}){}",
                    write ? "write" : "read", vaddr, n + 1,
                    g_fault_context_provider ? g_fault_context_provider() : std::string());
            return;
        }
        static std::atomic<uint32_t> count{ 0 };
        const uint32_t n = count.fetch_add(1, std::memory_order_relaxed);
        if (n < 8) {
            LOG_CRITICAL("Unhandled {} to protected-but-valid region. vaddr=0x{:X} host=0x{:X}{}",
                write ? "write" : "read", vaddr, fault_addr,
                g_fault_context_provider ? g_fault_context_provider() : std::string());
        } else if ((n & (n - 1)) == 0)
            LOG_CRITICAL("{} unhandled protected-region accesses so far (the first 8 are shown in full)", n + 1);
    };

    auto it = state.protect_tree.lower_bound(vaddr);
    if (it == state.protect_tree.end()) {
        unhandled_but_valid();
        return true;
    }

    ProtectSegmentInfo &info = it->second;
    if (vaddr < it->first || vaddr >= it->first + info.size) {
        unhandled_but_valid();
        return true;
    }

    Address previous_beg = it->first;
    for (auto &[block_addr, block] : info.blocks) {
        block.callback(vaddr, write);
    }

    unprotect_inner(state, it->first, info.size);
    state.protect_tree.erase(it);

    return true;
}

Address host_to_guest(const MemState &state, const void *host) {
    if (host == nullptr)
        return 0;

    const uint64_t host_val = std::bit_cast<uint64_t>(host);
    const uint64_t memory_base = std::bit_cast<uint64_t>(state.memory.get());

    // Fast path: the pointer is inside the linear guest-RAM window. Covers most conversions and takes no lock
    if (host_val >= memory_base && host_val < memory_base + TOTAL_MEM_SIZE)
        return static_cast<Address>(host_val - memory_base);

    // Otherwise the pointer lives inside an external GPU mapping whose pages were pointed away
    if (state.use_page_table) {
        const std::lock_guard<std::mutex> ext_lock(state.external_mapping_mutex);
        auto it = state.external_mapping.lower_bound(host_val);
        if (it != state.external_mapping.end() && host_val < it->first + it->second.size)
            return it->second.address + static_cast<Address>(host_val - it->first);
    }

    // Fallback: linear (likely a bogus pointer?)
    return static_cast<Address>(host_val - memory_base);
}

bool add_protect(MemState &state, Address addr, const uint32_t size, const MemPerm perm, const ProtectCallback &callback) {
    const std::lock_guard<std::mutex> lock(state.protect_mutex);
    ProtectSegmentInfo protect(size, perm);
    align_to_page(state, addr, protect.size);
    if (protect.size == 0)
        return true;

    ProtectBlockInfo block;
    block.size = size;
    block.callback = callback;

    protect.blocks.emplace(addr, std::move(block));

    auto it = state.protect_tree.lower_bound(addr);
    if (it == state.protect_tree.end() || it->first + it->second.size <= addr) {
        if (it == state.protect_tree.begin())
            it = state.protect_tree.end();
        else
            --it;
    }

    while (it != state.protect_tree.end() && it->first < addr + protect.size) {
        const Address start = std::min(it->first, addr);
        protect.size = std::max(it->first + it->second.size, addr + protect.size) - start;
        addr = start;
        protect.blocks.merge(it->second.blocks); // transfer blocks to the new protect
        protect.perm = most_restrictive_perm(protect.perm, it->second.perm);

        if (it == state.protect_tree.begin()) {
            state.protect_tree.erase(it);
            break;
        }

        // protect tree is in reverse order, so decrease it
        state.protect_tree.erase(it--);
    }

    protect_inner(state, addr, protect.size, protect.perm);

    const auto [existing, inserted] = state.protect_tree.try_emplace(addr, std::move(protect));
    if (!inserted) {
        ProtectSegmentInfo &info = existing->second;
        info.size = std::max(info.size, protect.size);
        info.blocks.merge(protect.blocks);
        info.perm = most_restrictive_perm(info.perm, protect.perm);
        protect_inner(state, addr, info.size, info.perm);
    }
    return true;
}

bool is_protecting(MemState &state, Address addr, MemPerm *perm) {
    const std::lock_guard<std::mutex> lock(state.protect_mutex);
    auto ite = state.protect_tree.lower_bound(addr);

    if (ite != state.protect_tree.end() && addr < ite->first + ite->second.size) {
        if (perm)
            *perm = ite->second.perm;

        return true;
    }

    return false;
}

uint64_t watch_guest_writes(MemState &state, const Address addr, const uint32_t size) {
    if (!state.write_watch.active())
        return 0;
    const std::unique_lock<std::mutex> lock(state.generation_mutex, std::try_to_lock);
    if (!lock || addr < state.host_page_size || !is_valid_addr_range(state, addr, addr + size))
        return 0;
    return state.write_watch.watch(addr, size);
}

// Verify that dst is a faithful copy of src after the bulk memcpy of a page-table transition
static bool verify_page(MemState &mem, uint8_t *dst, const uint8_t *src, const char *what, Address page_addr) {
    bool recopied = false;
    for (int pass = 0; pass < 4 && memcmp(dst, src, KiB(4)) != 0; pass++) {
        memcpy(dst, src, KiB(4));
        recopied = true;
        LOG_WARN("{} page 0x{:X}: verify pass {} re-copied it after a concurrent writer changed it (world not_parked={})", what, page_addr, pass, mem.transition_not_parked);
    }
    return recopied;
}

static void note_transition(MemState &mem, bool recopied_any) {
    mem.transition_count++;
    if (recopied_any) {
        mem.transition_recopy_events++;
        if (mem.transition_not_parked == 0)
            mem.transition_recopy_events_fully_parked++;
    }
    if ((mem.transition_count & 255) == 0)
        LOG_INFO("[VERIFY] {} page-table transitions, {} had a concurrent-writer re-copy, {} of those with the world fully parked", mem.transition_count, mem.transition_recopy_events, mem.transition_recopy_events_fully_parked);
}

static bool is_arena_pinned(const MemState &mem, const uint64_t page_addr) {
    for (const MemArenaPin &pin : mem.arena_pins) {
        if (align_down(static_cast<uint64_t>(pin.address), KiB(4)) <= page_addr && page_addr < align(static_cast<uint64_t>(pin.address) + pin.size, KiB(4)))
            return true;
    }
    return false;
}

static void protect_host_pages_inside(uint8_t *target, size_t size, const MemPerm perm, size_t host_page_size) {
    uint8_t *const start = reinterpret_cast<uint8_t *>(align(reinterpret_cast<uintptr_t>(target), host_page_size));
    uint8_t *const end = reinterpret_cast<uint8_t *>(align_down(reinterpret_cast<uintptr_t>(target + size), host_page_size));
    if (end > start)
        apply_host_protect(start, end - start, perm, host_page_size);
}

void add_external_mapping(MemState &mem, Address addr, uint32_t size, uint8_t *addr_ptr) {
    assert((size & 4095) == 0);
    if (!mem.use_page_table)
        return;

    uint64_t addr_value = std::bit_cast<uint64_t>(addr_ptr);
    uint8_t *page_table_entry = addr_ptr - addr;
    uint8_t *original_address = &mem.memory[addr];

    const std::unique_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);

    apply_host_protect(addr_ptr, size, MemPerm::ReadWrite, mem.host_page_size);

    // Copy every page from its live backing
    bool recopied_any = false;
    for (uint32_t off = 0; off < size; off += KiB(4)) {
        const Address page_addr = addr + off;
        const uint8_t *src = mem.page_table[page_addr / KiB(4)] + page_addr;
        memcpy(addr_ptr + off, src, KiB(4));
        recopied_any |= verify_page(mem, addr_ptr + off, src, "add_external_mapping", page_addr);
    }
    note_transition(mem, recopied_any);

    std::atomic_thread_fence(std::memory_order_release);
    bool pinned = false;
    for (uint32_t block = 0; block < size / KiB(4); block++) {
        if (!mem.arena_pins.empty() && is_arena_pinned(mem, static_cast<uint64_t>(addr) + block * KiB(4))) {
            pinned = true;
            continue;
        }
        mem.page_table[addr / KiB(4) + block] = page_table_entry;
    }

    if (!pinned) {
        apply_host_protect(original_address, size, MemPerm::None, mem.host_page_size);
        release_external_shadow_pages(original_address, size, mem.host_page_size);
    } else {
        uint32_t run_begin = 0;
        for (uint32_t off = 0; off <= size; off += KiB(4)) {
            if (off < size && !is_arena_pinned(mem, static_cast<uint64_t>(addr) + off))
                continue;
            if (off > run_begin) {
                protect_host_pages_inside(original_address + run_begin, off - run_begin, MemPerm::None, mem.host_page_size);
                release_external_shadow_pages(original_address + run_begin, off - run_begin, mem.host_page_size);
            }
            run_begin = off + KiB(4);
        }
    }

    const std::unique_lock<std::mutex> lock(mem.protect_mutex);
    const std::lock_guard<std::mutex> ext_lock(mem.external_mapping_mutex);
    mem.external_mapping[addr_value] = { addr, size };
}

void remove_external_mapping(MemState &mem, uint8_t *addr_ptr, uint32_t size) {
    uint64_t addr_value = std::bit_cast<uint64_t>(addr_ptr);
    MemExternalMapping mapping;
    struct Survivor {
        uint8_t *base;
        Address address;
        uint32_t size;
    };
    std::vector<Survivor> survivors;
    if (mem.use_page_table) {
        const std::unique_lock<std::mutex> lock(mem.protect_mutex);
        const std::lock_guard<std::mutex> ext_lock(mem.external_mapping_mutex);
        auto it = mem.external_mapping.find(addr_value);
        assert(it != mem.external_mapping.end());
        if (it == mem.external_mapping.end()) {
            LOG_ERROR("[EXTMAP] remove MISS key=0x{:X} size=0x{:X}: entry already gone (was crashing via end() deref); {} live entries:", addr_value, size, mem.external_mapping.size());
            for (const auto &[host, other] : mem.external_mapping)
                LOG_ERROR("[EXTMAP]   host 0x{:X} -> guest 0x{:X} size 0x{:X}", host, other.address, other.size);
            return;
        }

        mapping = it->second;
        mem.external_mapping.erase(it);
        for (const auto &[host, other] : mem.external_mapping) {
            if (other.address < mapping.address + mapping.size && mapping.address < other.address + other.size)
                survivors.push_back({ std::bit_cast<uint8_t *>(host), other.address, other.size });
        }
    } else {
        mapping.address = static_cast<Address>(addr_ptr - mem.memory.get());
        mapping.size = size;
    }

    // remove all protections on this range
    unprotect_inner(mem, mapping.address, mapping.size);
    {
        const std::unique_lock<std::mutex> lock(mem.protect_mutex);
        auto prot_it = mem.protect_tree.lower_bound(mapping.address);
        if (prot_it == mem.protect_tree.end() || prot_it->first + prot_it->second.size <= mapping.address) {
            if (prot_it == mem.protect_tree.begin())
                prot_it = mem.protect_tree.end();
            else
                --prot_it;
        }

        while (prot_it != mem.protect_tree.end() && prot_it->first < mapping.address + mapping.size) {
            if (prot_it == mem.protect_tree.begin()) {
                mem.protect_tree.erase(prot_it);
                break;
            }

            mem.protect_tree.erase(prot_it--);
        }
    }

    if (mem.use_page_table) {
        const std::unique_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);

        uint8_t *const own_entry = addr_ptr - mapping.address;
        bool recopied_any = false;

        uint32_t run_begin = 0, run_end = 0; // byte offsets of the pending arena run
        const auto flush_run = [&]() {
            if (run_end == run_begin)
                return;
            uint8_t *arena = &mem.memory[mapping.address + run_begin];
            apply_host_protect(arena, run_end - run_begin, MemPerm::ReadWrite, mem.host_page_size);
            for (uint32_t off = run_begin; off < run_end; off += KiB(4)) {
                memcpy(arena + (off - run_begin), addr_ptr + off, KiB(4));
                recopied_any |= verify_page(mem, arena + (off - run_begin), addr_ptr + off, "remove_external_mapping", mapping.address + off);
            }
            std::atomic_thread_fence(std::memory_order_release);
            for (uint32_t off = run_begin; off < run_end; off += KiB(4))
                mem.page_table[(mapping.address + off) / KiB(4)] = mem.memory.get();
            run_begin = run_end;
        };

        for (uint32_t off = 0; off < mapping.size; off += KiB(4)) {
            const Address page_addr = mapping.address + off;
            const size_t index = page_addr / KiB(4);
            if (mem.page_table[index] != own_entry) {
                // lives in the arena already (an old hole) or in a newer mapping: nothing of ours to copy back
                flush_run();
                run_begin = run_end = off + KiB(4);
                continue;
            }
            const Survivor *heir = nullptr;
            for (const Survivor &candidate : survivors) {
                if (candidate.address <= page_addr && page_addr < candidate.address + candidate.size) {
                    heir = &candidate;
                    break;
                }
            }
            if (!heir) {
                if (run_end != off)
                    run_begin = run_end = off;
                run_end = off + KiB(4);
                continue;
            }
            flush_run();
            run_begin = run_end = off + KiB(4);
            uint8_t *dst = heir->base + (page_addr - heir->address);
            memcpy(dst, addr_ptr + off, KiB(4));
            recopied_any |= verify_page(mem, dst, addr_ptr + off, "remove_external_mapping(hand-over)", page_addr);
            std::atomic_thread_fence(std::memory_order_release);
            mem.page_table[index] = heir->base - heir->address;
        }
        flush_run();
        note_transition(mem, recopied_any);
    }
}

void pin_to_arena(MemState &mem, Address addr, uint32_t size) {
    if (!mem.use_page_table || size == 0)
        return;
    const uint64_t begin = align_down(static_cast<uint64_t>(addr), KiB(4));
    const uint64_t end = align(static_cast<uint64_t>(addr) + size, KiB(4));
    const std::unique_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
    for (uint64_t page = begin; page < end; page += KiB(4)) {
        if (mem.page_table[page / KiB(4)] != mem.memory.get())
            return;
    }
    mem.arena_pins.push_back({ addr, size });
}

void unpin_from_arena(MemState &mem, Address addr) {
    if (!mem.use_page_table)
        return;
    const std::unique_lock<std::shared_mutex> transition_lock(mem.external_transition_mutex);
    const auto pin = std::find_if(mem.arena_pins.begin(), mem.arena_pins.end(), [addr](const MemArenaPin &p) { return p.address == addr; });
    if (pin == mem.arena_pins.end())
        return;
    const uint64_t begin = align_down(static_cast<uint64_t>(pin->address), KiB(4));
    const uint64_t end = align(static_cast<uint64_t>(pin->address) + pin->size, KiB(4));
    mem.arena_pins.erase(pin);
    const std::lock_guard<std::mutex> ext_lock(mem.external_mapping_mutex);
    for (uint64_t page = begin; page < end; page += KiB(4)) {
        if (mem.page_table[page / KiB(4)] != mem.memory.get() || is_arena_pinned(mem, page))
            continue;
        for (const auto &[host, mapping] : mem.external_mapping) {
            if (mapping.address <= page && page < static_cast<uint64_t>(mapping.address) + mapping.size) {
                uint8_t *const buffer = std::bit_cast<uint8_t *>(host);
                memcpy(buffer + (page - mapping.address), &mem.memory[page], KiB(4));
                std::atomic_thread_fence(std::memory_order_release);
                mem.page_table[page / KiB(4)] = buffer - mapping.address;
                break;
            }
        }
    }
}

Address alloc(MemState &state, uint32_t size, const char *name, Address start_addr) {
    const std::lock_guard<std::mutex> lock(state.generation_mutex);
    const uint32_t page_count = align(size, STANDARD_PAGE_SIZE) / STANDARD_PAGE_SIZE;
    const Address addr = alloc_inner(state, start_addr / STANDARD_PAGE_SIZE, page_count, name, false);
    return addr;
}

Address alloc_at(MemState &state, Address address, uint32_t size, const char *name) {
    auto addr = try_alloc_at(state, address, size, name);
    LOG_CRITICAL_IF(addr == 0, "Failed to allocate at specific page. Memory address:{}, size:{}, name:{}", log_hex(address), log_hex(size), name);
    return addr;
}

Address try_alloc_at(MemState &state, Address address, uint32_t size, const char *name) {
    const std::lock_guard<std::mutex> lock(state.generation_mutex);
    const uint32_t wanted_page = address / STANDARD_PAGE_SIZE;
    size += address % STANDARD_PAGE_SIZE;
    const uint32_t page_count = align(size, STANDARD_PAGE_SIZE) / STANDARD_PAGE_SIZE;
    const Address addr = alloc_inner(state, wanted_page, page_count, name, true);
    return addr ? address : 0;
}

Block alloc_block(MemState &mem, uint32_t size, const char *name, Address start_addr) {
    const Address address = alloc(mem, size, name, start_addr);
    return Block(address, [&mem](Address stack) {
        free(mem, stack);
    });
}

void free(MemState &state, Address address) {
    const std::lock_guard<std::mutex> lock(state.generation_mutex);
    const uint32_t page_num = address / STANDARD_PAGE_SIZE;
    assert(page_num >= 0);

    if (state.alloc_table == nullptr) {
        LOG_CRITICAL("Freeing unallocated alloc_table");
        return;
    }

    AllocMemPage &page = state.alloc_table[page_num];
    if (!page.allocated) {
        // continuing would free page.size stale pages in the bitmap, wiping ranges that may since have been re-allocated
        LOG_CRITICAL("Freeing unallocated page at addr 0x{:X} (stale size {} pages) — ignored", address, static_cast<uint32_t>(page.size));
        return;
    }
    page.allocated = 0;

    state.allocator.free(page_num, page.size);
    if (PAGE_NAME_TRACKING) {
        state.page_name_map.erase(page_num);
    }

    assert(!state.use_page_table || state.page_table[address / KiB(4)] == state.memory.get());
    const Address region_start = page_num * STANDARD_PAGE_SIZE;
    const Address region_end = region_start + page.size * STANDARD_PAGE_SIZE;

    state.write_watch.forget(region_start, region_end - region_start);
    decommit_free_host_pages(state, region_start, region_end);
}

uint32_t mem_available(MemState &state) {
    return state.allocator.free_slot_count(0, state.allocator.max_offset) * STANDARD_PAGE_SIZE;
}

const char *mem_name(Address address, MemState &state) {
    if (PAGE_NAME_TRACKING) {
        const int page = static_cast<int>(address / STANDARD_PAGE_SIZE);
        auto it = state.page_name_map.upper_bound(page);
        if (it == state.page_name_map.begin())
            return "";
        --it;
        const AllocMemPage &owner = state.alloc_table[it->first];
        if (owner.allocated && page < it->first + static_cast<int>(owner.size))
            return it->second.c_str();
    }
    return "";
}

std::string fault_context() {
    return g_fault_context_provider ? g_fault_context_provider() : std::string();
}

void unprotect_external_mappings(MemState &mem) {
    if (!mem.use_page_table)
        return;
    const std::lock_guard<std::mutex> ext_lock(mem.external_mapping_mutex);
    for (const auto &[host, mapping] : mem.external_mapping)
        apply_host_protect(std::bit_cast<uint8_t *>(host), mapping.size, MemPerm::ReadWrite, mem.host_page_size);
}

void deinit_mem(MemState &state) {
    const std::lock_guard<std::mutex> gen_lock(state.generation_mutex);

    {
        const std::lock_guard<std::mutex> prot_lock(state.protect_mutex);
        state.protect_tree.clear();
    }

    state.write_watch.stop();
    state.memory.reset();
    state.alloc_table.reset();
    state.allocator.reset();
    state.page_name_map.clear();
    state.page_table.reset();
    state.external_mapping.clear();
    state.use_page_table = false;
    state.host_page_size = 0;
}

#ifdef _WIN32

#include <Zydis/Zydis.h>

static bool rip_in_host_module(const uint64_t rip) noexcept {
    HMODULE module = nullptr;
    return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(rip), &module) != 0;
}

static void fault_host_registers(std::vector<std::pair<const char *, uint64_t>> &out) {
#ifdef _M_X64
    const CONTEXT *ctx = static_cast<const CONTEXT *>(t_fault_host_context);
    if (!ctx)
        return;
    out = { { "rax", ctx->Rax }, { "rbx", ctx->Rbx }, { "rcx", ctx->Rcx }, { "rdx", ctx->Rdx }, { "rsi", ctx->Rsi }, { "rdi", ctx->Rdi },
        { "rbp", ctx->Rbp }, { "rsp", ctx->Rsp }, { "r8", ctx->R8 }, { "r9", ctx->R9 }, { "r10", ctx->R10 }, { "r11", ctx->R11 },
        { "r12", ctx->R12 }, { "r13", ctx->R13 }, { "r14", ctx->R14 }, { "r15", ctx->R15 }, { "rip", ctx->Rip } };
#else
    (void)out;
#endif
}

// the SEH in debug_safe_copy_guest catches an unreadable page
static bool fault_read_guest(const MemState &state, Address addr, void *dst, uint32_t size) {
    return debug_safe_copy_guest(state, addr, dst, size);
}

static void zero_context_register(CONTEXT *ctx, const ZydisRegister reg) noexcept {
    const ZydisRegisterClass cls = ZydisRegisterGetClass(reg);
    switch (cls) {
    case ZYDIS_REGCLASS_GPR8:
    case ZYDIS_REGCLASS_GPR16:
    case ZYDIS_REGCLASS_GPR32:
    case ZYDIS_REGCLASS_GPR64: {
        const ZydisRegister full = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, reg);
        const int id = ZydisRegisterGetId(full);
        if (id < 0 || id > 15)
            return;
        DWORD64 *gpr = &reinterpret_cast<DWORD64 *>(&ctx->Rax)[id]; // Rax..R15 are contiguous in CONTEXT
        if (cls == ZYDIS_REGCLASS_GPR64 || cls == ZYDIS_REGCLASS_GPR32)
            *gpr = 0; // a 32-bit write zero-extends
        else if (cls == ZYDIS_REGCLASS_GPR16)
            *gpr &= ~0xFFFFull;
        else if (reg == ZYDIS_REGISTER_AH || reg == ZYDIS_REGISTER_CH || reg == ZYDIS_REGISTER_DH || reg == ZYDIS_REGISTER_BH)
            *gpr &= ~0xFF00ull;
        else
            *gpr &= ~0xFFull;
        break;
    }
    case ZYDIS_REGCLASS_XMM: {
        const int id = ZydisRegisterGetId(reg);
        if (id < 0 || id > 15)
            return;
        M128A *xmm = &(&ctx->Xmm0)[id];
        xmm->Low = 0;
        xmm->High = 0;
        break;
    }
    default:
        break;
    }
}

// page-table mode has no fastmem patch to fall back on, so a refused JIT access is emulated like dynarmic's slow path
static bool emulate_refused_jit_access(PEXCEPTION_POINTERS pExp, const uint8_t *fault_ptr, const bool is_writing) noexcept {
    CONTEXT *ctx = pExp->ContextRecord;
    const uint64_t rip = ctx->Rip;
    if (rip_in_host_module(rip))
        return false; // a host-side bug, not JIT code: keep it fatal and visible

    ZydisDecoder decoder;
    if (!ZYAN_SUCCESS(ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64)))
        return false;
    ZydisDecodedInstruction instr;
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, reinterpret_cast<const void *>(rip), 16, &instr, operands)))
        return false;

    bool mem_read = false, mem_write = false;
    for (unsigned i = 0; i < instr.operand_count; i++) {
        if (operands[i].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            mem_read |= (operands[i].actions & ZYDIS_OPERAND_ACTION_MASK_READ) != 0;
            mem_write |= (operands[i].actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0;
        }
    }
    unsigned zeroed = 0;
    if (mem_read && !mem_write) {
        for (unsigned i = 0; i < instr.operand_count; i++) {
            const ZydisDecodedOperand &op = operands[i];
            if (op.type == ZYDIS_OPERAND_TYPE_REGISTER && (op.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) && op.reg.value != ZYDIS_REGISTER_RFLAGS) {
                zero_context_register(ctx, op.reg.value);
                zeroed++;
            }
        }
    }
    ctx->Rip = rip + instr.length;

    static std::atomic<uint32_t> emulated{ 0 };
    const uint32_t n = emulated.fetch_add(1, std::memory_order_relaxed);
    if (n < 16 || (n & 255) == 0)
        LOG_CRITICAL("[JITFAULT] resumed JIT code after a refused guest {} (#{}): host rip 0x{:X} '{}' ({} bytes, memory {}{}), fault host 0x{:X}, {} register(s) zeroed{}",
            is_writing ? "write" : "read", n + 1, rip, ZydisMnemonicGetString(instr.mnemonic), instr.length, mem_read ? "R" : "", mem_write ? "W" : "",
            reinterpret_cast<uintptr_t>(fault_ptr), zeroed, g_fault_context_provider ? g_fault_context_provider() : std::string());
    return true;
}

static LONG WINAPI exception_handler(PEXCEPTION_POINTERS pExp) noexcept {
    if (pExp->ExceptionRecord->ExceptionCode == EXCEPTION_BREAKPOINT && IsDebuggerPresent()) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const auto ptr = reinterpret_cast<uint8_t *>(pExp->ExceptionRecord->ExceptionInformation[1]);
    const bool is_writing = pExp->ExceptionRecord->ExceptionInformation[0] == 1;
    const bool is_executing = pExp->ExceptionRecord->ExceptionInformation[0] == 8;

    if (pExp->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && !is_executing) {
        g_refused_guest_access = false;
        void *const outer_context = t_fault_host_context;
        t_fault_host_context = pExp->ContextRecord;
        const bool handled = access_violation_handler(ptr, is_writing);
        t_fault_host_context = outer_context;
        if (handled) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if (g_refused_guest_access && g_emulate_refused_jit_access.load(std::memory_order_relaxed) && emulate_refused_jit_access(pExp, ptr, is_writing)) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }

    return EXCEPTION_CONTINUE_SEARCH;
}

static void register_access_violation_handler(const AccessViolationHandler &handler) {
    access_violation_handler = handler;
    if (!AddVectoredExceptionHandler(1, exception_handler)) {
        LOG_CRITICAL("Failed to register an exception handler");
    }
}

#else

static thread_local sigjmp_buf t_fault_probe_jmp;
static thread_local volatile bool t_fault_probe_active = false;

static bool fault_read_guest(const MemState &state, Address addr, void *dst, uint32_t size) {
    sigset_t faults;
    sigset_t previous;
    sigemptyset(&faults);
    sigaddset(&faults, SIGSEGV);
    sigaddset(&faults, SIGBUS);
    volatile bool ok = false;
    t_fault_probe_active = true;
    if (sigsetjmp(t_fault_probe_jmp, 1) == 0) {
        pthread_sigmask(SIG_UNBLOCK, &faults, &previous);
        const bool copied = debug_safe_copy_guest(state, addr, dst, size);
        // an optimised build may otherwise store ok before the copy, and keep it when the copy faults
        std::atomic_signal_fence(std::memory_order_seq_cst);
        ok = copied;
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
    t_fault_probe_active = false;
    return ok;
}

static void fault_host_registers(std::vector<std::pair<const char *, uint64_t>> &out) {
    const ucontext_t *context = static_cast<const ucontext_t *>(t_fault_host_context);
    if (!context)
        return;
#if defined(__aarch64__)
    static const char *const names[] = { "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
        "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29", "x30" };
#if defined(__APPLE__)
    for (int i = 0; i < 29; i++)
        out.emplace_back(names[i], context->uc_mcontext->__ss.__x[i]);
    out.emplace_back("x29", context->uc_mcontext->__ss.__fp);
    out.emplace_back("x30", context->uc_mcontext->__ss.__lr);
    out.emplace_back("sp", context->uc_mcontext->__ss.__sp);
    out.emplace_back("pc", context->uc_mcontext->__ss.__pc);
#else
    for (int i = 0; i < 31; i++)
        out.emplace_back(names[i], context->uc_mcontext.regs[i]);
    out.emplace_back("sp", context->uc_mcontext.sp);
    out.emplace_back("pc", context->uc_mcontext.pc);
#endif
#elif defined(__x86_64__)
#if defined(__APPLE__)
    const auto &ss = context->uc_mcontext->__ss;
    out = { { "rax", ss.__rax }, { "rbx", ss.__rbx }, { "rcx", ss.__rcx }, { "rdx", ss.__rdx }, { "rsi", ss.__rsi }, { "rdi", ss.__rdi },
        { "rbp", ss.__rbp }, { "rsp", ss.__rsp }, { "r8", ss.__r8 }, { "r9", ss.__r9 }, { "r10", ss.__r10 }, { "r11", ss.__r11 },
        { "r12", ss.__r12 }, { "r13", ss.__r13 }, { "r14", ss.__r14 }, { "r15", ss.__r15 }, { "rip", ss.__rip } };
#else
    const auto *g = context->uc_mcontext.gregs;
    const auto reg = [g](int index) { return static_cast<uint64_t>(g[index]); };
    out = { { "rax", reg(REG_RAX) }, { "rbx", reg(REG_RBX) }, { "rcx", reg(REG_RCX) }, { "rdx", reg(REG_RDX) }, { "rsi", reg(REG_RSI) },
        { "rdi", reg(REG_RDI) }, { "rbp", reg(REG_RBP) }, { "rsp", reg(REG_RSP) }, { "r8", reg(REG_R8) }, { "r9", reg(REG_R9) },
        { "r10", reg(REG_R10) }, { "r11", reg(REG_R11) }, { "r12", reg(REG_R12) }, { "r13", reg(REG_R13) }, { "r14", reg(REG_R14) },
        { "r15", reg(REG_R15) }, { "rip", reg(REG_RIP) } };
#endif
#else
    (void)out;
#endif
}

static uintptr_t extract_fault_pc(ucontext_t *context) {
#if defined(__aarch64__)
#if defined(__APPLE__)
    return static_cast<uintptr_t>(context->uc_mcontext->__ss.__pc);
#else
    return static_cast<uintptr_t>(context->uc_mcontext.pc);
#endif
#elif defined(__x86_64__)
#if defined(__APPLE__)
    return static_cast<uintptr_t>(context->uc_mcontext->__ss.__rip);
#else
    return static_cast<uintptr_t>(context->uc_mcontext.gregs[REG_RIP]);
#endif
#else
    (void)context;
    return 0;
#endif
}

static uintptr_t extract_fault_lr(ucontext_t *context) {
#if defined(__aarch64__)
#if defined(__APPLE__)
    return static_cast<uintptr_t>(context->uc_mcontext->__ss.__lr);
#else
    return static_cast<uintptr_t>(context->uc_mcontext.regs[30]);
#endif
#else
    (void)context;
    return 0;
#endif
}

static thread_local int t_first_fault_sig = 0;
static thread_local uintptr_t t_first_fault_addr = 0;
static thread_local uintptr_t t_first_fault_pc = 0;
static thread_local uintptr_t t_first_fault_lr = 0;
static uintptr_t g_self_base = 0;

static void report_nested_fault(int sig, siginfo_t *info, ucontext_t *context) {
    char buf[400];
    snprintf(buf, sizeof(buf), "[CRASH] nested fault: signal %d at address 0x%zx pc 0x%zx lr 0x%zx while handling signal %d at address 0x%zx pc 0x%zx lr 0x%zx (libVita3K base 0x%zx)\n",
        sig, static_cast<size_t>(reinterpret_cast<uintptr_t>(info->si_addr)), static_cast<size_t>(extract_fault_pc(context)), static_cast<size_t>(extract_fault_lr(context)),
        t_first_fault_sig, static_cast<size_t>(t_first_fault_addr), static_cast<size_t>(t_first_fault_pc), static_cast<size_t>(t_first_fault_lr), static_cast<size_t>(g_self_base));
#ifdef __ANDROID__
    __android_log_write(ANDROID_LOG_FATAL, "Vita3K", buf);
#endif
    const ssize_t written = write(STDERR_FILENO, buf, strlen(buf));
    (void)written;
}

static void signal_handler(int sig, siginfo_t *info, void *uct) noexcept {
    auto context = static_cast<ucontext_t *>(uct);

    if (t_fault_probe_active)
        siglongjmp(t_fault_probe_jmp, sig);

    static thread_local int handler_depth = 0;
    if (handler_depth >= 1) {
        report_nested_fault(sig, info, context);
        signal(sig, SIG_DFL);
        return;
    }
    handler_depth++;
    t_first_fault_sig = sig;
    t_first_fault_addr = reinterpret_cast<uintptr_t>(info->si_addr);
    t_first_fault_pc = extract_fault_pc(context);
    t_first_fault_lr = extract_fault_lr(context);
    struct DepthGuard {
        int &depth;
        ~DepthGuard() { --depth; }
    } depth_guard{ handler_depth };

#ifdef __ANDROID__
    if (sig == SIGBUS) {
        const uintptr_t pc = extract_fault_pc(context);
        const uintptr_t lr = extract_fault_lr(context);
        const char *pc_module = "?";
        uintptr_t pc_offset = 0;
        Dl_info dl_pc{};
        if (pc != 0 && dladdr(reinterpret_cast<void *>(pc), &dl_pc) != 0 && dl_pc.dli_fname != nullptr) {
            pc_module = dl_pc.dli_fname;
            pc_offset = pc - reinterpret_cast<uintptr_t>(dl_pc.dli_fbase);
        }
        LOG_CRITICAL("[SIGBUS] si_code {} at address 0x{:X} - pc 0x{:X} = {}+0x{:X} lr 0x{:X} - reported BEFORE recovery; if the log ends here, recovery re-faulted",
            info->si_code, reinterpret_cast<uintptr_t>(info->si_addr), pc, pc_module, pc_offset, lr);
        logging::flush();
    }
#endif

    if (sig != SIGABRT && sig != SIGILL) {
#ifdef __aarch64__
#ifdef __APPLE__
        const uint32_t esr = context->uc_mcontext->__es.__esr;
#else
        uint64_t esr = 0;
        bool have_esr = false;
        _aarch64_ctx *ctx = reinterpret_cast<_aarch64_ctx *>(context->uc_mcontext.__reserved);
        while (ctx->magic != 0) {
            if (ctx->magic == ESR_MAGIC) {
                esr = reinterpret_cast<esr_context *>(ctx)->esr;
                have_esr = true;
                break;
            }
            ctx = reinterpret_cast<_aarch64_ctx *>(reinterpret_cast<uint8_t *>(ctx) + ctx->size);
        }
#endif
        // https://developer.arm.com/documentation/ddi0595/2021-03/AArch64-Registers/ESR-EL1--Exception-Syndrome-Register--EL1-
#ifdef __APPLE__
        constexpr bool have_esr = true;
#endif
        const uint32_t exception_class = have_esr ? (static_cast<uint32_t>(esr) >> 26) : 0;
        const bool is_executing = have_esr && ((exception_class == 0b100000) || (exception_class == 0b100001));
        const bool is_data_abort = (exception_class == 0b100100) || (exception_class == 0b100101);
        const bool is_writing = is_data_abort && (esr & (1 << 6));
#else
#ifdef __APPLE__
        const uint64_t err = context->uc_mcontext->__es.__err;
#else
        const uint64_t err = context->uc_mcontext.gregs[REG_ERR];
#endif
        const bool is_executing = err & 0x10;
        const bool is_writing = err & 0x2;
#endif

        if (!is_executing) {
            t_fault_host_context = context;
            const bool handled = access_violation_handler(reinterpret_cast<uint8_t *>(info->si_addr), is_writing);
            t_fault_host_context = nullptr;
            if (handled) {
                return;
            }
        }
    }

    // Genuine crash so record it in our log and flush as users can rarely logcat.
    uintptr_t crash_pc = 0;
#if defined(__aarch64__)
#if defined(__APPLE__)
    crash_pc = static_cast<uintptr_t>(context->uc_mcontext->__ss.__pc);
#else
    crash_pc = static_cast<uintptr_t>(context->uc_mcontext.pc);
#endif
#elif defined(__x86_64__)
#if defined(__APPLE__)
    crash_pc = static_cast<uintptr_t>(context->uc_mcontext->__ss.__rip);
#else
    crash_pc = static_cast<uintptr_t>(context->uc_mcontext.gregs[REG_RIP]);
#endif
#endif

    uintptr_t crash_lr = 0;
#if defined(__aarch64__) && !defined(__APPLE__)
    crash_lr = static_cast<uintptr_t>(context->uc_mcontext.regs[30]);
#elif defined(__aarch64__)
    crash_lr = static_cast<uintptr_t>(context->uc_mcontext->__ss.__lr);
#endif

    auto describe = [](uintptr_t addr) -> std::string {
        if (addr == 0)
            return "null";
        Dl_info info{};
        if (dladdr(reinterpret_cast<void *>(addr), &info) == 0 || info.dli_fname == nullptr)
            return fmt::format("0x{:X} (unmapped)", addr);
        const uintptr_t off = addr - reinterpret_cast<uintptr_t>(info.dli_fbase);
        if (info.dli_sname != nullptr)
            return fmt::format("0x{:X} = {}+0x{:X} ({})", addr, info.dli_fname, off, info.dli_sname);
        return fmt::format("0x{:X} = {}+0x{:X}", addr, info.dli_fname, off);
    };

    LOG_CRITICAL("[CRASH] fatal signal {} (si_code {}) at address 0x{:X} - pc {} - lr {} - flushing log and aborting",
        sig, info->si_code, reinterpret_cast<uintptr_t>(info->si_addr), describe(crash_pc), describe(crash_lr));
#ifndef _WIN32
    {
        struct Bt {
            uintptr_t pcs[28];
            int n = 0;
        } bt;
        _Unwind_Backtrace([](struct _Unwind_Context *uctx, void *arg) -> _Unwind_Reason_Code {
            Bt *b = static_cast<Bt *>(arg);
            const uintptr_t pc = _Unwind_GetIP(uctx);
            if (pc && b->n < 28)
                b->pcs[b->n++] = pc;
            return b->n >= 28 ? _URC_END_OF_STACK : _URC_NO_REASON;
        },
            &bt);
        for (int i = 0; i < bt.n; i++)
            LOG_CRITICAL("[CRASH] frame #{:02}: {}", i, describe(bt.pcs[i]));
    }
#endif
    logging::flush();
    signal(sig, SIG_DFL);
    raise(sig);
    return;
}

static void register_access_violation_handler(const AccessViolationHandler &handler) {
    access_violation_handler = handler;
    Dl_info self{};
    if (dladdr(reinterpret_cast<void *>(&signal_handler), &self) != 0)
        g_self_base = reinterpret_cast<uintptr_t>(self.dli_fbase);
    struct sigaction sa;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sa.sa_sigaction = signal_handler;
    if (sigaction(SIGSEGV, &sa, NULL) == -1) {
        LOG_CRITICAL("Failed to register an exception handler");
    }
    // SIGBUS: on macOS a PROT_NONE access raises it instead of SIGSEGV.
    // on Android an ARM64 atomic against non-cacheable memory raises it.
    // Handle it on both so it is logged and not silent.
    if (sigaction(SIGBUS, &sa, NULL) == -1) {
        LOG_CRITICAL("Failed to register an exception handler to SIGBUS");
    }
    if (sigaction(SIGABRT, &sa, NULL) == -1) {
        LOG_CRITICAL("Failed to register an exception handler to SIGABRT");
    }
    if (sigaction(SIGILL, &sa, NULL) == -1) {
        LOG_CRITICAL("Failed to register an exception handler to SIGILL");
    }
    if (sigaction(SIGTRAP, &sa, NULL) == -1) {
        LOG_CRITICAL("Failed to register an exception handler to SIGTRAP");
    }
}

bool test_arm64_atomics_on(void *ptr) {
#if defined(__ANDROID__) && defined(__aarch64__)
    volatile uint32_t *word = static_cast<volatile uint32_t *>(ptr);
    t_fault_probe_active = true;
    const int faulted = sigsetjmp(t_fault_probe_jmp, 1);
    if (faulted == 0) {
        __atomic_fetch_add(const_cast<uint32_t *>(word), 0u, __ATOMIC_SEQ_CST);
        uint32_t value, status;
        asm volatile(
            "1: ldaxr %w0, [%2]\n"
            "   stlxr %w1, %w0, [%2]\n"
            "   cbnz  %w1, 1b\n"
            : "=&r"(value), "=&r"(status)
            : "r"(word)
            : "memory");
    }
    t_fault_probe_active = false;
    if (faulted != 0)
        LOG_ERROR("ARM64 atomic probe faulted with signal {} on mapping at {}", faulted, ptr);
    return faulted == 0;
#else
    (void)ptr;
    return true;
#endif
}

#endif
