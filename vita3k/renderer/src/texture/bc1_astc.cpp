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

// BC1 to ASTC 4x4 for GPUs that read ASTC but not BC1: 16 bytes a block instead of the 64 of RGBA8. The colours of an opaque block
// stay within 2 steps of 255 of what decompress_block_bc1 gives.

#include <renderer/functions.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>

namespace renderer::texture {

namespace {
constexpr uint32_t even_bits = 0x55555555;

uint32_t reverse_bits(uint32_t v) {
    v = ((v >> 1) & 0x55555555) | ((v & 0x55555555) << 1);
    v = ((v >> 2) & 0x33333333) | ((v & 0x33333333) << 2);
    v = ((v >> 4) & 0x0F0F0F0F) | ((v & 0x0F0F0F0F) << 4);
    v = ((v >> 8) & 0x00FF00FF) | ((v & 0x00FF00FF) << 8);
    return (v >> 16) | (v << 16);
}

struct Block {
    uint64_t low = 0;
    uint64_t high = 0;

    // value has no bits above count
    void put(uint32_t position, uint32_t count, uint64_t value) {
        if (position < 64) {
            low |= value << position;
            if (position + count > 64)
                high |= value >> (64 - position);
        } else {
            high |= value << (position - 64);
        }
    }
    // the weights are stored from the last bit of the block on, backwards
    void put_weights(uint32_t weights) {
        high |= static_cast<uint64_t>(reverse_bits(weights)) << 32;
    }
};

struct Color {
    uint8_t r, g, b;
    uint32_t sum() const { return r + g + b; }
};

Color expand_565(uint32_t c) {
    const uint32_t r = c >> 11, g = (c >> 5) & 63, b = c & 31;
    return { static_cast<uint8_t>((r << 3) | (r >> 2)), static_cast<uint8_t>((g << 2) | (g >> 4)), static_cast<uint8_t>((b << 3) | (b >> 2)) };
}

// the 8 bits that hold 5 digits of 0 to 2
uint32_t decode_trits(uint32_t t) {
    const auto bit = [](uint32_t v, uint32_t n) { return (v >> n) & 1; };
    uint32_t c, d0, d1, d2, d3, d4;
    if (((t >> 2) & 7) == 7) {
        c = (((t >> 5) & 7) << 2) | (t & 3);
        d3 = d4 = 2;
    } else {
        c = t & 31;
        const bool high = ((t >> 5) & 3) == 3;
        d4 = high ? 2 : bit(t, 7);
        d3 = high ? bit(t, 7) : (t >> 5) & 3;
    }
    if ((c & 3) == 3) {
        d2 = 2;
        d1 = bit(c, 4);
        d0 = (bit(c, 3) << 1) | (bit(c, 2) & ~bit(c, 3));
    } else if (((c >> 2) & 3) == 3) {
        d2 = d1 = 2;
        d0 = c & 3;
    } else {
        d2 = bit(c, 4);
        d1 = (c >> 2) & 3;
        d0 = (bit(c, 1) << 1) | (bit(c, 0) & ~bit(c, 1));
    }
    return d0 + 3 * d1 + 9 * d2 + 27 * d3 + 81 * d4;
}

// which of the two groups each texel of a 4x4 block belongs to: bit n is set for texels of group 1
uint16_t group_pattern(uint32_t seed) {
    seed += 1024;
    uint32_t h = seed;
    h ^= h >> 15;
    h -= h << 17;
    h += h << 7;
    h += h << 4;
    h ^= h >> 5;
    h += h << 16;
    h ^= h >> 7;
    h ^= h >> 3;
    h ^= h << 6;
    h ^= h >> 17;
    const uint32_t shift1 = (seed & 1) ? ((seed & 2) ? 4 : 5) : 5;
    const uint32_t shift2 = (seed & 1) ? 5 : ((seed & 2) ? 4 : 5);
    const auto factor = [&](uint32_t at, uint32_t shift) { const uint32_t v = (h >> at) & 15; return (v * v) >> shift; };
    const uint32_t ax = factor(0, shift1), ay = factor(4, shift2), bx = factor(8, shift1), by = factor(12, shift2);
    uint16_t pattern = 0;
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t x = (i & 3) * 2, y = (i >> 2) * 2;
        const uint32_t a = (ax * x + ay * y + (h >> 14)) & 63;
        const uint32_t b = (bx * x + by * y + (h >> 10)) & 63;
        if (a < b)
            pattern |= 1 << i;
    }
    return pattern;
}

// the 48 colour values that a digit of 0 to 2 and 4 bits can say
uint8_t value_of_48(uint32_t digit, uint32_t bits) {
    const uint32_t upper = bits >> 1;
    const uint32_t a = (bits & 1) ? 0x1FF : 0;
    const uint32_t t = (digit * 22 + ((upper << 6) | upper)) ^ a;
    return static_cast<uint8_t>((a & 0x80) | (t >> 2));
}

struct Tables {
    std::array<uint8_t, 243> trits;
    // digit << 4 | bits of the closest of the 48 values
    std::array<uint8_t, 256> closest_48;
    std::array<uint16_t, 1024> patterns;
    // by which texels are see-through: the seed of the pattern and the group they are in, 0xFFFF when not looked up yet
    std::array<std::atomic<uint16_t>, 65536> groupings;

    Tables() {
        for (uint32_t t = 256; t-- > 0;)
            trits[decode_trits(t)] = static_cast<uint8_t>(t);
        for (int value = 0; value < 256; value++) {
            int best = 256;
            for (uint32_t code = 0; code < 48; code++) {
                const int off = std::abs(value_of_48(code >> 4, code & 15) - value);
                if (off < best) {
                    best = off;
                    closest_48[value] = static_cast<uint8_t>(code);
                }
            }
        }
        for (uint32_t seed = 0; seed < 1024; seed++)
            patterns[seed] = group_pattern(seed);
        for (auto &grouping : groupings)
            grouping.store(0xFFFF, std::memory_order_relaxed);
    }

    // the pattern with all these texels in one group and as few others as possible in it
    uint16_t grouping_of(uint16_t see_through) {
        uint16_t found = groupings[see_through].load(std::memory_order_relaxed);
        if (found != 0xFFFF)
            return found;
        int fewest = 17;
        for (uint32_t seed = 0; seed < 1024; seed++) {
            for (uint32_t group = 0; group < 2; group++) {
                const uint16_t texels = group ? patterns[seed] : static_cast<uint16_t>(~patterns[seed]);
                if (see_through & ~texels)
                    continue;
                const int others = std::popcount(static_cast<uint16_t>(texels & ~see_through));
                if (others < fewest) {
                    fewest = others;
                    found = static_cast<uint16_t>((seed << 1) | group);
                }
            }
        }
        groupings[see_through].store(found, std::memory_order_relaxed);
        return found;
    }
};

Tables &tables() {
    static Tables instance;
    return instance;
}

// 16 weights of 0 to 2
uint32_t weights_of_3(const uint8_t *weights, const Tables &t) {
    const auto five = [&](int i) { return static_cast<uint32_t>(t.trits[weights[i] + 3 * weights[i + 1] + 9 * weights[i + 2] + 27 * weights[i + 3] + 81 * weights[i + 4]]); };
    return five(0) | (five(5) << 8) | (five(10) << 16) | (static_cast<uint32_t>(weights[15]) << 24);
}

constexpr uint32_t mode_4_weights = 0x42; // 4x4 weights of 2 bits
constexpr uint32_t mode_3_weights = 0x51; // 4x4 weights of 0 to 2
constexpr uint64_t rgb_ends = 8; // two RGB colours

void put_ends(Block &block, uint32_t position, const Color &from, const Color &to) {
    const uint64_t ends = from.r | (static_cast<uint64_t>(to.r) << 8) | (static_cast<uint64_t>(from.g) << 16) | (static_cast<uint64_t>(to.g) << 24) | (static_cast<uint64_t>(from.b) << 32) | (static_cast<uint64_t>(to.b) << 40);
    block.put(position, 48, ends);
}

// the texels between two colours that are all opaque
Block opaque_block(Color c0, Color c1, uint32_t indices, bool four_colors) {
    // ends whose first one is the brighter would be read as another kind of block
    const bool swapped = c0.sum() > c1.sum();
    if (swapped)
        std::swap(c0, c1);
    Block block;
    if (four_colors) {
        // 0, 1, 2, 3 are at 0, 3, 1 and 2 thirds
        const uint32_t low = indices & even_bits, high = (indices >> 1) & even_bits;
        const uint32_t thirds = (low ^ high) | (low << 1);
        block.low = mode_4_weights | (rgb_ends << 13);
        block.put_weights(swapped ? ~thirds : thirds);
    } else {
        static constexpr uint8_t halves[2][4] = { { 0, 2, 1, 0 }, { 2, 0, 1, 0 } };
        uint8_t weights[16];
        for (int i = 0; i < 16; i++)
            weights[i] = halves[swapped][(indices >> (2 * i)) & 3];
        block.low = mode_3_weights | (rgb_ends << 13);
        block.put_weights(weights_of_3(weights, tables()));
    }
    put_ends(block, 17, c0, c1);
    return block;
}

// One group of texels holds all see-through ones and at most one opaque colour, the other one the line between the two colours.
Block see_through_block(const Color &c0, const Color &c1, uint32_t indices, uint16_t see_through) {
    if (see_through == 0xFFFF)
        return { 0xFFFFFFFFFFFFFDFCull, 0 };
    Tables &t = tables();
    const uint16_t grouping = t.grouping_of(see_through);
    const uint32_t seed = grouping >> 1, group = grouping & 1;
    const uint16_t first_group = group ? t.patterns[seed] : static_cast<uint16_t>(~t.patterns[seed]);

    // the opaque colour most of the others in that group have
    int counts[3] = {};
    for (int i = 0; i < 16; i++)
        if ((first_group >> i) & ~(see_through >> i) & 1)
            counts[(indices >> (2 * i)) & 3]++;
    const int common = static_cast<int>(std::max_element(counts, counts + 3) - counts);
    const Color half{ static_cast<uint8_t>((c0.r + c1.r) / 2), static_cast<uint8_t>((c0.g + c1.g) / 2), static_cast<uint8_t>((c0.b + c1.b) / 2) };
    const Color opaque = common == 0 ? c0 : common == 1 ? c1
                                                        : half;

    // colours in 48 steps
    const auto stored = [&](uint8_t value) { const uint8_t code = t.closest_48[value]; return static_cast<uint32_t>(value_of_48(code >> 4, code & 15)); };
    const bool swapped = stored(c0.r) + stored(c0.g) + stored(c0.b) > stored(c1.r) + stored(c1.g) + stored(c1.b);
    const Color &from = swapped ? c1 : c0;
    const Color &to = swapped ? c0 : c1;
    // black and see-through at weight 0 (the colour times 0), the opaque colour at weight 2
    const uint8_t base_values[6] = { opaque.r, opaque.g, opaque.b, 0, 0, 255 };
    const uint8_t line_values[6] = { from.r, to.r, from.g, to.g, from.b, to.b };
    uint8_t codes[12];
    for (int i = 0; i < 6; i++) {
        codes[i + 6 * group] = t.closest_48[base_values[i]];
        codes[i + 6 * (1 - group)] = t.closest_48[line_values[i]];
    }

    Block block;
    block.low = mode_3_weights | (1u << 11) | (seed << 13);
    // both kinds of ends are of class 2: RGB times scale with alpha (10) and RGB (8). The last 2 bits are below the weights
    const uint32_t kinds[2] = { group == 0 ? 2u : 0u, group == 0 ? 0u : 2u };
    block.put(23, 6, 0b1110 | (kinds[0] << 4));
    block.put(100, 2, kinds[1]);
    uint32_t position = 29;
    for (int first = 0; first < 12; first += 5) {
        const int count = std::min(5, 12 - first);
        uint32_t number = 0, factor = 1;
        for (int i = 0; i < count; i++, factor *= 3)
            number += (codes[first + i] >> 4) * factor;
        const uint32_t digits = t.trits[number];
        static constexpr uint8_t digit_bits[5] = { 2, 2, 1, 2, 1 };
        uint32_t used = 0;
        for (int i = 0; i < count; i++) {
            block.put(position, 4, codes[first + i] & 15);
            block.put(position + 4, digit_bits[i], (digits >> used) & ((1u << digit_bits[i]) - 1));
            position += 4 + digit_bits[i];
            used += digit_bits[i];
        }
    }

    static constexpr uint8_t halves[2][4] = { { 0, 2, 1, 0 }, { 2, 0, 1, 0 } };
    uint8_t weights[16];
    for (int i = 0; i < 16; i++) {
        if ((first_group >> i) & 1)
            weights[i] = ((see_through >> i) & 1) ? 0 : 2;
        else
            weights[i] = halves[swapped][(indices >> (2 * i)) & 3];
    }
    block.put_weights(weights_of_3(weights, t));
    return block;
}
} // namespace

uint32_t count_see_through_bc1_blocks(const uint8_t *blocks, uint32_t count) {
    uint32_t see_through = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint16_t c0, c1;
        uint32_t indices;
        memcpy(&c0, blocks + i * 8, 2);
        memcpy(&c1, blocks + i * 8 + 2, 2);
        memcpy(&indices, blocks + i * 8 + 4, 4);
        see_through += (c0 <= c1) & ((indices & (indices >> 1) & even_bits) != 0);
    }
    return see_through;
}

void convert_bc1_to_astc(uint8_t *astc, const uint8_t *blocks, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint16_t c0, c1;
        uint32_t indices;
        memcpy(&c0, blocks + i * 8, 2);
        memcpy(&c1, blocks + i * 8 + 2, 2);
        memcpy(&indices, blocks + i * 8 + 4, 4);
        const uint32_t threes = indices & (indices >> 1) & even_bits;
        Block block;
        if (c0 > c1 || threes == 0) {
            block = opaque_block(expand_565(c0), expand_565(c1), indices, c0 > c1);
        } else {
            uint16_t see_through = 0;
            for (int texel = 0; texel < 16; texel++)
                see_through |= ((threes >> (2 * texel)) & 1) << texel;
            block = see_through_block(expand_565(c0), expand_565(c1), indices, see_through);
        }
        memcpy(astc + i * 16, &block.low, 8);
        memcpy(astc + i * 16 + 8, &block.high, 8);
    }
}

} // namespace renderer::texture
