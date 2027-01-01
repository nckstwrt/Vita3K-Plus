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

// FORK BUILD IDENTITY - stamped into every log at session start, on every platform.
//
// RULE (standing, Nick 2026-08-24): bump FORK_BUILD_SEQ and rewrite FORK_BUILD_CHANGES with
// EVERY functional or instrumentation change, in the same edit. A log must never again leave
// us guessing which build wrote it or whether a given fix/diagnostic is in it. When reading a
// log, the "FORK BUILD" line is the authority; a log without one predates seq 2 (2026-08-24).
//
// Only logging.cpp includes this, so a bump rebuilds one TU.

#define FORK_BUILD_SEQ 867
// Full per-seq change text lives in C:/Development/typeless/seq/seq-N/changes.txt (save_seq.sh snapshots).
// NOTE: MSVC caps a single string literal at 16380 chars (C2026) - NOT 64KB. Keep this well under that;
// full per-seq history is in C:/Development/typeless/seq/seq-N/changes.txt.
#define FORK_BUILD_CHANGES     "seq-867: Dead or Alive 5 lost the GPU on the S21 (Mali-G78) at its first 3D scene since seq-865 (freeze, then a crash). The kernel log shows a read at the first byte behind our copy of the 55 MB of graphics memory the game maps. Mali runs the vertex program on groups of four vertices, also on up to three behind the end of a mesh: what lies there gives bone numbers up to 255, and the bone tables of this game end the memory, therefore the read goes up to 12 KB past it. We left 4 KB there; since the small memory blocks of seq-865 nothing else lies behind the copy (phones under 6 GB have had that since seq-700: probably issue 209). Now every copy of game memory (Double Buffer, Page Table, Native Buffer) has 16 KB behind it. The shaders and their cache stay as they are. When the GPU is lost and its driver cannot tell the address, the log lists where each range of game memory is ([DEVLOSS] guest memory ... is at GPU address ...), to compare with the kernel log."






