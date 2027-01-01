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

#define FORK_BUILD_SEQ 869
// Full per-seq change text lives in C:/Development/typeless/seq/seq-N/changes.txt (save_seq.sh snapshots).
// NOTE: MSVC caps a single string literal at 16380 chars (C2026) - NOT 64KB. Keep this well under that;
// full per-seq history is in C:/Development/typeless/seq/seq-N/changes.txt.
#define FORK_BUILD_CHANGES "seq-869: clean-up of seq-868 for the commit (Nick, Flip 2: \"that fixed it\"). The [SAVE] log lines are gone, with their checksum and the count of pages in GPU blocks. In his run the save after mission 1 had 35 of its 226 pages in GPU blocks: seq-867 would have ended the file at the first of them, seq-868 wrote all 923668 bytes and the next start read the same bytes back. What seq-868 changed stays as it was: everything a game writes into files (sceIoWrite, sceIoPwrite, sceAppUtilSaveDataDataSave, sceAppMgrSaveDataDataSave, slot information, safe memory) is first copied together page by page, a save that cannot be opened or written completely returns an error and the missing size as on a real Vita, and closing a file reports it when the last bytes do not fit. One log line stays, for a save that could not be written completely. No cache has to be cleared."
