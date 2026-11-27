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

#include <cpu/functions.h>
#include <kernel/state.h>

#include <ngs/modules/atrac9.h>
#include <ngs/state.h>
#include <ngs/system.h>
#include <util/lock_and_find.h>
#include <util/log.h>

#include <util/vector_utils.h>

#include <array>
#include <cstring>

namespace ngs {
Rack::Rack(System *mama, const Ptr<void> memspace, const uint32_t memspace_size)
    : MempoolObject(memspace, memspace_size)
    , system(mama) {}

System::System(const Ptr<void> memspace, const uint32_t memspace_size)
    : MempoolObject(memspace, memspace_size)
    , max_voices(0)
    , granularity(0)
    , sample_rate(0) {}

bool Patch::is_active() const {
    return output_sub_index != -1;
}

void VoiceInputManager::init(const uint32_t granularity, const uint16_t total_input) {
    inputs.resize(std::max<uint16_t>(1, total_input));

    for (auto &input : inputs) {
        // FLTP and maximum channel count
        input.resize(granularity * 8);
    }

    reset_inputs();
}

void VoiceInputManager::reset_inputs() {
    for (auto &input : inputs) {
        std::fill(input.begin(), input.end(), 0);
    }
}

VoiceInputManager::PCMInput *VoiceInputManager::get_input_buffer_queue(const int32_t index) {
    if (index >= inputs.size()) {
        return nullptr;
    }

    return &inputs[index];
}

int32_t VoiceInputManager::receive(const MemState &mem, ngs::Patch *patch, const VoiceProduct &product) {
    Voice *source = patch->source.get(mem);
    Voice *dest = patch->dest.get(mem);
    if (!source || !dest) {
        return -1;
    }

    PCMInput *input = get_input_buffer_queue(patch->dest_index);

    if (!input) {
        return -1;
    }

    float *dest_buffer = reinterpret_cast<float *>(input->data());
    const float *data_to_mix_in = reinterpret_cast<const float *>(product.data);

    float volume_matrix[2][2];
    memcpy(volume_matrix, patch->volume_matrix, sizeof(volume_matrix));

    // we always use stereo internally, so make sure not to add too many channels
    if (source->rack->channels_per_voice == 1) {
        volume_matrix[1][0] = 0.0f;
        volume_matrix[1][1] = 0.0f;
    }

    if (dest->rack->channels_per_voice == 1) {
        volume_matrix[0][1] = 0.0f;
        volume_matrix[1][1] = 0.0f;
    }

    // Try mixing, also with the use of this volume matrix
    // Dest is our voice to receive this data.
    for (int32_t k = 0; k < dest->rack->system->granularity; k++) {
        dest_buffer[k * 2] = std::clamp(dest_buffer[k * 2] + data_to_mix_in[k * 2] * volume_matrix[0][0]
                + data_to_mix_in[k * 2 + 1] * volume_matrix[1][0],
            -1.0f, 1.0f);
        dest_buffer[k * 2 + 1] = std::clamp(dest_buffer[k * 2 + 1] + data_to_mix_in[k * 2] * volume_matrix[0][1] + data_to_mix_in[k * 2 + 1] * volume_matrix[1][1], -1.0f, 1.0f);
    }

    return 0;
}

ModuleData::ModuleData()
    : callback(0)
    , user_data(0)
    , is_bypassed(false)
    , flags(0) {
}

SceNgsBufferInfo *ModuleData::lock_params(const MemState &mem) {
    const std::lock_guard<std::mutex> guard(*parent->voice_mutex);

    // Save a copy of previous set of data
    if (flags & PARAMS_LOCK) {
        return nullptr;
    }

    const uint8_t *current_data = info.data.cast<const uint8_t>().get(mem);
    last_info.resize(info.size);
    memcpy(last_info.data(), current_data, info.size);

    flags |= PARAMS_LOCK;

    return &info;
}

bool ModuleData::unlock_params(const MemState &mem) {
    const std::lock_guard<std::mutex> guard(*parent->voice_mutex);

    parent->rack->modules[index]->on_param_change(mem, *this);

    if (flags & PARAMS_LOCK) {
        flags &= ~PARAMS_LOCK;
        return true;
    }

    return false;
}

void ModuleData::invoke_callback(KernelState &kernel, const MemState &mem, const SceUID thread_id, const uint32_t reason1,
    const uint32_t reason2, Address reason_ptr) {
    return parent->invoke_callback(kernel, mem, thread_id, callback, user_data, parent->rack->modules[index]->module_id(),
        reason1, reason2, reason_ptr);
}

void Voice::init(Rack *mama) {
    rack = mama;
    state = VoiceState::VOICE_STATE_AVAILABLE;
    is_pending = false;
    is_paused = false;
    is_keyed_off = false;

    datas.resize(mama->modules.size());

    for (uint32_t i = 0; i < MAX_OUTPUT_PORT; i++)
        patches[i].resize(mama->patches_per_output);

    uint16_t input_count = 0;
    if (size_inputs_by_input_mixer_count) {
        for (const auto &module : mama->modules) {
            if (module && module->module_id() == input_mixer_module_id)
                input_count++;
        }
    }
    inputs.init(rack->system->granularity, std::max<uint16_t>(1, input_count));
    voice_mutex = std::make_unique<std::mutex>();
}

Ptr<Patch> Voice::patch(const MemState &mem, const int32_t index, int32_t subindex, int32_t dest_index, Ptr<Voice> source, Ptr<Voice> dest) {
    const std::lock_guard<std::mutex> guard(*voice_mutex);

    if (index >= MAX_OUTPUT_PORT) {
        // We don't have enough port for you!
        return {};
    }

    // Look if another patch has already been there
    if (subindex == -1) {
        for (int32_t i = 0; i < patches[index].size(); i++) {
            if (!patches[index][i] || (patches[index])[i].get(mem)->output_sub_index == -1) {
                subindex = i;
                break;
            }
        }
    }

    if (subindex >= patches[index].size()) {
        return {};
    }

    if (patches[index][subindex] && patches[index][subindex].get(mem)->output_sub_index != -1) {
        // You just hit an occupied subindex! You won't get to eat, stay in detention.
        return {};
    }

    if (!patches[index][subindex]) {
        // Create the patch incase it's not yet existed
        patches[index][subindex] = rack->alloc_and_init<Patch>(mem);
    }

    Patch *patch = patches[index][subindex].get(mem);

    patch->output_sub_index = subindex;
    patch->output_index = index;
    patch->dest_index = dest_index;
    patch->dest = dest;
    patch->source = source;

    // Initialize the matrix
    memset(patch->volume_matrix, 0, sizeof(patch->volume_matrix));
    if (default_patch_volume_is_unity) {
        patch->volume_matrix[0][0] = 1.0f;
        patch->volume_matrix[1][1] = 1.0f;
    }

    return patches[index][subindex];
}

bool Voice::remove_patch(const MemState &mem, const Ptr<Patch> patch) {
    if (!patch || !voice_mutex) {
        return false;
    }
    const std::lock_guard<std::mutex> guard(*voice_mutex);
    bool found = false;
    for (auto &patches_1 : patches) {
        if (std::ranges::contains(patches_1, patch)) {
            found = true;
            break;
        }
    }
    if (!found)
        return false;

    // Try to unroute. Free the destination index
    patch.get(mem)->output_sub_index = -1;

    return true;
}

ModuleData *Voice::module_storage(const uint32_t index) {
    if (index >= datas.size()) {
        return nullptr;
    }

    return &datas[index];
}

void Voice::transition(const MemState &mem, const VoiceState new_state) {
    const VoiceState old = state;
    state = new_state;

    for (size_t i = 0; i < datas.size(); i++) {
        rack->modules[i]->on_state_change(mem, datas[i], old);
    }
}

bool Voice::parse_params(const MemState &mem, const SceNgsModuleParamHeader *header) {
    ModuleData *storage = module_storage(header->module_id);

    if (!storage)
        return false;

    if (storage->flags & ModuleData::PARAMS_LOCK)
        return false;

    const auto *descr = reinterpret_cast<const SceNgsParamsDescriptor *>(header + 1);
    if (descr->size > storage->info.size)
        return false;

    memcpy(storage->info.data.get(mem), descr, descr->size);

    return true;
}

SceInt32 Voice::parse_params_block(const MemState &mem, const SceNgsModuleParamHeader *header, const SceUInt32 size) {
    const SceUInt8 *data = reinterpret_cast<const SceUInt8 *>(header);
    const SceUInt8 *data_end = data + size;

    SceInt32 num_error = 0;

    // after first loop, check if other module exist
    while (data < data_end) {
        if (!parse_params(mem, header))
            num_error++;

        // increment by the size of the header alone + the descriptor size
        data += sizeof(SceNgsModuleParamHeader) + reinterpret_cast<const SceNgsParamsDescriptor *>(header + 1)->size;

        // set new header for next module
        header = reinterpret_cast<const SceNgsModuleParamHeader *>(data);
    }

    return num_error;
}

bool Voice::set_preset(const MemState &mem, const SceNgsVoicePreset *preset) {
    // we ignore the name for now
    const uint8_t *data_origin = reinterpret_cast<const uint8_t *>(preset);

    if (preset->preset_data_offset) {
        const auto *preset_data = reinterpret_cast<const SceNgsModuleParamHeader *>(data_origin + preset->preset_data_offset);
        auto nb_errors = parse_params_block(mem, preset_data, preset->preset_data_size);
        if (nb_errors > 0)
            return false;
    }

    if (preset->bypass_flags_offset) {
        const auto *bypass_flags = reinterpret_cast<const SceUInt32 *>(data_origin + preset->bypass_flags_offset);
        // should we disable bypass on all modules first?
        for (SceUInt32 i = 0; i < preset->bypass_flags_nb; i++) {
            ModuleData *module_data = module_storage(*bypass_flags);
            if (!module_data)
                return false;
            module_data->is_bypassed = true;

            bypass_flags++;
        }
    }

    return true;
}

void Voice::invoke_callback(KernelState &kernel, const MemState &mem, const SceUID thread_id, Ptr<void> callback, Ptr<void> user_data,
    const uint32_t module_id, const uint32_t reason1, const uint32_t reason2, Address reason_ptr) {
    const SceNgsCallbackInfo info{
        Ptr<void>(this, mem), Ptr<void>(rack, mem), module_id, reason1, reason2, Ptr<void>(reason_ptr), user_data
    };
    ngs::invoke_callback(kernel, mem, thread_id, callback, info);
}

void invoke_callback(KernelState &kernel, const MemState &mem, const SceUID thread_id, Ptr<void> callback, const SceNgsCallbackInfo &info) {
    if (!callback) {
        return;
    }

    // the thread can be gone by the time a deferred callback runs
    const ThreadStatePtr thread = kernel.get_thread(thread_id);
    if (!thread) {
        return;
    }

    const Address callback_info_addr = stack_alloc(*thread->cpu, sizeof(SceNgsCallbackInfo));
    *Ptr<SceNgsCallbackInfo>(callback_info_addr).get(mem) = info;

    thread->run_callback(callback.address(), { callback_info_addr });
    stack_free(*thread->cpu, sizeof(SceNgsCallbackInfo));
}

SceNgsCallbackInfo Rack::release_callback_info(const MemState &mem) {
    SceNgsCallbackInfo info{};
    info.rack_handle = Ptr<void>(this, mem);
    info.userdata = user_data;
    return info;
}

uint32_t System::get_required_memspace_size(SceNgsSystemInitParams *parameters) {
    return sizeof(System);
}

uint32_t Rack::get_required_memspace_size(MemState &mem, const SceNgsRackDescription *description) {
    uint32_t buffer_size = 0;
    if (description->definition)
        // multiply by 2 because there are 2 copies of each buffer
        buffer_size = 2 * get_voice_definition_size(description->definition.get(mem));

    return sizeof(ngs::Rack) + description->voice_count * (sizeof(ngs::Voice) + buffer_size + description->patches_per_output * description->definition.get(mem)->output_count * sizeof(ngs::Patch));
}

uint32_t Rack::get_firmware_memspace_size(MemState &mem, const SceNgsRackDescription *description, const int32_t granularity) {
    struct PerVoice {
        uint16_t mono;
        uint16_t stereo;
        uint8_t outputs;
    };
    static constexpr std::array<PerVoice, static_cast<size_t>(BussType::BUSS_MAX)> per_voice_size{ {
        { 48, 48, 0 }, // BUSS_MASTER (plus 2 bytes per channel and sample)
        { 104, 104, 1 }, // BUSS_COMPRESSOR
        { 104, 104, 1 }, // BUSS_SIDE_CHAIN_COMPRESSOR
        { 176, 304, 1 }, // BUSS_DELAY
        { 80, 80, 1 }, // BUSS_DISTORTION
        { 140, 140, 1 }, // BUSS_ENVELOPE
        { 136, 224, 1 }, // BUSS_EQUALIZATION
        { 48, 48, 1 }, // BUSS_MIXER
        { 64, 64, 1 }, // BUSS_PAUSER
        { 60, 60, 1 }, // BUSS_PITCH_SHIFT
        { 124, 124, 1 }, // BUSS_REVERB
        { 276, 276, 2 }, // BUSS_SAS_EMULATION
        { 436, 580, 2 }, // BUSS_SIMPLE
        { 816, 1256, 4 }, // BUSS_ATRAC9
        { 448, 592, 2 }, // BUSS_SIMPLE_ATRAC9
        { 440, 556, 2 }, // BUSS_SCREAM
        { 452, 568, 2 }, // BUSS_SCREAM_ATRAC9
        { 804, 1244, 4 }, // BUSS_NORMAL_PLAYER
    } };
    const VoiceDefinition *definition = description->definition.get(mem);
    const PerVoice &entry = per_voice_size[static_cast<size_t>(definition->type)];
    const uint32_t channels = description->channels_per_voice == 2 ? 2 : 1;
    uint32_t per_voice = channels == 2 ? entry.stereo : entry.mono;
    if (definition->type == BussType::BUSS_MASTER)
        per_voice += 2 * channels * granularity;
    per_voice += description->patches_per_output * entry.outputs * (24 + 8 * channels);

    return align(896 + description->voice_count * per_voice, 256);
}

bool init(State &ngs, MemState &mem) {
    voice_definition_init(ngs, mem);

    return true;
}

void deinit(State &ngs, MemState &mem) {
    while (!ngs.systems.empty()) {
        release_system(ngs, mem, ngs.systems.back());
    }

    Atrac9Module::free_swr_contexts();

    ngs.definitions = Ptr<VoiceDefinition>(0);
}

bool init_system(State &ngs, MemState &mem, SceNgsSystemInitParams *parameters, Ptr<void> memspace, const uint32_t memspace_size) {
    pin_to_arena(mem, memspace.address(), memspace_size);
    // Reserve first memory allocation for our System struct
    System *sys = memspace.cast<System>().get(mem);
    sys = new (sys) System(memspace, memspace_size);

    sys->racks.resize(parameters->max_racks);

    sys->max_voices = parameters->max_voices;
    sys->granularity = parameters->granularity;
    sys->sample_rate = parameters->sample_rate;

    // Alloc first block for System struct
    if (!sys->alloc_raw(sizeof(System))) {
        return false;
    }

    ngs.systems.push_back(sys);
    return true;
}

void release_system(State &ngs, MemState &mem, System *system) {
    // this function assumes no ngs mutex is being held
    for (Rack *rack : system->racks) {
        if (!rack)
            continue;
        for (const auto &voice : rack->voices) {
            system->voice_scheduler.deque_voice(voice.get(mem));
            voice.get(mem)->~Voice();
        }
        const Address rack_memspace = rack->memspace.address();
        rack->~Rack();
        unpin_from_arena(mem, rack_memspace);
        free(mem, rack_memspace);
    }

    system->racks.clear();

    vector_utils::erase_first(ngs.systems, system);
    const Address memspace = system->memspace.address();
    system->~System();
    unpin_from_arena(mem, memspace);
}

Ptr<Rack> init_rack(State &ngs, MemState &mem, System *system, const SceNgsRackDescription *description) {
    const uint32_t size = Rack::get_required_memspace_size(mem, description);
    const Address memspace = alloc(mem, size, "NGS rack");
    if (!memspace)
        return {};
    std::memset(Ptr<uint8_t>(memspace).get(mem), 0, size);
    pin_to_arena(mem, memspace, size);
    Rack *rack = Ptr<Rack>(memspace).get(mem);
    rack = new (rack) Rack(system, Ptr<void>(memspace), size);

    // Alloc first block for Rack
    if (!rack->alloc<Rack>()) {
        return {};
    }

    if (description->definition)
        apply_voice_definition(description->definition.get(mem), rack->modules);
    else
        rack->modules.clear();

    // Initialize voice definition
    rack->channels_per_voice = description->channels_per_voice;
    rack->max_patches_per_input = description->max_patches_per_input;
    rack->patches_per_output = description->patches_per_output;
    rack->user_data = description->user_data;

    // Alloc spaces for voice
    rack->voices.resize(description->voice_count);
    LOG_DEBUG("[NGSLIFE] init_rack {} ({} voices)", fmt::ptr(rack), description->voice_count);
    rack->vdef = description->definition.get(mem);

    for (auto &voice : rack->voices) {
        voice = rack->alloc<Voice>();

        if (!voice) {
            return {};
        }

        Voice *v = voice.get(mem);
        new (v) Voice();
        v->init(rack);

        // Allocate parameter buffer info for each voice
        for (size_t i = 0; i < rack->modules.size(); i++) {
            v->datas[i].info.size = rack->modules[i]->get_buffer_parameter_size();
            v->datas[i].info.data = rack->alloc_raw(v->datas[i].info.size);
            // from the behavior of games, it looks like the other info buffer (there are two copies because of VoiceLock) is located right after the first
            // one, so copy this behavior, to avoid a game overwriting some important ngs struct
            rack->alloc_raw(v->datas[i].info.size);

            v->datas[i].parent = v;
            v->datas[i].index = static_cast<uint32_t>(i);
            rack->modules[i]->initialize_voice_data(v->datas[i]);
        }
    }

    system->racks.push_back(rack);

    return Ptr<Rack>(memspace);
}

void release_rack(State &ngs, MemState &mem, System *system, Rack *rack) {
    LOG_DEBUG("[NGSLIFE] release_rack {} ({} voices)", fmt::ptr(rack), rack ? rack->voices.size() : 0);
    // this function should only be called outside of ngs update and with the scheduler mutex acquired (except when releasing the system)
    if (!rack)
        return;

    // patches of other racks point at voices about to be destroyed
    for (Rack *source_rack : system->racks) {
        if (!source_rack || source_rack == rack)
            continue;

        for (const auto &voice : source_rack->voices) {
            Voice *source = voice.get(mem);
            if (!source)
                continue;

            const std::lock_guard<std::mutex> guard(*source->voice_mutex);
            for (const auto &output : source->patches) {
                for (const Ptr<Patch> &handle : output) {
                    Patch *patch = handle.get(mem);
                    const Voice *dest = patch ? patch->dest.get(mem) : nullptr;
                    if (dest && dest->rack == rack) {
                        patch->output_sub_index = -1;
                        patch->dest = Ptr<Voice>();
                        patch->dest_index = -1;
                    }
                }
            }
        }
    }

    // finished callbacks queued for voices about to be destroyed
    {
        std::queue<OperationPending> kept;
        auto &pending = system->voice_scheduler.operations_pending;
        for (; !pending.empty(); pending.pop()) {
            const OperationPending &op = pending.front();
            if (op.type != PendingType::VoiceFinished || op.finished_data.voice->rack != rack)
                kept.push(op);
        }
        pending.swap(kept);
    }

    // remove all queued voices
    for (const auto &voice : rack->voices) {
        Voice *v = voice.get(mem);
        system->voice_scheduler.deque_voice(voice.get(mem));
        // clean up host resources per voice before destroying
        for (size_t i = 0; i < rack->modules.size() && i < v->datas.size(); i++) {
            if (rack->modules[i])
                rack->modules[i]->cleanup_voice_state(v->datas[i]);
        }
        // no need to free the voice from the rack
        v->~Voice();
    }

    // remove from system
    vector_utils::erase_first(system->racks, rack);

    // free pointer memory
    const Address memspace = rack->memspace.address();
    rack->~Rack();
    unpin_from_arena(mem, memspace);
    free(mem, memspace);
}

Ptr<VoiceDefinition> get_voice_definition(State &ngs, MemState &mem, ngs::BussType type) {
    return ngs.definitions + static_cast<int>(type);
}
} // namespace ngs
