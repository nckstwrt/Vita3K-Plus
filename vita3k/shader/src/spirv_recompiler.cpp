// Vita3K emulator project
// Copyright (C) 2026 Vita3K team
// Copyright (c) 2002-2011 The ANGLE Project Authors.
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

#include <shader/spirv_recompiler.h>
#include <shader/uniform_block.h>
#include <shader/usse_disasm.h>
#include <shader/usse_program_analyzer.h>
#include <shader/usse_utilities.h>

#include <gxm/functions.h>
#include <gxm/types.h>
#include <shader/gxp_parser.h>
#include <shader/usse_translator_entry.h>
#include <shader/usse_translator_types.h>
#include <util/fs.h>
#include <util/log.h>
#include <util/overloaded.h>

#include <SPIRV/SpvBuilder.h>
#include <SPIRV/disassemble.h>
#include <spirv_glsl.hpp>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

static constexpr bool LOG_SHADER_CODE = false;
static constexpr bool DUMP_SPIRV_BINARIES = false;

using namespace shader::usse;

namespace shader {

// **************
// * Constants *
// **************

static constexpr int REG_PA_COUNT = 32 * 4;
static constexpr int REG_SA_COUNT = 32 * 4;
static constexpr int REG_I_COUNT = 3 * 4;
static constexpr int REG_TEMP_COUNT = 20 * 4;
static constexpr int REG_INDEX_COUNT = 2 * 4;
static constexpr int REG_PRED_COUNT = 4 * 4;
static constexpr int REG_O_COUNT = 20 * 4;

// **************
// * Prototypes *
// **************

static spv::Id get_type_fallback(spv::Builder &b);

// ******************
// * Helper structs *
// ******************

// Keeps track of current struct declaration
// TODO: Handle struct arrays and multiple struct instances.
//       The current (and the former) approach is quite naive, in that it assumes:
//           1) there is only one struct instance per declared struct
//           2) there are no struct array instances
struct StructDeclContext {
    std::string name;
    usse::RegisterBank reg_type = usse::RegisterBank::INVALID;
    std::vector<spv::Id> field_ids;
    std::vector<std::string> field_names; // count must be equal to `field_ids`
    bool is_interface_block{ false };

    bool empty() const { return name.empty(); }
    void clear() { *this = {}; }
};

// location of v_TexCoord0
constexpr int TEXCOORD_BASE_LOCATION = 4;

// TODO do we need this? This is made to avoid spir-v validation error regarding interface variables
struct VarToReg {
    spv::Id var;
    bool pa; // otherwise sa
    uint32_t offset;
    uint32_t size;
    DataType dtype;
    bool convert_to_float; // is the the an integer that has to be seen as a float?
    int32_t location = -1; // interface location (diagnostics)
};

struct TranslationState {
    std::string hash;
    spv::Id last_frag_data_id = spv::NoResult;
    spv::Id color_attachment_id = spv::NoResult;
    spv::Id color_attachment_raw_id = spv::NoResult;
    spv::Id mask_id = spv::NoResult;
    spv::Id frag_coord_id = spv::NoResult;
    spv::Id front_facing_id = spv::NoResult;
    spv::Id render_info_id = spv::NoResult;
    std::vector<VarToReg> var_to_regs;
    std::vector<spv::Id> interfaces;
    bool is_maskupdate = false;
    bool is_fragment = false;
    bool is_target_glsl = false;
    bool is_vulkan = false;
    spv::ImageFormat image_storage_format = spv::ImageFormat::ImageFormatUnknown;
    const Hints *hints = nullptr;
    spv::Id vertex_index_id = spv::NoResult;
};

struct VertexProgramOutputProperties {
    std::string name;
    std::uint32_t component_count{};
    std::uint32_t location{};
};
using VertexProgramOutputPropertiesMap = std::map<SceGxmVertexProgramOutputs, VertexProgramOutputProperties>;

// ******************************
// * Functions (implementation) *
// ******************************

static spv::Id create_array_if_needed(spv::Builder &b, const spv::Id param_id, const Input &input, const uint32_t explicit_array_size = 0) {
    // disabled
    return param_id;

    const auto array_size = explicit_array_size == 0 ? input.array_size : explicit_array_size;
    if (array_size > 1) {
        const auto array_size_id = b.makeUintConstant(array_size);
        return b.makeArrayType(param_id, array_size_id, 0);
    }
    return param_id;
}

static spv::Id get_type_basic(spv::Builder &b, const Input &input) {
    switch (input.type) {
        // clang-format off
    case DataType::C10:
    case DataType::F16:
    case DataType::F32:
         return b.makeFloatType(32);

    case DataType::UINT8:
    case DataType::UINT16:
    case DataType::UINT32:
        return b.makeUintType(32);

    case DataType::INT8:
    case DataType::INT16:
    case DataType::INT32:
        return b.makeIntType(32);

    // clang-format on
    default: {
        LOG_ERROR("Unsupported parameter type 0x{:0X} used in shader.", fmt::underlying(input.type));
        return get_type_fallback(b);
    }
    }
}

static spv::Id get_type_fallback(spv::Builder &b) {
    return b.makeFloatType(32);
}

static spv::Id get_type_scalar(spv::Builder &b, const Input &input) {
    spv::Id param_id = get_type_basic(b, input);
    param_id = create_array_if_needed(b, param_id, input);
    return param_id;
}

static spv::Id get_type_vector(spv::Builder &b, const Input &input) {
    if (input.component_count == 1) {
        return get_type_scalar(b, input);
    }
    spv::Id param_id = get_type_basic(b, input);
    param_id = b.makeVectorType(param_id, input.component_count);

    return param_id;
}

static spv::Id get_type_array(spv::Builder &b, const Input &input) {
    spv::Id param_id = get_type_basic(b, input);
    if (input.component_count > 1) {
        param_id = b.makeVectorType(param_id, input.component_count);
    }

    // TODO: Stride
    param_id = b.makeArrayType(param_id, b.makeUintConstant(input.array_size), 1);

    return param_id;
}

static const char *output_register_format_name(const SceGxmOutputRegisterFormat format) {
    switch (format) {
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED: return "DECLARED";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4: return "UCHAR4";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_CHAR4: return "CHAR4";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_USHORT2: return "USHORT2";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_SHORT2: return "SHORT2";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4: return "HALF4";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF2: return "HALF2";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_FLOAT2: return "FLOAT2";
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_FLOAT: return "FLOAT";
    default: return "?";
    }
}

static bool requested_format_packs_integer(const SceGxmOutputRegisterFormat format, DataType &packed) {
    switch (format) {
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4:
        packed = DataType::UINT8;
        return true;
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_CHAR4:
        packed = DataType::INT8;
        return true;
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_USHORT2:
        packed = DataType::UINT16;
        return true;
    case SCE_GXM_OUTPUT_REGISTER_FORMAT_SHORT2:
        packed = DataType::INT16;
        return true;
    default:
        return false;
    }
}

static DataType fragment_output_register_type(const SceGxmProgram &program, const Hints *hints, const std::string &hash, DataType *declared_out = nullptr, const bool log = true) {
    DataType declared = std::get<0>(shader::get_parameter_type_store_and_name(program.get_fragment_output_type()));
    if (declared == DataType::INT32 || declared == DataType::UINT32)
        declared = DataType::F32;
    if (declared_out)
        *declared_out = declared;

    const SceGxmOutputRegisterFormat requested = hints ? hints->output_register_format : SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED;
    DataType type = declared;
    DataType packed = declared;
    const char *why = "  [no packed format requested]";
    if (!program.is_native_color()) {
        why = "  [non-native: the patcher epilogue converts on hardware, the register holds the declared type]";
    } else if (program.writes_output_in_declared_format()) {
        why = "  [declared type kept: the patcher would convert, so the attachment converts here]";
    } else if (!is_float_data_type(declared)) {
        why = "  [integer declared type kept: the compiler already packed it]";
    } else if (requested_format_packs_integer(requested, packed)) {
        type = packed;
        why = "  [requested packed format applied; the body's last write to o0 decides at run time]";
    }

    if (gxm::LOG_FRAGOUT && log && requested != SCE_GXM_OUTPUT_REGISTER_FORMAT_DECLARED)
        LOG_INFO("[FRAGOUT] shader {}: declared output type {} x{}, patcher register format {}, flags 0x{:X} output_in_declared_format={} -> o0 read as data type {} (native_color={} frag_color={}){}",
            hash, static_cast<int>(program.get_fragment_output_type()), program.get_fragment_output_component_count(),
            output_register_format_name(requested), program.program_flags, program.writes_output_in_declared_format(), static_cast<int>(type),
            program.is_native_color(), program.is_frag_color_used(), why);

    return type;
}

// true when the decode differs from the declared type, i.e. the run-time o0 layout flag is needed
static bool fragment_output_uses_requested_format(const SceGxmProgram &program, const Hints *hints, const std::string &hash) {
    DataType declared = DataType::F32;
    return fragment_output_register_type(program, hints, hash, &declared, false) != declared;
}

static spv::Id get_param_type(spv::Builder &b, const Input &input) {
    switch (input.generic_type) {
    case GenericType::SCALER:
        return get_type_scalar(b, input);
    case GenericType::VECTOR:
        return get_type_vector(b, input);
    case GenericType::ARRAY:
        return get_type_array(b, input);
    default:
        return get_type_fallback(b);
    }
}

static spv::StorageClass reg_type_to_spv_storage_class(usse::RegisterBank reg_type) {
    switch (reg_type) {
    case usse::RegisterBank::TEMP:
        return spv::StorageClassPrivate;
    case usse::RegisterBank::PRIMATTR:
        return spv::StorageClassInput;
    case usse::RegisterBank::OUTPUT:
        return spv::StorageClassOutput;
    case usse::RegisterBank::SECATTR:
        return spv::StorageClassUniformConstant;
    case usse::RegisterBank::FPINTERNAL:
        return spv::StorageClassPrivate;

    case usse::RegisterBank::SPECIAL: break;
    case usse::RegisterBank::GLOBAL: break;
    case usse::RegisterBank::FPCONSTANT: break;
    case usse::RegisterBank::IMMEDIATE: break;
    case usse::RegisterBank::INDEX: break;
    case usse::RegisterBank::INDEXED1: break;
    case usse::RegisterBank::INDEXED2: break;

    case usse::RegisterBank::MAXIMUM:
    case usse::RegisterBank::INVALID:
    default:
        return spv::StorageClassMax;
    }

    LOG_WARN("Unsupported reg_type {}", static_cast<uint32_t>(reg_type));
    return spv::StorageClassMax;
}

static spv::Id create_param_sampler(spv::Builder &b, const std::string &name, const spv::Dim dim_type) {
    spv::Id sampled_type = b.makeFloatType(32);
    spv::Id image_type = b.makeImageType(sampled_type, dim_type, false, false, false, 1, spv::ImageFormatUnknown);
    spv::Id sampled_image_type = b.makeSampledImageType(image_type);
    return b.createVariable(spv::NoPrecision, spv::StorageClassUniformConstant, sampled_image_type, name.c_str());
}

static spv::Id create_input_variable(spv::Builder &b, SpirvShaderParameters &parameters, utils::SpirvUtilFunctions &utils, const FeatureState &features, const TranslationState &translation_state, const char *name, const RegisterBank bank, const std::uint32_t offset, spv::Id type, const std::uint32_t size, spv::Id force_id = spv::NoResult, DataType dtype = DataType::F32, bool convert_to_float = false) {
    uint32_t total_var_comp = size;
    spv::Id var = !force_id ? (b.createVariable(spv::NoPrecision, reg_type_to_spv_storage_class(bank), type, name)) : force_id;
    Operand dest;
    dest.bank = bank;
    dest.num = offset;
    dest.type = dtype;

    Imm4 dest_mask = 0b1111;

    auto get_dest_mask = [&]() {
        switch (total_var_comp) {
        case 1:
            dest_mask = 0b1;
            break;

        case 2:
            dest_mask = 0b11;
            break;

        case 3:
            dest_mask = 0b111;
            break;

        default:
            break;
        }
    };

    bool is_4th_component_1 = false;

    if (total_var_comp != 1 && b.isArrayType(b.getContainedTypeId(b.getTypeId(var)))) {
        spv::Id arr_type = b.getContainedTypeId(b.getTypeId(var));
        spv::Id comp_type = b.getContainedTypeId(arr_type);
        total_var_comp = b.getNumTypeComponents(comp_type);

        // Reget the mask
        get_dest_mask();

        for (auto i = 0; i < b.getNumTypeComponents(arr_type); i++) {
            spv::Id elm = b.createOp(spv::OpAccessChain, b.makePointer(spv::StorageClassInput, comp_type),
                { var, b.makeIntConstant(i) });
            utils::store(b, parameters, utils, features, dest, b.createLoad(elm, spv::NoPrecision), dest_mask, 0 + i * 4);
        }
    } else {
        get_dest_mask();

        if (!b.isConstant(var)) {
            if (b.isPointer(var))
                var = b.createLoad(var, spv::NoPrecision);
            var = utils::finalize(b, var, var, SWIZZLE_CHANNEL_4_DEFAULT, b.makeIntConstant(0), dest_mask);

            if (!features.support_rgb_attributes && !translation_state.is_fragment && dest_mask == 0b1111) {
                // if the vertex input was rgb, the alpha component must be set to 1,
                // however it will be set to whatever is in memory after the blue component
                for (const auto &attribute : *translation_state.hints->attributes) {
                    if (attribute.regIndex == offset) {
                        is_4th_component_1 = (attribute.componentCount == 3);
                        break;
                    }
                }
            }
        }

        if (is_integer_data_type(dest.type)) {
            if (b.isFloatType(utils::unwrap_type(b, b.getTypeId(var)))) {
                var = utils::convert_to_int(b, utils, var, dest.type, true);
            } else if (convert_to_float) {
                var = utils::convert_to_float(b, utils, var, dest.type, false);
                dest.type = (dest.type == DataType::INT32 || dest.type == DataType::UINT32) ? DataType::F32 : DataType::F16;
            }
        }

        if (is_4th_component_1) {
            // set the 4th component to 1, because it's what the shader is expecting it to be
            const spv::Id comp_type = utils::unwrap_type(b, b.getTypeId(var));
            const spv::Id one = utils::make_uniform_vector_from_type(b, comp_type, 1);
            var = b.createVectorInsertDynamic(var, b.getTypeId(var), one, b.makeUintConstant(3));
        }

        utils::store(b, parameters, utils, features, dest, var, dest_mask, 0);
    }

    return var;
}

static spv::Id create_builtin_sampler(spv::Builder &b, const FeatureState &features, TranslationState &translation_state, const std::string &name) {
    spv::Id sampled_type = b.makeFloatType(32);

    // 2 = storage image
    int sampled = 2;

    spv::ImageFormat format = translation_state.image_storage_format;
    if (name == "f_mask")
        // f_mask is always rgba8
        format = spv::ImageFormat::ImageFormatRgba8;

    // Only a fixed set of storage image formats is available without StorageImageExtendedFormats,
    // and translate_color_format can return three that are not in it. glslang does not add the
    // capability for us, so declaring the format without it produces a module that strict drivers refuse
    switch (format) {
    case spv::ImageFormat::ImageFormatRg32f:
    case spv::ImageFormat::ImageFormatRgb10A2:
    case spv::ImageFormat::ImageFormatR11fG11fB10f:
        b.addCapability(spv::CapabilityStorageImageExtendedFormats);
        break;
    default:
        break;
    }

    spv::Id image_type = b.makeImageType(sampled_type, spv::Dim2D, false, false, false, sampled, format);
    spv::Id sampler = b.createVariable(spv::NoPrecision, spv::StorageClassUniformConstant, image_type, name.c_str());

    return sampler;
}

static spv::Id create_builtin_sampler_for_raw(spv::Builder &b, const FeatureState &features, TranslationState &translation_state, const std::string &name) {
    spv::Id ui32 = b.makeUintType(32);
    int sampled = 2;
    spv::ImageFormat img_format = spv::ImageFormatRgba16ui;

    spv::Id image_type = b.makeImageType(ui32, spv::Dim2D, false, false, false, sampled, img_format);
    spv::Id sampler = b.createVariable(spv::NoPrecision, spv::StorageClassUniformConstant, image_type, name.c_str());

    return sampler;
}

// exact piecewise sRGB encode of a vec3: storage-image writes bypass the automatic
// conversion, and the display/sampler side decodes with the exact curve — a pow(1/2.2)
// approximation visibly lifts the darks (at 0.01 linear the error is about +35%)
static spv::Id srgb_encode_rgb(spv::Builder &b, utils::SpirvUtilFunctions &utils, spv::Id rgb) {
    const spv::Id f32 = b.makeFloatType(32);
    const spv::Id v3 = b.makeVectorType(f32, 3);
    const spv::Id bv3 = b.makeVectorType(b.makeBoolType(), 3);

    const spv::Id lo = b.createBinOp(spv::OpVectorTimesScalar, v3, rgb, b.makeFloatConstant(12.92f));
    spv::Id hi = b.createBuiltinCall(v3, utils.std_builtins, GLSLstd450Pow, { rgb, utils::make_uniform_vector_from_type(b, v3, 1.0f / 2.4f) });
    hi = b.createBinOp(spv::OpVectorTimesScalar, v3, hi, b.makeFloatConstant(1.055f));
    hi = b.createBinOp(spv::OpFSub, v3, hi, utils::make_uniform_vector_from_type(b, v3, 0.055f));
    const spv::Id cond = b.createBinOp(spv::OpFOrdLessThanEqual, bv3, rgb, utils::make_uniform_vector_from_type(b, v3, 0.0031308f));
    return b.createTriOp(spv::OpSelect, v3, cond, lo, hi);
}

// exact piecewise sRGB decode of a vec3 (inverse of the above, for storage-image reads)
static spv::Id srgb_decode_rgb(spv::Builder &b, utils::SpirvUtilFunctions &utils, spv::Id rgb) {
    const spv::Id f32 = b.makeFloatType(32);
    const spv::Id v3 = b.makeVectorType(f32, 3);
    const spv::Id bv3 = b.makeVectorType(b.makeBoolType(), 3);

    const spv::Id lo = b.createBinOp(spv::OpVectorTimesScalar, v3, rgb, b.makeFloatConstant(1.0f / 12.92f));
    spv::Id hi = b.createBinOp(spv::OpFAdd, v3, rgb, utils::make_uniform_vector_from_type(b, v3, 0.055f));
    hi = b.createBinOp(spv::OpVectorTimesScalar, v3, hi, b.makeFloatConstant(1.0f / 1.055f));
    hi = b.createBuiltinCall(v3, utils.std_builtins, GLSLstd450Pow, { hi, utils::make_uniform_vector_from_type(b, v3, 2.4f) });
    const spv::Id cond = b.createBinOp(spv::OpFOrdLessThanEqual, bv3, rgb, utils::make_uniform_vector_from_type(b, v3, 0.04045f));
    return b.createTriOp(spv::OpSelect, v3, cond, lo, hi);
}

static void create_fragment_inputs(spv::Builder &b, SpirvShaderParameters &parameters, utils::SpirvUtilFunctions &utils, const FeatureState &features, TranslationState &translation_state, NonDependentTextureQueryCallInfos &tex_query_infos, SamplerMap &samplers,
    const SceGxmProgram &program) {
    static const std::unordered_map<std::uint32_t, std::pair<std::string, std::uint32_t>> name_map = {
        { 0xD000, { "v_Position", 0 } },
        { 0xC000, { "v_Fog", 3 } },
        { 0xA000, { "v_Color0", 1 } },
        { 0xB000, { "v_Color1", 2 } },
        { 0x0, { "v_TexCoord0", 4 } },
        { 0x1000, { "v_TexCoord1", 5 } },
        { 0x2000, { "v_TexCoord2", 6 } },
        { 0x3000, { "v_TexCoord3", 7 } },
        { 0x4000, { "v_TexCoord4", 8 } },
        { 0x5000, { "v_TexCoord5", 9 } },
        { 0x6000, { "v_TexCoord6", 10 } },
        { 0x7000, { "v_TexCoord7", 11 } },
        { 0x8000, { "v_TexCoord8", 12 } },
        { 0x9000, { "v_TexCoord9", 13 } },
    };

    // Both vertex output and this struct should stay in a larger varying struct
    auto vertex_varyings_ptr = program.vertex_varyings();

    auto descriptor = vertex_varyings_ptr->frag_attribute_descriptor();

    std::uint32_t pa_offset = 0;
    std::uint32_t anon_tex_count = 0;

    const SceGxmProgramParameter *const gxp_parameters = program.program_parameters();

    // Store the coords
    std::array<shader::usse::Coord, 11> coords;

    spv::Id f32 = b.makeFloatType(32);
    spv::Id v4 = b.makeVectorType(f32, 4);

    spv::Id current_coord = b.createVariable(spv::NoPrecision, spv::StorageClassInput, v4, "gl_FragCoord");
    b.addDecoration(current_coord, spv::DecorationBuiltIn, spv::BuiltInFragCoord);

    translation_state.interfaces.push_back(current_coord);
    translation_state.frag_coord_id = current_coord;

    spv::Id front_facing_var = b.createVariable(spv::NoPrecision, spv::StorageClassInput, b.makeBoolType(), "gl_FrontFacing");
    b.addDecoration(front_facing_var, spv::DecorationBuiltIn, spv::BuiltInFrontFacing);
    translation_state.interfaces.push_back(front_facing_var);
    translation_state.front_facing_id = front_facing_var;

    // It may actually be total fragments input
    for (size_t i = 0; i < vertex_varyings_ptr->varyings_count; i++, descriptor++) {
        // 4 bit flag indicates a PA!
        if ((descriptor->attribute_info & 0x4000F000) != 0xF000) {
            std::uint32_t input_id = (descriptor->attribute_info & 0x4000F000);

            std::string pa_name;
            std::uint32_t pa_loc = 0;

            if (input_id & 0x40000000) {
                pa_name = "v_SpriteCoord";
            } else {
                pa_name = name_map.at(input_id).first;
                pa_loc = name_map.at(input_id).second;
            }

            std::string_view pa_type = "uchar";
            DataType pa_dtype = DataType::UINT8;

            uint32_t input_type = (descriptor->attribute_info & 0x30100000);

            if (input_type == 0x20000000) {
                pa_type = "half";
                pa_dtype = DataType::F16;
            } else if (input_type == 0x10000000) {
                pa_type = "fixed";
                pa_dtype = DataType::C10;
            } else if (input_type == 0x100000) {
                if (input_id == 0xA000 || input_id == 0xB000) {
                    pa_type = "float";
                    pa_dtype = DataType::F32;
                }
            } else if (input_id != 0xA000 && input_id != 0xB000) {
                pa_type = "float";
                pa_dtype = DataType::F32;
            }

            // Create PA Iterator SPIR-V variable
            const auto num_comp = ((descriptor->attribute_info >> 22) & 3) + 1;

            // Force this to 4. TODO: Don't
            // Reason is for compatibility between vertex and fragment. This is like an anti-crash when linking.
            // Fragment will only copy what it needed.
            const auto pa_iter_type = b.makeVectorType(b.makeFloatType(32), 4);
            const auto pa_iter_size = num_comp;
            spv::Id pa_iter_var = spv::NoResult;

            // TODO how about centroid?
            if (input_id == 0xD000) {
                pa_iter_var = b.createLoad(translation_state.frag_coord_id, spv::NoPrecision);

                // divide by the resolution multiplier
                spv::Id res_multiplier = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_res_multiplier) });
                res_multiplier = b.createLoad(res_multiplier, spv::NoPrecision);
                // don't change the z and w coords
                spv::Id one = b.makeFloatConstant(1.0f);
                res_multiplier = b.createCompositeConstruct(v4, { res_multiplier, res_multiplier, one, one });

                pa_iter_var = b.createBinOp(spv::OpFDiv, v4, pa_iter_var, res_multiplier);

                // a memory address computed from the position needs the centre of the guest pixel
                if (usse::get_dynamic_uniform_buffers(program) != 0) {
                    const spv::Id v2 = b.makeVectorType(f32, 2);
                    spv::Id guest_xy = b.createOp(spv::OpVectorShuffle, v2, { { true, pa_iter_var }, { true, pa_iter_var }, { false, 0 }, { false, 1 } });
                    guest_xy = b.createBuiltinCall(v2, utils.std_builtins, GLSLstd450Floor, { guest_xy });
                    guest_xy = b.createBinOp(spv::OpFAdd, v2, guest_xy, utils::make_uniform_vector_from_type(b, v2, 0.5f));
                    pa_iter_var = b.createOp(spv::OpVectorShuffle, v4, { { true, guest_xy }, { true, pa_iter_var }, { false, 0 }, { false, 1 }, { false, 4 }, { false, 5 } });
                }
            } else {
                // a texture coordinate gets its precision after the translation
                const bool is_texcoord = input_id <= 0x9000;
                spv::Decoration precision = (get_data_type_size(pa_dtype) < 4 && !is_texcoord && !features.force_full_precision) ? spv::DecorationRelaxedPrecision : spv::NoPrecision;
                pa_iter_var = b.createVariable(precision, spv::StorageClassInput, pa_iter_type, pa_name.c_str());
                b.addDecoration(pa_iter_var, spv::DecorationLocation, pa_loc);

                translation_state.interfaces.push_back(pa_iter_var);
            }

            translation_state.var_to_regs.push_back(
                { pa_iter_var,
                    true,
                    pa_offset,
                    pa_iter_size,
                    pa_dtype,
                    false,
                    // 0xD000 (frag coord) is a computed value, not an iterator fed by the vertex
                    (input_id == 0xD000) ? -1 : static_cast<int32_t>(pa_loc) });
            LOG_DEBUG("Iterator: pa{} = ({}{}) {}", pa_offset, pa_type, num_comp, pa_name);

            bool do_coord = false;

            if (input_id <= 0x9000) {
                input_id /= 0x1000;
                do_coord = true;
            } else if (input_id == 0xD000) {
                // Not sure, comment out for now
                // input_id = 10;
                // do_coord = true;
            }

            if (do_coord) {
                coords[input_id].first = pa_iter_var;
                coords[input_id].second = static_cast<int>(DataType::F32);
            }

            pa_offset += ((descriptor->size >> 4) & 3) + 1;
        }

        uint32_t tex_coord_index = (descriptor->attribute_info & 0x40F);

        // Process texture query variable (iterator), stored on a PA (primary attribute) register
        if (tex_coord_index != 0xF) {
            if (tex_coord_index == 0x400) {
                // Texcoord variable
                tex_coord_index = 10;
            }

            std::string tex_name = "";
            std::string_view sampling_type = "2D";
            spv::Dim dim_type = spv::Dim2D;
            const uint32_t sampler_resource_index = descriptor->resource_index;

            bool anonymous = false;

            for (std::uint32_t p = 0; p < program.parameter_count; p++) {
                const SceGxmProgramParameter &parameter = gxp_parameters[p];

                if (parameter.resource_index == sampler_resource_index && parameter.category == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
                    tex_name = gxp::parameter_name(parameter);

                    if (parameter.is_sampler_cube()) {
                        dim_type = spv::DimCube;
                        sampling_type = "CUBE";
                    }

                    break;
                }
            }

            if (tex_name.empty()) {
                // log only once
                LOG_INFO_ONCE("Sample symbol stripped, using anonymous name");

                anonymous = true;
                tex_name = fmt::format("anonymousTexture{}", anon_tex_count++);
            }

            const auto component_type = (descriptor->component_info >> 4) & 3;
            const auto swizzle_texcoord = (descriptor->attribute_info & 0x300);

            std::string_view component_type_str = "????";
            DataType store_type = DataType::F16;
            switch (component_type) {
            // 0 should be integral
            case 0: {
                component_type_str = "intX";
                store_type = DataType::UNK;
                break;
            }
            case 1: {
                // Maybe char?
                LOG_WARN("Unsupported texture component: {}", component_type);
                break;
            }
            case 2: {
                component_type_str = "half";
                store_type = DataType::F16;
                break;
            }
            case 3: {
                component_type_str = "float";
                store_type = DataType::F32;
                break;
            }
            default: {
                LOG_WARN("Unsupported texture component: {}", component_type);
                break;
            }
            }

            std::string_view swizzle_str = ".xy";
            std::string_view projecting;

            if (swizzle_texcoord != 0x100) {
                projecting = "proj";
            }

            int prod_pos = -1;

            if (swizzle_texcoord == 0x300) {
                swizzle_str = ".xyz";
                prod_pos = 2;
            } else if (swizzle_texcoord == 0x200) {
                swizzle_str = ".xyw";

                // Not really sure
                prod_pos = 3;
            }

            // Cube has no projection. 3 components are just for normal sampling
            if (dim_type == spv::DimCube) {
                prod_pos = -1;
            }

            std::string_view centroid_str;

            if ((descriptor->attribute_info & 0x10) == 0x10) {
                centroid_str = "_CENTROID";
            }

            uint32_t num_component = 4;

            if ((descriptor->component_info & 0x40) != 0x40) {
                num_component = 4;
            } /* else number of components = texture pixel component count. Too bad its not yet supported */

            std::string texcoord_name = (tex_coord_index == 10) ? "POINTCOORD" : ("TEXCOORD" + std::to_string(tex_coord_index));
            LOG_TRACE("pa{} = tex{}{}<{}{}>({}, {}{}{})", pa_offset, sampling_type, projecting,
                component_type_str, num_component, tex_name, texcoord_name, centroid_str, swizzle_str);

            std::string tex_query_var_name = "tex_query";
            tex_query_var_name += std::to_string(tex_coord_index);

            NonDependentTextureQueryCallInfo tex_query_info;
            tex_query_info.store_type = static_cast<int>(store_type);
            tex_query_info.dim = (dim_type == spv::Dim2D) ? 2 : 3;

            const SceGxmTextureFormat texture_format = translation_state.is_fragment ? translation_state.hints->fragment_textures[sampler_resource_index] : translation_state.hints->vertex_textures[sampler_resource_index];
            tex_query_info.component_type = get_texture_component_type(texture_format);
            tex_query_info.component_count = get_texture_component_count(texture_format);
            tex_query_info.x8u24 = gxm::get_base_format(texture_format) == SCE_GXM_TEXTURE_BASE_FORMAT_X8U24;

            // Size of this extra pa occupied
            // Force this to be PRIVATE
            const auto size = ((descriptor->size >> 6) & 3) + 1;

            constexpr bool derive_query_component_count_from_program = true;
            const DataType hint_type = tex_query_info.component_type;
            const uint8_t hint_count = tex_query_info.component_count;
            const bool program_pins_component_count = ((descriptor->component_info & 0x40) != 0x40);

            const DataType effective_store_type = (store_type == DataType::UNK) ? hint_type : store_type;
            uint32_t components_per_register = 0;
            switch (effective_store_type) {
            case DataType::F32:
            case DataType::UINT32:
            case DataType::INT32:
                components_per_register = 1;
                break;
            case DataType::F16:
            case DataType::UINT16:
            case DataType::INT16:
                components_per_register = 2;
                break;
            case DataType::UINT8:
            case DataType::INT8:
            case DataType::C10:
                components_per_register = 4;
                break;
            default:
                break;
            }

            constexpr bool use_derived_query_component_count = true;
            const char *count_source = " <- from hint";
            if (derive_query_component_count_from_program && components_per_register != 0) {
                const uint32_t from_regs = static_cast<uint32_t>(size) * components_per_register;
                uint8_t derived_count = 0;
                if (program_pins_component_count && num_component > 0) {
                    derived_count = static_cast<uint8_t>(std::min(from_regs, num_component));
                    count_source = " <- from program registers";
                } else if (hint_count > from_regs) {
                    derived_count = static_cast<uint8_t>(from_regs);
                    count_source = " <- hint clamped to program registers";
                }
                if (use_derived_query_component_count && derived_count != 0)
                    tex_query_info.store_component_count = derived_count;
                else if (derived_count != 0 && derived_count != hint_count)
                    LOG_WARN("[TEXQUERY] derived count {} differs from hint count {} (NOT applied this build){}",
                        derived_count, hint_count, count_source);
            }

            auto dt_name = [](DataType t) -> const char * {
                switch (t) {
                case DataType::INT8: return "I8";
                case DataType::INT16: return "I16";
                case DataType::INT32: return "I32";
                case DataType::C10: return "C10";
                case DataType::F16: return "F16";
                case DataType::F32: return "F32";
                case DataType::UINT8: return "U8";
                case DataType::UINT16: return "U16";
                case DataType::UINT32: return "U32";
                case DataType::O8: return "O8";
                default: return "UNK";
                }
            };
            constexpr bool log_texture_queries = false; // per shader compile; on for sample-layout work
            if (log_texture_queries)
                LOG_INFO("[TEXQUERY] {} tex={} sampler={} pa{} regs={} num_component={} pin={} "
                         "desc(attr=0x{:08X} size=0x{:08X} comp=0x{:08X}) component_type={} store={} | "
                         "hint fmt=0x{:08X} -> {}x{} | STORING {}x{}{}",
                    translation_state.is_fragment ? "FRAG" : "VERT", tex_name, sampler_resource_index,
                    pa_offset, size, num_component, program_pins_component_count,
                    descriptor->attribute_info, descriptor->size, descriptor->component_info,
                    component_type, dt_name(store_type),
                    static_cast<uint32_t>(texture_format), dt_name(hint_type), hint_count,
                    dt_name(effective_store_type),
                    tex_query_info.store_component_count ? tex_query_info.store_component_count : hint_count,
                    count_source);

            tex_query_info.dest_offset = pa_offset;

            tex_query_info.coord_index = tex_coord_index;
            tex_query_info.prod_pos = prod_pos;
            tex_query_info.sampler_index = sampler_resource_index;

            if (anonymous && !samplers.contains(sampler_resource_index)) {
                // Probably not gonna be used in future, just for non-dependent queries
                tex_query_info.sampler = create_param_sampler(b, (program.is_vertex() ? "vertTex_" : "fragTex_") + tex_name, dim_type);

                b.addDecoration(tex_query_info.sampler, spv::DecorationBinding, sampler_resource_index);
                if (translation_state.is_vulkan)
                    b.addDecoration(tex_query_info.sampler, spv::DecorationDescriptorSet, program.is_vertex() ? 2 : 3);
                samplers[sampler_resource_index] = { tex_query_info.sampler, sampler_resource_index, tex_query_info.component_type, tex_query_info.component_count, (dim_type == spv::DimCube), tex_query_info.x8u24 };
            } else {
                tex_query_info.sampler = samplers[sampler_resource_index].id;
            }

            if (store_type == DataType::F16)
                b.setPrecision(tex_query_info.sampler, spv::DecorationRelaxedPrecision);
            tex_query_infos.push_back(tex_query_info);

            pa_offset += size;
        }
    }

    for (auto &query_info : tex_query_infos) {
        if (coords[query_info.coord_index].first == spv::NoResult) {
            // Create an 'in' variable
            // TODO: this really right?
            std::string coord_name = "v_TexCoord";

            if (query_info.coord_index == 10) {
                coord_name = "gl_PointCoord";
            } else {
                coord_name += std::to_string(query_info.coord_index);
            }

            coords[query_info.coord_index].first = b.createVariable(spv::NoPrecision, spv::StorageClassInput,
                b.makeVectorType(b.makeFloatType(32), /*tex_coord_comp_count*/ query_info.coord_index == 10 ? 2 : 4), coord_name.c_str());

            if (query_info.coord_index == 10)
                b.addDecoration(coords[query_info.coord_index].first, spv::DecorationBuiltIn, spv::BuiltInPointCoord);
            else
                b.addDecoration(coords[query_info.coord_index].first, spv::DecorationLocation, TEXCOORD_BASE_LOCATION + query_info.coord_index);

            translation_state.interfaces.push_back(coords[query_info.coord_index].first);

            coords[query_info.coord_index].second = static_cast<int>(DataType::F32);
        }

        query_info.coord = coords[query_info.coord_index];
        if (query_info.coord_index < 10)
            utils.coord_inputs.set(TEXCOORD_BASE_LOCATION + query_info.coord_index);
    }

    if (features.use_mask_bit) {
        const spv::Id mask = create_builtin_sampler(b, features, translation_state, "f_mask");
        translation_state.mask_id = mask;

        if (translation_state.is_vulkan) {
            b.addDecoration(mask, spv::DecorationBinding, 1);
            b.addDecoration(mask, spv::DecorationDescriptorSet, 1);
        } else {
            b.addDecoration(mask, spv::DecorationBinding, MASK_TEXTURE_SLOT_IMAGE);
        }
    }

    if (program.is_frag_color_used()) {
        // There might be a chance that this shader also reads from OUTPUT bank. We will load last state frag data
        spv::Id source = spv::NoResult;

        Operand target_to_store;

        target_to_store.bank = RegisterBank::OUTPUT;
        target_to_store.num = 0;
        // the framebuffer value a blending program reads from o0 must be laid out the way its code expects
        target_to_store.type = fragment_output_register_type(program, translation_state.hints, translation_state.hash);

        if (gxm::get_base_format(translation_state.hints->color_format) == SCE_GXM_COLOR_BASE_FORMAT_F32F32 && vertex_varyings_ptr->output_comp_count > 2) {
            if (target_to_store.type == DataType::F16)
                target_to_store.type = DataType::F32;
        }

        spv::Decoration precision = (get_data_type_size(target_to_store.type) < 4 && !features.force_full_precision) ? spv::DecorationRelaxedPrecision : spv::NoPrecision;
        if (target_to_store.type == DataType::INT16 || target_to_store.type == DataType::UINT16)
            // a F16 cannot hold a INT16 or UINT16
            precision = spv::NoPrecision;

        const int read_one_channel = gxm::one_channel_source_component(translation_state.hints->color_format);
        auto store_source_result = [&](const bool direct_store = false) {
            if (source != spv::NoResult) {
                if (read_one_channel > 0 && b.getNumComponents(source) == 4) {
                    // a one-component image reads back (R, 0, 0, 1). The guest sees that value in its own channel and zero elsewhere
                    std::vector<spv::IdImmediate> operands{ { true, source }, { true, source } };
                    for (unsigned i = 0; i < 4; i++)
                        operands.push_back({ false, (static_cast<int>(i) == read_one_channel) ? 0u : 1u });
                    source = b.createOp(spv::OpVectorShuffle, b.getTypeId(source), operands);
                }
                if (!direct_store && !is_float_data_type(target_to_store.type)) {
                    source = utils::convert_to_int(b, utils, source, target_to_store.type, true);
                }

                utils::store(b, parameters, utils, features, target_to_store, source, 0b1111, 0);
                parameters.frag_color_out_regs = std::max<std::uint32_t>(parameters.frag_color_out_regs, static_cast<std::uint32_t>(get_data_type_size(target_to_store.type)));
            }
        };

        if (features.direct_fragcolor && (translation_state.is_vulkan || translation_state.is_target_glsl)) {
            // The GPU supports gl_LastFragData.
            // On Vulkan this is a subpass input, it is similar to gl_LastFragData (and should have the same speed on integrated GPUs)
            // This is not supported on OpenGL with SpirV
            const spv::Id image_type = b.makeImageType(f32, spv::DimSubpassData, false, false, false, 2, spv::ImageFormatUnknown);
            const spv::Id last_frag_data = b.createVariable(precision, spv::StorageClassUniformConstant, image_type, "last_frag_data");
            b.addDecoration(last_frag_data, spv::DecorationInputAttachmentIndex, 0);
            if (translation_state.is_vulkan) {
                b.addDecoration(last_frag_data, spv::DecorationBinding, 0);
                b.addDecoration(last_frag_data, spv::DecorationDescriptorSet, 1);
            }

            // we must read from the image at coordinates (0,0) (offset from the current pixel) to get the last pixel value
            spv::Id coord_0 = b.makeIntConstant(0);
            const spv::Id ivec2 = b.makeVectorType(b.makeIntType(32), 2);
            coord_0 = b.makeCompositeConstant(ivec2, { coord_0, coord_0 });

            if (translation_state.is_vulkan && translation_state.hints->raw_color_attachment_input) {
                const spv::Id raw_component_type = b.makeUintType(32);
                const spv::Id raw_image_type = b.makeImageType(raw_component_type, spv::DimSubpassData, false, false, false, 2, spv::ImageFormatUnknown);
                const spv::Id last_frag_data_raw = b.createVariable(spv::NoPrecision, spv::StorageClassUniformConstant, raw_image_type, "last_frag_data_rawUI");
                b.addDecoration(last_frag_data_raw, spv::DecorationInputAttachmentIndex, 1);
                b.addDecoration(last_frag_data_raw, spv::DecorationBinding, 2);
                b.addDecoration(last_frag_data_raw, spv::DecorationDescriptorSet, 1);

                const spv::Id use_raw_ptr = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_use_raw_image) });
                const spv::Id read_float_input = b.createBinOp(spv::OpFOrdLessThan, b.makeBoolType(), b.createLoad(use_raw_ptr, spv::NoPrecision), b.makeFloatConstant(0.5f));
                spv::Builder::If raw_cond_builder(read_float_input, spv::SelectionControlMaskNone, b);

                source = b.createOp(spv::OpImageRead, v4, { b.createLoad(last_frag_data, spv::NoPrecision), coord_0 });
                b.setPrecision(source, precision);
                store_source_result();

                raw_cond_builder.makeBeginElse();
                source = b.createOp(spv::OpImageRead, b.makeVectorType(raw_component_type, 4), { b.createLoad(last_frag_data_raw, spv::NoPrecision), coord_0 });
                target_to_store.type = DataType::UINT16;
                store_source_result(true);
                raw_cond_builder.makeEndIf();

                source = spv::NoResult;
            } else {
                source = b.createOp(spv::OpImageRead, v4, { b.createLoad(last_frag_data, spv::NoPrecision), coord_0 });
                b.setPrecision(source, precision);
            }

            translation_state.last_frag_data_id = last_frag_data;
        } else if (features.support_shader_interlock || features.support_texture_barrier) {
            spv::Block *const inputs_block = b.getBuildPoint();
            if (features.should_use_shader_interlock()) {
                spv::Block *load_block;
                parameters.load_frag_color = b.makeFunctionEntry(spv::NoPrecision, b.makeVoidType(), "load_frag_color", spv::LinkageTypeMax, {}, {}, &load_block);
            }

            // Create a global sampler, which is our color attachment
            spv::Id color_attachment = create_builtin_sampler(b, features, translation_state, "f_colorAttachment");
            b.addDecoration(color_attachment, spv::DecorationCoherent);
            b.setPrecision(color_attachment, precision);
            spv::Id color_attachment_raw = spv::NoResult;

            if (translation_state.is_vulkan) {
                b.addDecoration(color_attachment, spv::DecorationBinding, 0);
                b.addDecoration(color_attachment, spv::DecorationDescriptorSet, 1);
            } else {
                b.addDecoration(color_attachment, spv::DecorationBinding, COLOR_ATTACHMENT_TEXTURE_SLOT_IMAGE);
            }
            translation_state.color_attachment_id = color_attachment;

            spv::Id i32 = b.makeIntegerType(32, true);
            current_coord = b.createUnaryOp(spv::OpConvertFToS, b.makeVectorType(i32, 4), b.createLoad(current_coord, spv::NoPrecision));
            current_coord = b.createOp(spv::OpVectorShuffle, b.makeVectorType(i32, 2), { { true, current_coord }, { true, current_coord }, { false, 0 }, { false, 1 } });

            if (features.preserve_f16_nan_as_u16) {
                spv::Id uiv4 = b.makeVectorType(b.makeUintType(32), 4);

                color_attachment_raw = create_builtin_sampler_for_raw(b, features, translation_state, "f_colorAttachment_rawUI");
                b.addDecoration(color_attachment_raw, spv::DecorationCoherent);
                if (translation_state.is_vulkan) {
                    b.addDecoration(color_attachment_raw, spv::DecorationBinding, 2);
                    b.addDecoration(color_attachment_raw, spv::DecorationDescriptorSet, 1);
                } else {
                    b.addDecoration(color_attachment_raw, spv::DecorationBinding, COLOR_ATTACHMENT_RAW_TEXTURE_SLOT_IMAGE);
                }
                translation_state.color_attachment_raw_id = color_attachment_raw;

                spv::Id load_normal_ptr = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_use_raw_image) });
                spv::Id load_normal_cond = b.createBinOp(spv::OpFOrdLessThan, b.makeBoolType(), b.createLoad(load_normal_ptr, spv::NoPrecision), b.makeFloatConstant(0.5f));
                spv::Builder::If cond_builder(load_normal_cond, spv::SelectionControlMaskNone, b);

                source = b.createOp(spv::OpImageRead, v4, { b.createLoad(color_attachment, spv::NoPrecision), current_coord });

                if (translation_state.is_vulkan) {
                    // storage-image reads bypass the automatic sRGB decoding: linearize
                    // manually when the surface is gamma-corrected, like the write side does
                    // (otherwise every programmable-blending cycle gamma-pumps towards white)
                    const spv::Id old_source = source;
                    spv::Builder::If srgb_cond_builder(parameters.is_srgb_constant, spv::SelectionControlMaskNone, b);

                    const spv::Id f32 = b.makeFloatType(32);
                    const spv::Id v3 = b.makeVectorType(f32, 3);
                    spv::Id rgb = b.createOp(spv::OpVectorShuffle, v3, { { true, source }, { true, source }, { false, 0 }, { false, 1 }, { false, 2 } });
                    rgb = srgb_decode_rgb(b, utils, rgb);
                    source = b.createOp(spv::OpVectorShuffle, v4, { { true, rgb }, { true, source }, { false, 0 }, { false, 1 }, { false, 2 }, { false, 6 } });
                    store_source_result();

                    srgb_cond_builder.makeBeginElse();
                    source = old_source;
                    store_source_result();
                    srgb_cond_builder.makeEndIf();
                } else {
                    store_source_result();
                }

                cond_builder.makeBeginElse();
                color_attachment = color_attachment_raw;
                source = b.createOp(spv::OpImageRead, uiv4, { b.createLoad(color_attachment, spv::NoPrecision), current_coord });
                target_to_store.type = DataType::UINT16;
                store_source_result(true);
                cond_builder.makeEndIf();

                // Generated here already, so empty it out to prevent further gen
                source = spv::NoResult;
            } else {
                source = b.createOp(spv::OpImageRead, v4, { b.createLoad(color_attachment, spv::NoPrecision), current_coord });
                b.setPrecision(source, precision);

                if (translation_state.is_vulkan) {
                    const spv::Id old_source = source;
                    // if (is_srgb)
                    spv::Builder::If cond_builder(parameters.is_srgb_constant, spv::SelectionControlMaskNone, b);

                    // perform the exact sRGB decoding (storage-image reads bypass the automatic one)
                    const spv::Id v3 = b.makeVectorType(f32, 3);
                    spv::Id rgb = b.createOp(spv::OpVectorShuffle, v3, { { true, source }, { true, source }, { false, 0 }, { false, 1 }, { false, 2 } });
                    rgb = srgb_decode_rgb(b, utils, rgb);
                    b.setPrecision(rgb, precision);
                    source = b.createOp(spv::OpVectorShuffle, v4, { { true, rgb }, { true, source }, { false, 0 }, { false, 1 }, { false, 2 }, { false, 6 } });

                    store_source_result();

                    // else (no shader gamma correction, nothing to do)
                    cond_builder.makeBeginElse();
                    source = old_source;
                    store_source_result();
                    cond_builder.makeEndIf();
                    source = 0;
                }
            }

            if (parameters.load_frag_color) {
                store_source_result();
                source = spv::NoResult;
                b.makeReturn(false);
                b.setBuildPoint(inputs_block);
            }
        } else {
            // Try to initialize outs[0] to some nice value. In case the GPU has garbage data for our shader
            spv::Id v4 = b.makeVectorType(b.makeFloatType(32), 4);
            spv::Id rezero = b.makeFloatConstant(0.0f);
            source = b.makeCompositeConstant(v4, { rezero, rezero, rezero, rezero });
        }

        store_source_result();
    }

    parameters.frag_input_pa_regs = pa_offset;
}

// For uniform buffer resigned in registers
static void copy_uniform_block_to_register(spv::Builder &builder, spv::Id sa_bank, spv::Id block, spv::Id ite, const int start, const int count) {
    int start_in_vec4_granularity = start / 4;
    const int vec4_count = count / 4;

    utils::make_for_loop(builder, ite, builder.makeIntConstant(0), builder.makeIntConstant(vec4_count), [&]() {
        spv::Id to_copy = utils::create_access_chain(builder, spv::StorageClassStorageBuffer, block, { builder.createLoad(ite, spv::NoPrecision) });
        to_copy = builder.createLoad(to_copy, spv::NoPrecision);
        const spv::Id ite_loaded = builder.createLoad(ite, spv::NoPrecision);
        const spv::Id ite_type = builder.getTypeId(ite_loaded);
        spv::Id dest = utils::create_access_chain(builder, spv::StorageClassPrivate, sa_bank, { builder.createBinOp(spv::OpIAdd, ite_type, ite_loaded, builder.makeIntConstant(start_in_vec4_granularity)) });
        spv::Id dest_friend = spv::NoResult;

        if (start % 4 == 0) {
            builder.createStore(to_copy, dest);
        } else {
            dest_friend = utils::create_access_chain(builder, spv::StorageClassPrivate, sa_bank, { builder.createBinOp(spv::OpIAdd, ite_type, ite_loaded, builder.makeIntConstant(start_in_vec4_granularity + 1)) });

            std::vector<spv::Id> ops_copy_1 = { builder.createLoad(dest, spv::NoPrecision), to_copy };
            std::vector<spv::Id> ops_copy_2 = { builder.createLoad(dest_friend, spv::NoPrecision), to_copy };

            for (int i = 0; i < start % 4; i++) {
                ops_copy_1.push_back(i);
                ops_copy_2.push_back(4 + (4 - start % 4) + i);
            }

            for (int i = 0; i < (4 - start % 4); i++) {
                ops_copy_1.push_back(4 + i);
                ops_copy_2.push_back((start % 4) + i);
            }

            to_copy = builder.createOp(spv::OpVectorShuffle, builder.getTypeId(to_copy), ops_copy_1);
            spv::Id to_copy_2 = builder.createOp(spv::OpVectorShuffle, builder.getTypeId(to_copy), ops_copy_2);

            builder.createStore(to_copy, dest);
            builder.createStore(to_copy_2, dest_friend);
        }
    });

    for (int i = 0; i < count % 4; i++) {
        const spv::Id source = utils::create_access_chain(builder, spv::StorageClassStorageBuffer, block, { builder.makeIntConstant(vec4_count), builder.makeIntConstant(i) });
        const int reg = start + vec4_count * 4 + i;
        const spv::Id dest = utils::create_access_chain(builder, spv::StorageClassPrivate, sa_bank, { builder.makeIntConstant(reg / 4), builder.makeIntConstant(reg % 4) });
        builder.createStore(builder.createLoad(source, spv::NoPrecision), dest);
    }
}

static SpirvShaderParameters create_parameters(spv::Builder &b, const SceGxmProgram &program, utils::SpirvUtilFunctions &utils,
    const FeatureState &features, TranslationState &translation_state, SceGxmProgramType program_type, NonDependentTextureQueryCallInfos &texture_queries) {
    SpirvShaderParameters spv_params = {};
    const SceGxmProgramParameter *const gxp_parameters = program.program_parameters();

    // Make array type. TODO: Make length configurable
    spv::Id f32_type = b.makeFloatType(32);
    spv::Id i32_type = b.makeIntType(32);
    spv::Id b_type = b.makeBoolType();

    spv::Id f32_v4_type = b.makeVectorType(f32_type, 4);
    spv::Id pa_arr_type = b.makeArrayType(f32_v4_type, b.makeIntConstant(REG_PA_COUNT / 4), 0);
    spv::Id sa_arr_type = b.makeArrayType(f32_v4_type, b.makeIntConstant(REG_SA_COUNT / 4), 0);
    spv::Id i_arr_type = b.makeArrayType(f32_v4_type, b.makeIntConstant(REG_I_COUNT / 4), 0);
    const int temp_reg_words = std::min(512, std::max<int>(REG_TEMP_COUNT, (static_cast<int>(program.temp_reg_count1) + 3) & ~3));
    spv::Id temp_arr_type = b.makeArrayType(f32_v4_type, b.makeIntConstant(temp_reg_words / 4), 0);
    spv::Id index_arr_type = b.makeArrayType(i32_type, b.makeIntConstant(REG_INDEX_COUNT / 4), 0);
    spv::Id pred_arr_type = b.makeArrayType(b_type, b.makeIntConstant(REG_PRED_COUNT / 4), 0);
    spv::Id o_arr_type = b.makeArrayType(f32_v4_type, b.makeIntConstant(REG_O_COUNT / 4), 0);

    // Create register banks
    spv_params.ins = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, pa_arr_type, "pa", b.makeNullConstant(pa_arr_type));
    spv_params.uniforms = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, sa_arr_type, "sa", b.makeNullConstant(sa_arr_type));
    spv_params.internals = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, i_arr_type, "internals", b.makeNullConstant(i_arr_type));
    spv_params.temps = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, temp_arr_type, "r", b.makeNullConstant(temp_arr_type));
    spv_params.predicates = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, pred_arr_type, "p", b.makeNullConstant(pred_arr_type));
    spv_params.indexes = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, index_arr_type, "idx", b.makeNullConstant(index_arr_type));
    spv_params.outs = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, o_arr_type, "outs", b.makeNullConstant(o_arr_type));

    SamplerMap samplers;

    spv::Id ite_copy = b.createVariable(spv::NoPrecision, spv::StorageClassFunction, i32_type, "i");

    using literal_pair = std::pair<std::uint32_t, spv::Id>;

    std::vector<literal_pair> literal_pairs;

    const auto program_input = shader::get_program_input(program);

    std::map<int, int> buffer_bases;
    std::map<int, std::uint32_t> buffer_sizes;

    auto convert_buffer_idx_to_host = [](int idx) {
        if (idx < SCE_GXM_MAX_UNIFORM_BUFFERS)
            return idx + SCE_GXM_UNIFORM_BUFFER_OFFSET;
        return SCE_GXM_DEFAULT_UNIFORM_BUFFER_CONTAINER_INDEX;
    };

    for (const auto &buffer : program_input.uniform_buffers) {
        if (buffer.index >= SCE_GXM_REAL_MAX_UNIFORM_BUFFER)
            continue;

        const auto buffer_size = (buffer.size + 3) / 4;
        buffer_sizes.emplace(convert_buffer_idx_to_host(buffer.index), buffer_size);
    }

    const uint16_t buffer_count = buffer_sizes.empty() ? 0 : (buffer_sizes.rbegin()->first + 1);
    const uint16_t texture_count = std::bit_width(gxp::get_textures_used(program).to_ulong());

    int last_base = 0;
    int total_members = 0;

    if (!features.enable_memory_mapping && !buffer_sizes.empty()) {
        std::vector<spv::Id> buffer_container_member_types;
        const bool is_vert = (program_type == SceGxmProgramType::Vertex);

        for (auto &[buffer_index, buffer_size] : buffer_sizes) {
            SpirvUniformBufferInfo buffer_info;
            buffer_info.base = last_base;
            buffer_info.size = buffer_size * 16;
            buffer_info.index_in_container = total_members++;

            buffer_bases.emplace(buffer_index, last_base);
            spv_params.buffers.emplace(buffer_index, buffer_info);

            last_base += buffer_size * 16;

            spv::Id buffer_type_arr = b.makeArrayType(f32_v4_type, b.makeIntConstant(buffer_size), 16);
            b.addDecoration(buffer_type_arr, spv::DecorationArrayStride, 16);

            buffer_container_member_types.push_back(buffer_type_arr);
        }

        spv::Id buffer_container_type = b.makeStructType(buffer_container_member_types,
            is_vert ? "vertexDataType" : "fragmentDataType");

        b.addDecoration(buffer_container_type, spv::DecorationBlock);
        if (translation_state.is_target_glsl) {
            b.addDecoration(buffer_container_type, spv::DecorationGLSLShared);
        }

        spv_params.buffer_container = b.createVariable(spv::NoPrecision, spv::StorageClassStorageBuffer, buffer_container_type,
            is_vert ? "vertexData" : "fragmentData");

        b.addDecoration(spv_params.buffer_container, spv::DecorationRestrict);
        b.addDecoration(spv_params.buffer_container, spv::DecorationNonWritable);
        const int ssbo_binding = (is_vert ? 0 : 1) + (translation_state.is_vulkan ? 2 : 0);
        b.addDecoration(spv_params.buffer_container, spv::DecorationBinding, ssbo_binding);
        if (translation_state.is_vulkan)
            b.addDecoration(spv_params.buffer_container, spv::DecorationDescriptorSet, 0);

        for (auto &[index, buffer] : spv_params.buffers) {
            const std::string member_name = fmt::format("buffer{}", index);
            b.addMemberDecoration(buffer_container_type, buffer.index_in_container, spv::DecorationOffset, buffer.base);
            b.addMemberName(buffer_container_type, buffer.index_in_container, member_name.c_str());
        }
    }

    const spv::Id f32 = b.makeFloatType(32);
    const spv::Id v4 = b.makeVectorType(f32, 4);
    const spv::Id u32 = b.makeUintType(32);
    const spv::Id uvec2 = b.makeVectorType(u32, 2);
    const spv::Id vec2 = b.makeVectorType(f32, 2);
    uint16_t table_entries = RenderFragUniformBlockExtended::get_table_entries(buffer_count, features.pad_buffer_address_table);
    if (translation_state.is_vulkan && features.enable_memory_mapping && usse::derives_depth_from_memory(program)) {
        spv_params.upscaled_table = table_entries;
        table_entries += upscaled_table_entries(static_cast<uint16_t>(buffer_count));
    }
    spv::Id buffer_addresses_type = 0;
    if (buffer_count > 0) {
        buffer_addresses_type = b.makeArrayType(uvec2, b.makeUintConstant(table_entries), 0);
        // we are using the standard layout, so only an 8-bytes stride
        b.addDecoration(buffer_addresses_type, spv::DecorationArrayStride, 8);
    }
    spv::Id viewport_fields_type = 0;
    if (texture_count > 0) {
        viewport_fields_type = b.makeArrayType(vec2, b.makeUintConstant(texture_count), 0);
        // we are using the standard layout, so only an 8-bytes stride
        b.addDecoration(viewport_fields_type, spv::DecorationArrayStride, 8);
    }

    spv::Id render_buf_type;
    int curr_field_id = 0;

    const uint16_t uniform_buffer_count = features.enable_memory_mapping ? buffer_count : 0;
    const uint16_t uniform_table_entries = features.enable_memory_mapping ? table_entries : 0;
    const uint16_t uniform_texture_count = features.use_texture_viewport ? texture_count : 0;
    const uint16_t literal_count = literals_in_draw_data(program, features);
    spv::Id literals_type = 0;
    if (literal_count > 0) {
        literals_type = b.makeArrayType(v4, b.makeUintConstant((literal_count + 3) / 4), 16);
        b.addDecoration(literals_type, spv::DecorationArrayStride, 16);
    }

    spv_params.buffer_count = uniform_buffer_count;

    if (program_type == SceGxmProgramType::Vertex) {
        // Create the default reg uniform buffer
        std::vector<spv::Id> uniform_composition = { v4, f32, f32, f32, f32, f32, f32 };
        if (uniform_buffer_count > 0)
            uniform_composition.push_back(buffer_addresses_type);
        if (uniform_texture_count > 0) {
            uniform_composition.push_back(viewport_fields_type);
            uniform_composition.push_back(viewport_fields_type);
        }
        if (literal_count > 0)
            uniform_composition.push_back(literals_type);

        render_buf_type = b.makeStructType(uniform_composition, "GxmRenderVertBufferBlock");
        b.addDecoration(render_buf_type, spv::DecorationBlock);
        if (translation_state.is_target_glsl)
            b.addDecoration(render_buf_type, spv::DecorationGLSLShared);

#define ADD_VERT_UNIFORM_MEMBER(name)                                                                                                             \
    curr_field_id++;                                                                                                                              \
    b.addMemberDecoration(render_buf_type, VERT_UNIFORM_##name, spv::DecorationOffset, static_cast<int>(offsetof(RenderVertUniformBlock, name))); \
    b.addMemberName(render_buf_type, VERT_UNIFORM_##name, #name)

        ADD_VERT_UNIFORM_MEMBER(viewport_flip);
        ADD_VERT_UNIFORM_MEMBER(viewport_flag);
        ADD_VERT_UNIFORM_MEMBER(screen_width);
        ADD_VERT_UNIFORM_MEMBER(screen_height);
        ADD_VERT_UNIFORM_MEMBER(z_offset);
        ADD_VERT_UNIFORM_MEMBER(z_scale);
        ADD_VERT_UNIFORM_MEMBER(far_clip);

#undef ADD_VERT_UNIFORM_MEMBER
#define ADD_EXT_UNIFORM_MEMBER(name)                                                                                                                                                 \
    spv_params.name##_id = curr_field_id;                                                                                                                                            \
    b.addMemberDecoration(render_buf_type, curr_field_id, spv::DecorationOffset, RenderVertUniformBlockExtended::get_##name##_offset(uniform_table_entries, uniform_texture_count)); \
    b.addMemberName(render_buf_type, curr_field_id++, #name)

        if (uniform_buffer_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(buffer_addresses);
        }
        if (uniform_texture_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(viewport_ratio);
            ADD_EXT_UNIFORM_MEMBER(viewport_offset);
        }
        if (literal_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(literals);
        }

#undef ADD_EXT_UNIFORM_MEMBER

        translation_state.render_info_id = b.createVariable(spv::NoPrecision, spv::StorageClassUniform, render_buf_type, "renderVertInfo");

        b.addDecoration(translation_state.render_info_id, spv::DecorationBinding, translation_state.is_vulkan ? 0 : 2);
        if (translation_state.is_vulkan)
            b.addDecoration(translation_state.render_info_id, spv::DecorationDescriptorSet, 0);
    }

    if (program_type == SceGxmProgramType::Fragment) {
        std::vector<spv::Id> uniform_composition = { f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32 };
        if (uniform_buffer_count > 0)
            uniform_composition.push_back(buffer_addresses_type);
        if (uniform_texture_count > 0) {
            uniform_composition.push_back(viewport_fields_type);
            uniform_composition.push_back(viewport_fields_type);
        }
        if (literal_count > 0)
            uniform_composition.push_back(literals_type);

        render_buf_type = b.makeStructType(uniform_composition, "GxmRenderFragBufferBlock");

        b.addDecoration(render_buf_type, spv::DecorationBlock);
        if (translation_state.is_target_glsl)
            b.addDecoration(render_buf_type, spv::DecorationGLSLShared);

#define ADD_FRAG_UNIFORM_MEMBER(name)                                                                                                             \
    curr_field_id++;                                                                                                                              \
    b.addMemberDecoration(render_buf_type, FRAG_UNIFORM_##name, spv::DecorationOffset, static_cast<int>(offsetof(RenderFragUniformBlock, name))); \
    b.addMemberName(render_buf_type, FRAG_UNIFORM_##name, #name)

        ADD_FRAG_UNIFORM_MEMBER(back_disabled);
        ADD_FRAG_UNIFORM_MEMBER(front_disabled);
        ADD_FRAG_UNIFORM_MEMBER(writing_mask);
        ADD_FRAG_UNIFORM_MEMBER(use_raw_image);
        ADD_FRAG_UNIFORM_MEMBER(res_multiplier);
        ADD_FRAG_UNIFORM_MEMBER(cast_sampler_mask);
        ADD_FRAG_UNIFORM_MEMBER(cast_phase_mask);
        ADD_FRAG_UNIFORM_MEMBER(inv_frag_width);
        ADD_FRAG_UNIFORM_MEMBER(inv_frag_height);
        ADD_FRAG_UNIFORM_MEMBER(raw_cast_mask);
        ADD_FRAG_UNIFORM_MEMBER(iterator_written_mask);
        ADD_FRAG_UNIFORM_MEMBER(color_write_mask);

#undef ADD_FRAG_UNIFORM_MEMBER
        // the resolution multiplier does not require a high precision
        b.addMemberDecoration(render_buf_type, FRAG_UNIFORM_res_multiplier, spv::DecorationRelaxedPrecision);

#define ADD_EXT_UNIFORM_MEMBER(name)                                                                                                                                                 \
    spv_params.name##_id = curr_field_id;                                                                                                                                            \
    b.addMemberDecoration(render_buf_type, curr_field_id, spv::DecorationOffset, RenderFragUniformBlockExtended::get_##name##_offset(uniform_table_entries, uniform_texture_count)); \
    b.addMemberName(render_buf_type, curr_field_id++, #name)

        if (uniform_buffer_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(buffer_addresses);
        }
        if (uniform_texture_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(viewport_ratio);
            ADD_EXT_UNIFORM_MEMBER(viewport_offset);
        }
        if (literal_count > 0) {
            ADD_EXT_UNIFORM_MEMBER(literals);
        }

#undef ADD_EXT_UNIFORM_MEMBER

        translation_state.render_info_id = b.createVariable(spv::NoPrecision, spv::StorageClassUniform, render_buf_type, "renderFragInfo");

        b.addDecoration(translation_state.render_info_id, spv::DecorationBinding, translation_state.is_vulkan ? 1 : 3);
        if (translation_state.is_vulkan)
            b.addDecoration(translation_state.render_info_id, spv::DecorationDescriptorSet, 0);

        if (program.is_frag_color_used() && features.should_use_shader_interlock() && translation_state.is_vulkan) {
            // specialization constant for shader interlock:
            // layout (constant_id = GAMMA_CORRECTION_SPECIALIZATION_ID) const bool is_srgb = false;
            spv_params.is_srgb_constant = b.makeBoolConstant(false, true);
            b.addDecoration(spv_params.is_srgb_constant, spv::DecorationSpecId, (int)GAMMA_CORRECTION_SPECIALIZATION_ID);
            b.addName(spv_params.is_srgb_constant, "is_srgb");
        }

        if (translation_state.is_vulkan && uses_depth_mirror(program, features)) {
            spv_params.depth_func_constant = b.makeUintConstant(7, true);
            b.addDecoration(spv_params.depth_func_constant, spv::DecorationSpecId, (int)DEPTH_MIRROR_FUNC_SPECIALIZATION_ID);
            b.addName(spv_params.depth_func_constant, "depth_func");
            spv_params.depth_write_constant = b.makeBoolConstant(false, true);
            b.addDecoration(spv_params.depth_write_constant, spv::DecorationSpecId, (int)DEPTH_MIRROR_WRITE_SPECIALIZATION_ID);
            b.addName(spv_params.depth_write_constant, "depth_write");

            const spv::Id u32 = b.makeUintType(32);
            const spv::Id depth_array = b.makeRuntimeArray(f32);
            b.addDecoration(depth_array, spv::DecorationArrayStride, 4);
            const spv::Id mirror_type = b.makeStructType({ u32, u32, depth_array }, "DepthMirror");
            b.addDecoration(mirror_type, spv::DecorationBlock);
            b.addMemberDecoration(mirror_type, 0, spv::DecorationOffset, 0);
            b.addMemberDecoration(mirror_type, 1, spv::DecorationOffset, 4);
            b.addMemberDecoration(mirror_type, 2, spv::DecorationOffset, 16);
            b.addMemberName(mirror_type, 0, "width");
            b.addMemberName(mirror_type, 1, "height");
            b.addMemberName(mirror_type, 2, "depth");
            b.addExtension("SPV_KHR_storage_buffer_storage_class");
            spv_params.depth_mirror_id = b.createVariable(spv::NoPrecision, spv::StorageClassStorageBuffer, mirror_type, "depth_mirror");
            b.addDecoration(spv_params.depth_mirror_id, spv::DecorationCoherent);
            b.addDecoration(spv_params.depth_mirror_id, spv::DecorationDescriptorSet, 1);
            b.addDecoration(spv_params.depth_mirror_id, spv::DecorationBinding, 3);
        }

        if (translation_state.is_vulkan) {
            spv_params.has_surface_casts_constant = b.makeBoolConstant(false, true);
            b.addDecoration(spv_params.has_surface_casts_constant, spv::DecorationSpecId, (int)SURFACE_CAST_SPECIALIZATION_ID);
            b.addName(spv_params.has_surface_casts_constant, "has_surface_casts");
        }
    }

    spv_params.render_info_id = translation_state.render_info_id;

    const bool keep_constant_blocks = features.read_indexed_constants_from_buffer && spv_params.upscaled_table == 0;
    const uint32_t stored_buffers = usse::get_written_uniform_buffers(program);
    for (const auto &buffer : program_input.uniform_buffers) {
        // a block starting past the SA bank has no registers to fill
        if (buffer.index >= SCE_GXM_REAL_MAX_UNIFORM_BUFFER || buffer.reg_start_offset >= REG_SA_COUNT)
            continue;

        int host_idx = convert_buffer_idx_to_host(buffer.index);
        if (buffer.reg_block_size > 0) {
            const uint32_t copy_size = std::min(buffer.reg_block_size, REG_SA_COUNT - buffer.reg_start_offset);
            if (features.enable_memory_mapping) {
                Operand dest{
                    .num = static_cast<uint16_t>(buffer.reg_start_offset),
                    .bank = RegisterBank::SECATTR,
                    .type = DataType::F32,
                };
                usse::utils::buffer_address_access(b, spv_params, utils, features, dest, 0, b.makeIntConstant(0), sizeof(uint32_t), copy_size, host_idx);
                if (keep_constant_blocks && !(stored_buffers & (1u << host_idx))) {
                    spv_params.constant_blocks.push_back({ static_cast<int>(buffer.reg_start_offset), static_cast<int>(copy_size), host_idx });
                    for (uint32_t i = 0; i < copy_size; i++)
                        utils.written_constants.reset(buffer.reg_start_offset + i);
                }
            } else {
                const auto spv_buffer = utils::create_access_chain(b, spv::StorageClassStorageBuffer, spv_params.buffer_container,
                    { b.makeIntConstant(spv_params.buffers.at(host_idx).index_in_container) });
                copy_uniform_block_to_register(b, spv_params.uniforms, spv_buffer, ite_copy, buffer.reg_start_offset, copy_size);
            }
        }
    }

    const auto add_var_to_reg = [&](const Input &input, const std::string &name, std::uint16_t semantic, bool pa, bool regformat, std::int32_t location, std::uint32_t index) {
        spv::Id param_type = get_param_type(b, input);
        const int type_size = get_data_type_size(input.type);
        DataType input_type = input.type;

        if (!features.support_scaled_attribute_formats
            && (input_type == DataType::F32 || input_type == DataType::F16)) {
            // find the matching attribute
            SceGxmAttributeFormat format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
            for (const auto &attribute : *translation_state.hints->attributes) {
                if (attribute.regIndex == index) {
                    format = static_cast<SceGxmAttributeFormat>(attribute.format);
                }
            }

            // is it a scaled attribute (get the sign at the same time)
            bool is_signed = false;
            bool is_scaled;
            switch (format) {
            case SCE_GXM_ATTRIBUTE_FORMAT_S8:
            case SCE_GXM_ATTRIBUTE_FORMAT_S16:
                is_signed = true;
                [[fallthrough]];
            case SCE_GXM_ATTRIBUTE_FORMAT_U8:
            case SCE_GXM_ATTRIBUTE_FORMAT_U16:
                is_scaled = true;
                break;

            default:
                is_scaled = false;
            }

            if (is_scaled) {
                // the input is an integer and not a float
                // modify the types accordingly
                if (input_type == DataType::F16)
                    input_type = is_signed ? DataType::INT16 : DataType::UINT16;
                else
                    input_type = is_signed ? DataType::INT32 : DataType::UINT32;
                param_type = is_signed ? b.makeIntType(32) : b.makeUintType(32);
                if (input.generic_type == GenericType::VECTOR)
                    param_type = utils::make_vector_or_scalar_type(b, param_type, input.component_count);
            }
        }

        spv::Id var;
        VarToReg var_to_reg = {};
        var_to_reg.pa = pa;
        var_to_reg.offset = input.offset;
        var_to_reg.convert_to_float = (input_type != input.type);
        if (regformat) {
            DataType unsigned_matching_type;
            if (type_size == 1)
                unsigned_matching_type = DataType::UINT8;
            else if (type_size == 2)
                unsigned_matching_type = DataType::UINT16;
            else
                unsigned_matching_type = DataType::UINT32;

            int num_comp = input.array_size * input.component_count;
            if (input.type == DataType::C10)
                // this is 10-bit and not 8-bit
                num_comp = (num_comp * 10 + 7) / 8;

            spv::Id type;
            if (num_comp > 4) {
                // a matrix is being sent, pack everything into an array of vec4
                const int num_vec4 = (num_comp + 3) / 4;
                type = b.makeArrayType(b.makeVectorType(u32, 4), b.makeUintConstant(num_vec4), 0);
            } else {
                type = utils::make_vector_or_scalar_type(b, u32, num_comp);
            }
            var = b.createVariable(spv::NoPrecision, spv::StorageClassInput, type, name.c_str());

            var_to_reg.size = num_comp;
            var_to_reg.dtype = unsigned_matching_type;
        } else {
            var = b.createVariable(spv::NoPrecision, spv::StorageClassInput, param_type, name.c_str());

            var_to_reg.size = input.array_size * input.component_count;
            var_to_reg.dtype = input_type;
        }

        var_to_reg.var = var;
        var_to_reg.location = location;
        translation_state.var_to_regs.push_back(var_to_reg);

        switch (semantic) {
        case SCE_GXM_PARAMETER_SEMANTIC_INDEX:
            if (translation_state.is_vulkan) {
                b.addDecoration(var, spv::DecorationBuiltIn, spv::BuiltInVertexIndex);
                translation_state.vertex_index_id = var;
            } else
                b.addDecoration(var, spv::DecorationBuiltIn, spv::BuiltInVertexId);
            break;

        case SCE_GXM_PARAMETER_SEMANTIC_INSTANCE:
            if (translation_state.is_vulkan)
                // InstanceIndex = InstanceId - BaseInstance, but BaseInstance is always 0 for gxm
                b.addDecoration(var, spv::DecorationBuiltIn, spv::BuiltInInstanceIndex);
            else
                b.addDecoration(var, spv::DecorationBuiltIn, spv::BuiltInInstanceId);
            break;

        default:
            if (location != -1) {
                b.addDecoration(var, spv::DecorationLocation, location);
            }
        }

        translation_state.interfaces.push_back(var);
    };

    for (const auto &sampler : program_input.samplers) {
        const auto sampler_spv_var = create_param_sampler(b, (program.is_vertex() ? "vertTex_" : "fragTex_") + sampler.name, (sampler.is_cube ? spv::DimCube : spv::Dim2D));
        const SceGxmTextureFormat texture_format = translation_state.is_fragment ? translation_state.hints->fragment_textures[sampler.index] : translation_state.hints->vertex_textures[sampler.index];
        samplers[sampler.index] = {
            sampler_spv_var,
            sampler.index,
            get_texture_component_type(texture_format),
            get_texture_component_count(texture_format),
            sampler.is_cube,
            gxm::get_base_format(texture_format) == SCE_GXM_TEXTURE_BASE_FORMAT_X8U24
        };

        if (translation_state.is_vulkan) {
            b.addDecoration(sampler_spv_var, spv::DecorationBinding, sampler.index);
            b.addDecoration(sampler_spv_var, spv::DecorationDescriptorSet, program.is_vertex() ? 2 : 3);
        } else {
            // Prefer smaller slot index for fragments since they are gonna be used frequently.
            b.addDecoration(sampler_spv_var, spv::DecorationBinding, sampler.index + (program.is_vertex() ? SCE_GXM_MAX_TEXTURE_UNITS : 0));
        }
    }

    // Log parameters
    for (size_t i = 0; i < program.parameter_count; ++i) {
        const SceGxmProgramParameter &parameter = gxp_parameters[i];
        if (parameter.category == SCE_GXM_PARAMETER_CATEGORY_UNIFORM || parameter.category == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) {
            bool is_uniform = parameter.category == SCE_GXM_PARAMETER_CATEGORY_UNIFORM;
            std::string var_name = gxp::parameter_name(parameter);

            auto container = gxp::get_container_by_index(program, parameter.container_index);
            std::uint32_t offset = parameter.resource_index;

            if (container && is_uniform) {
                offset = container->base_sa_offset + parameter.resource_index;
            }

            const auto [store_type, param_type_name] = shader::get_parameter_type_store_and_name(parameter.type);
            std::string param_log = fmt::format("[{} + {}] {}a{} = ({}{}) {}",
                gxp::get_container_name(parameter.container_index), parameter.resource_index,
                is_uniform ? "s" : "p", offset, param_type_name, parameter.component_count, var_name);

            if (parameter.array_size > 1) {
                param_log += fmt::format("[{}]", parameter.array_size);
            }

            LOG_DEBUG(param_log);
        }
    }

    // create thread buffer if it is being used
    if (program.thread_buffer_count > 0) {
        // there are 4 cores, each having 4 pipelines, assume the thread buffer is evenly divided
        // between all of them and each pipeline only does things in its segment
        const uint32_t size_in_f32 = program.thread_buffer_count / (4 * 4 * sizeof(float));
        spv_params.thread_buffer_f32_count = size_in_f32;
        spv::Id thread_buffer = b.makeArrayType(f32, b.makeUintConstant(size_in_f32), sizeof(float));

        spv_params.thread_buffer = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, thread_buffer, "thread_buffer");
    }

    int next_literal = 0;
    spv::Id literal_vec = 0;
    const auto load_literal = [&]() {
        const int i = next_literal++;
        if (i % 4 == 0)
            literal_vec = b.createLoad(utils::create_access_chain(b, spv::StorageClassUniform, spv_params.render_info_id, { b.makeIntConstant(spv_params.literals_id), b.makeIntConstant(i / 4) }), spv::NoPrecision);
        return b.createCompositeExtract(literal_vec, f32, i % 4);
    };

    int32_t in_fcount_allocated = 0;
    const bool has_texture_buffer = program.texture_buffer_count > 0;

    for (const auto &input : program_input.inputs) {
        std::visit(overloaded{
                       [&](const LiteralInputSource &s) {
                           literal_pairs.emplace_back(input.offset, literal_count > 0 ? load_literal() : b.makeFloatConstant(s.data));
                           // Pair sort automatically sort offset for us
                           std::sort(literal_pairs.begin(), literal_pairs.end());
                       },
                       [&](const UniformBufferInputSource &s) {
                           if (s.index == SCE_GXM_TEXTURE_BUFFER) {
                               spv_params.texture_buffer_sa_offset = input.offset;
                               spv_params.texture_buffer_base = s.base;
                           } else if (s.index == SCE_GXM_LITERAL_BUFFER) {
                               spv_params.literal_buffer_sa_offset = input.offset;
                               spv_params.literal_buffer_base = s.base;
                           } else if (s.index == SCE_GXM_THREAD_BUFFER) {
                               spv_params.thread_buffer_sa_offset = input.offset;
                               spv_params.thread_buffer_base = s.base;
                           } else {
                               Operand reg;
                               reg.bank = RegisterBank::SECATTR;
                               reg.num = input.offset;
                               reg.type = DataType::INT32;
                               uint32_t base;

                               int index = convert_buffer_idx_to_host(s.index);

                               if (features.enable_memory_mapping) {
                                   // encode the index in the upper 4 bits
                                   base = (index << 28) + s.base;
                               } else {
                                   base = buffer_bases[index] + s.base;
                               }
                               utils::store(b, spv_params, utils, features, reg, b.makeIntConstant(base), 0b1, 0);
                           }
                       },
                       [&](const DependentSamplerInputSource &s) {
                           const auto &spv_sampler = samplers.at(s.index);
                           spv_params.samplers.emplace(input.offset, spv_sampler);

                           if (has_texture_buffer && s.layout_position == 0) {
                               // store the index in the first texture register to track it
                               Operand reg;
                               reg.bank = RegisterBank::SECATTR;
                               reg.num = input.offset;
                               reg.type = DataType::INT32;
                               utils::store(b, spv_params, utils, features, reg, b.makeIntConstant(s.index), 0b1, 0);
                           }
                       },
                       [&](const AttributeInputSource &s) {
                           add_var_to_reg(input, s.name, s.semantic, true, s.regformat, in_fcount_allocated / 4, s.index);
                           in_fcount_allocated += ((input.array_size * input.component_count + 3) / 4 * 4);
                       } },
            input.source);
    }

    if (has_texture_buffer) {
        // we need to get an access to all the samplers
        // easiest way it to store them in the sampler map, sa register go up to 128, so store them after this limit
        for (auto &sampler : samplers)
            spv_params.samplers.emplace(REG_SA_COUNT + sampler.first, sampler.second);
    }

    if (!translation_state.is_fragment && (in_fcount_allocated == 0) && (program.primary_reg_count != 0)) {
        // Using hint to create attribute. Looks like attribute with F32 types are stripped, otherwise
        // whole shader symbols are kept...
        if (translation_state.hints->attributes) {
            LOG_INFO("Shader stripped all symbols, trying to use hint attributes");

            const auto &attributes = translation_state.hints->attributes;
            for (std::size_t i = 0; i < attributes->size(); i++) {
                Input inp;
                inp.offset = attributes->at(i).regIndex;
                inp.bank = RegisterBank::PRIMATTR;
                inp.generic_type = GenericType::VECTOR;
                inp.type = DataType::F32;
                inp.component_count = 4;
                inp.array_size = (attributes->at(i).componentCount + 3) >> 2;

                add_var_to_reg(inp, fmt::format("attribute{}", i), 0, true, false, static_cast<std::int32_t>(i), inp.offset);
            }
        }
    }

    // We should avoid ugly and long GLSL code generated. Also, inefficient SPIR-V code.
    // Packing literals into vector may help solving this.
    if (!literal_pairs.empty()) {
        std::uint32_t composite_base = literal_pairs[0].first;

        std::vector<spv::Id> constituents;
        constituents.push_back(literal_pairs[0].second);

        auto create_new_literal_pack = [&]() {
            // Create new literal composite
            spv::Id composite_var;
            if (literal_count > 0) {
                composite_var = constituents.size() > 1 ? b.createCompositeConstruct(b.makeVectorType(f32_type, static_cast<int>(constituents.size())), constituents) : constituents[0];
                const Operand dest{
                    .num = static_cast<uint16_t>(composite_base),
                    .bank = RegisterBank::SECATTR,
                    .type = DataType::F32,
                };
                utils::store(b, spv_params, utils, features, dest, composite_var, static_cast<uint8_t>((1 << constituents.size()) - 1), 0);
                return;
            }
            if (constituents.size() > 1) {
                composite_var = b.makeCompositeConstant(b.makeVectorType(f32_type, static_cast<int>(constituents.size())),
                    constituents);
            } else {
                composite_var = constituents[0];
            }
            create_input_variable(b, spv_params, utils, features, translation_state, nullptr, RegisterBank::SECATTR, composite_base, spv::NoResult,
                static_cast<int>(constituents.size()), composite_var);
        };

        for (std::uint32_t i = 1; i < program.literals_count; i++) {
            // Detect sequence literals.
            if (literal_pairs[i].first == composite_base + constituents.size() && constituents.size() < 4) {
                constituents.push_back(literal_pairs[i].second);
            } else {
                // The sequence ended. Create new literal pack.
                create_new_literal_pack();

                // Reset and set new base
                composite_base = literal_pairs[i].first;
                constituents.clear();
                constituents.push_back(literal_pairs[i].second);
            }
        }

        // Is there any constituents left ? We should create a literal pack if there is.
        if (!constituents.empty()) {
            create_new_literal_pack();
        }
    }

    if (translation_state.is_fragment) {
        create_fragment_inputs(b, spv_params, utils, features, translation_state, texture_queries, samplers, program);
        spv_params.frag_coord_id = translation_state.frag_coord_id;
        spv_params.front_facing_id = translation_state.front_facing_id;
    }

    return spv_params;
}

static void generate_shader_body(spv::Builder &b, const SpirvShaderParameters &parameters, const SceGxmProgram &program,
    const FeatureState &features, utils::SpirvUtilFunctions &utils, spv::Function *begin_hook_func, spv::Function *end_hook_func,
    const NonDependentTextureQueryCallInfos &texture_queries, const spv::Id render_info_id, spv::Function *spv_func_main, std::vector<spv::Id> &interfaces) {
    // Do texture queries
    usse::convert_gxp_usse_to_spirv(b, program, features, parameters, utils, begin_hook_func, end_hook_func, texture_queries, render_info_id, spv_func_main, interfaces);
}

static spv::Function *make_frag_finalize_function(spv::Builder &b, const SpirvShaderParameters &parameters,
    const SceGxmProgram &program, utils::SpirvUtilFunctions &utils, const FeatureState &features, TranslationState &translate_state) {
    std::vector<std::vector<spv::Decoration>> decorations;

    spv::Block *frag_fin_block;
    spv::Block *last_build_point = b.getBuildPoint();

    spv::Function *frag_fin_func = b.makeFunctionEntry(
        spv::NoPrecision, b.makeVoidType(), "frag_output_finalize", {}, {},
        decorations, &frag_fin_block);

    auto vertex_varyings_ptr = program.vertex_varyings();

    Operand color_val_operand;
    color_val_operand.bank = program.is_native_color() ? RegisterBank::OUTPUT : RegisterBank::PRIMATTR;
    color_val_operand.num = 0;
    color_val_operand.swizzle = SWIZZLE_CHANNEL_4_DEFAULT;
    DataType declared_output_type = DataType::F32;
    color_val_operand.type = fragment_output_register_type(program, translate_state.hints, translate_state.hash, &declared_output_type);

    // if the output component count is greater than the surface component count,
    // it means we must pack multiple components (with lower precision) into one of the surface component
    // this is used in assassin creed 3
    if (gxm::get_base_format(translate_state.hints->color_format) == SCE_GXM_COLOR_BASE_FORMAT_F32F32 && vertex_varyings_ptr->output_comp_count > 2) {
        if (color_val_operand.type == DataType::F16)
            color_val_operand.type = DataType::F32;
        if (declared_output_type == DataType::F16)
            declared_output_type = DataType::F32;
    }

    spv::Decoration precision = (get_data_type_size(color_val_operand.type) < 4 && !features.force_full_precision) ? spv::DecorationRelaxedPrecision : spv::NoPrecision;
    if (color_val_operand.type == DataType::INT16 || color_val_operand.type == DataType::UINT16)
        // a F16 cannot hold a INT16 or UINT16
        precision = spv::NoPrecision;

    int reg_off = 0;
    if (!program.is_native_color() && (vertex_varyings_ptr->output_param_type == 1 || vertex_varyings_ptr->output_param_type == 3)) {
        reg_off = vertex_varyings_ptr->fragment_output_start;
        if (reg_off != 0) {
            LOG_INFO("Non zero pa offset: {} at {}", reg_off, translate_state.hash.c_str());
        }
    }

    spv::Id color = spv::NoResult;

    color = utils::load(b, parameters, utils, features, color_val_operand, 0xF, reg_off);

    if (!is_float_data_type(color_val_operand.type))
        color = utils::convert_to_float(b, utils, color, color_val_operand.type, true);

    if (parameters.frag_output_holds_declared_type != 0 && color_val_operand.type != declared_output_type) {
        Operand declared_operand = color_val_operand;
        declared_operand.type = declared_output_type;
        spv::Id declared_color = utils::load(b, parameters, utils, features, declared_operand, 0xF, reg_off);
        if (!is_float_data_type(declared_output_type))
            declared_color = utils::convert_to_float(b, utils, declared_color, declared_output_type, true);
        const spv::Id holds_declared = b.createLoad(parameters.frag_output_holds_declared_type, spv::NoPrecision);
        const spv::Id holds_declared4 = b.createCompositeConstruct(b.makeVectorType(b.makeBoolType(), 4), { holds_declared, holds_declared, holds_declared, holds_declared });
        color = b.createTriOp(spv::OpSelect, b.getTypeId(color), holds_declared4, declared_color, color);
    }

    const int one_channel_source = gxm::one_channel_source_component(translate_state.hints->color_format);
    if (one_channel_source > 0) {
        // the host one-component image stores red so move the named channel there and keep alpha for blending
        const std::vector<spv::IdImmediate> operands{ { true, color }, { true, color }, { false, static_cast<unsigned>(one_channel_source) }, { false, 1u }, { false, 2u }, { false, 3u } };
        color = b.createOp(spv::OpVectorShuffle, b.getTypeId(color), operands);
    }

    if (features.use_mask_bit) {
        // Discard masked fragments
        spv::Id current_coord = translate_state.frag_coord_id;
        spv::Id i32 = b.makeIntegerType(32, true);
        spv::Id v2i32 = b.makeVectorType(i32, 2);
        current_coord = b.createUnaryOp(spv::OpConvertFToS, b.makeVectorType(i32, 4), b.createLoad(current_coord, spv::NoPrecision));
        current_coord = b.createOp(spv::OpVectorShuffle, v2i32, { { true, current_coord }, { true, current_coord }, { false, 0 }, { false, 1 } });

        spv::Id sampled_type = b.makeFloatType(32);
        spv::Id v4 = b.makeVectorType(sampled_type, 4);
        spv::Id texel = b.createOp(spv::OpImageRead, v4, { b.createLoad(translate_state.mask_id, spv::NoPrecision), current_coord });
        spv::Id rezero = b.makeFloatConstant(0.5f);
        spv::Id zero = b.makeCompositeConstant(v4, { rezero, rezero, rezero, rezero });
        spv::Id pred = b.createOp(spv::OpFOrdLessThan, b.makeVectorType(b.makeBoolType(), 4), { texel, zero });
        spv::Id pred2 = b.createUnaryOp(spv::OpAll, b.makeBoolType(), pred);
        spv::Builder::If cond_builder(pred2, spv::SelectionControlMaskNone, b);
        utils::kill_pixel(b, utils, "discard");
        cond_builder.makeEndIf();
    }

    if (program.is_frag_color_used() && features.should_use_shader_interlock()) {
        spv::Id signed_i32 = b.makeIntType(32);
        spv::Id coord_id = b.createLoad(translate_state.frag_coord_id, spv::NoPrecision);
        spv::Id translated_id = b.createUnaryOp(spv::OpConvertFToS, b.makeVectorType(signed_i32, 4), coord_id);
        translated_id = b.createOp(spv::OpVectorShuffle, b.makeVectorType(signed_i32, 2), { { true, translated_id }, { true, translated_id }, { false, 0 }, { false, 1 } });

        // The pipeline applies the colour write mask to an attachment, but a storage-image write bypasses
        // it. Colour mask none is how a game lays down depth or stencil while a colour shader stays bound.
        const spv::Id u32 = b.makeUintType(32);
        const spv::Id bool_type = b.makeBoolType();
        const spv::Id bvec4 = b.makeVectorType(bool_type, 4);
        const spv::Id v4f = b.makeVectorType(b.makeFloatType(32), 4);
        const spv::Id mask_ptr = utils::create_access_chain(b, spv::StorageClassUniform, translate_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_color_write_mask) });
        const spv::Id mask_u = b.createUnaryOp(spv::OpConvertFToU, u32, b.createLoad(mask_ptr, spv::NoPrecision));
        const spv::Id any_channel = b.createBinOp(spv::OpINotEqual, bool_type, mask_u, b.makeUintConstant(0));
        spv::Builder::If mask_builder(any_channel, spv::SelectionControlMaskNone, b);

        std::vector<spv::Id> channel_enabled;
        for (uint32_t channel = 0; channel < 4; channel++) {
            const spv::Id bit = b.createBinOp(spv::OpBitwiseAnd, u32, mask_u, b.makeUintConstant(1u << channel));
            channel_enabled.push_back(b.createBinOp(spv::OpINotEqual, bool_type, bit, b.makeUintConstant(0)));
        }
        spv::Id channel_mask = b.createCompositeConstruct(bvec4, channel_enabled);
        if (utils.pixel_killed != spv::NoResult) {
            // a discarded pixel keeps its colour
            const spv::Id alive = b.createUnaryOp(spv::OpLogicalNot, bool_type, b.createLoad(utils.pixel_killed, spv::NoPrecision));
            channel_mask = b.createBinOp(spv::OpLogicalAnd, bvec4, channel_mask, b.createCompositeConstruct(bvec4, { alive, alive, alive, alive }));
        }
        const spv::Id dst_color = b.createOp(spv::OpImageRead, v4f, { b.createLoad(translate_state.color_attachment_id, spv::NoPrecision), translated_id });
        const auto merge_with_dst = [&](const spv::Id new_color) {
            return b.createTriOp(spv::OpSelect, v4f, channel_mask, new_color, dst_color);
        };

        if (translate_state.is_vulkan) {
            spv::Id old_color = color;
            // if (is_srgb)
            spv::Builder::If cond_builder(parameters.is_srgb_constant, spv::SelectionControlMaskNone, b);

            // perform the exact sRGB encoding (the storage-image write bypasses the automatic one)
            const spv::Id f32 = b.makeFloatType(32);
            const spv::Id v4 = b.makeVectorType(f32, 4);
            const spv::Id v3 = b.makeVectorType(f32, 3);
            spv::Id rgb = b.createOp(spv::OpVectorShuffle, v3, { { true, color }, { true, color }, { false, 0 }, { false, 1 }, { false, 2 } });
            rgb = srgb_encode_rgb(b, utils, rgb);
            color = b.createOp(spv::OpVectorShuffle, v4, { { true, rgb }, { true, color }, { false, 0 }, { false, 1 }, { false, 2 }, { false, 6 } });

            b.createNoResultOp(spv::OpImageWrite, { b.createLoad(translate_state.color_attachment_id, spv::NoPrecision), translated_id, merge_with_dst(color) });

            // else (no shader gamma correction, nothing to do)
            cond_builder.makeBeginElse();
            b.createNoResultOp(spv::OpImageWrite, { b.createLoad(translate_state.color_attachment_id, spv::NoPrecision), translated_id, merge_with_dst(old_color) });
            cond_builder.makeEndIf();
        } else {
            b.createNoResultOp(spv::OpImageWrite, { b.createLoad(translate_state.color_attachment_id, spv::NoPrecision), translated_id, merge_with_dst(color) });
        }

        if (features.preserve_f16_nan_as_u16) {
            spv::Id use_raw_ptr = utils::create_access_chain(b, spv::StorageClassUniform, translate_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_use_raw_image) });
            spv::Id use_raw_cond = b.createBinOp(spv::OpFOrdGreaterThan, b.makeBoolType(), b.createLoad(use_raw_ptr, spv::NoPrecision), b.makeFloatConstant(0.5f));
            spv::Builder::If raw_cond_builder(use_raw_cond, spv::SelectionControlMaskNone, b);

            color_val_operand.type = DataType::UINT16;
            color = utils::load(b, parameters, utils, features, color_val_operand, 0xF, reg_off);

            const spv::Id uiv4 = b.makeVectorType(u32, 4);
            const spv::Id dst_raw = b.createOp(spv::OpImageRead, uiv4, { b.createLoad(translate_state.color_attachment_raw_id, spv::NoPrecision), translated_id });
            const spv::Id merged_raw = b.createTriOp(spv::OpSelect, uiv4, channel_mask, color, dst_raw);
            b.createNoResultOp(spv::OpImageWrite, { b.createLoad(translate_state.color_attachment_raw_id, spv::NoPrecision), translated_id, merged_raw });

            raw_cond_builder.makeEndIf();
        }

        mask_builder.makeEndIf();
    } else {
        spv::Id out = b.createVariable(precision, spv::StorageClassOutput, b.makeVectorType(b.makeFloatType(32), 4), "out_color");
        translate_state.interfaces.push_back(out);
        b.addDecoration(out, spv::DecorationLocation, 0);
        b.createStore(color, out);

        if (features.preserve_f16_nan_as_u16) {
            const spv::Id u4 = b.makeVectorType(b.makeUintType(32), 4);
            const spv::Id out_u16_raw = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, u4, "out_color_ui");
            translate_state.interfaces.push_back(out_u16_raw);
            b.addDecoration(out_u16_raw, spv::DecorationLocation, 1);

            color_val_operand.type = DataType::UINT16;
            color = utils::load(b, parameters, utils, features, color_val_operand, 0xF, reg_off);

            b.createStore(color, out_u16_raw);
        }
    }

    b.makeReturn(false);
    b.setBuildPoint(last_build_point);

    return frag_fin_func;
}

static constexpr uint32_t NEAR_CLIP_VARYING_LOCATION = 15;
// host float rounding can push geometry placed exactly on the near or far plane a ULP or two past it
static constexpr float CLIP_PLANE_TOLERANCE = 1e-5f;

static spv::Function *make_vert_finalize_function(spv::Builder &b, const SpirvShaderParameters &parameters,
    const SceGxmProgram &program, utils::SpirvUtilFunctions &utils, const FeatureState &features, TranslationState &translation_state) {
    std::vector<std::vector<spv::Decoration>> decorations;

    spv::Block *vert_fin_block;
    spv::Block *last_build_point = b.getBuildPoint();

    spv::Function *vert_fin_func = b.makeFunctionEntry(
        spv::NoPrecision, b.makeVoidType(), "vert_output_finalize", {}, {},
        decorations, &vert_fin_block);

    gxp::GxmVertexOutputTexCoordInfos coord_infos = {};
    SceGxmVertexProgramOutputs vertex_outputs = gxp::get_vertex_outputs(program, &coord_infos);

    static const auto calculate_copy_comp_count = [](uint8_t info) -> uint8_t {
        // TexCoord info uses preset values described below for determining lengths.
        uint8_t length = 0;
        if (info & 0b001u)
            length += 2; // uses xy
        if (info & 0b010u)
            length += 1; // uses z
        if (info & 0b100u)
            length += 1; // uses w

        return length;
    };

    VertexProgramOutputPropertiesMap vertex_properties_map;
    // list is used here to gurantee the vertex outputs are written in right order
    std::list<SceGxmVertexProgramOutputs> vertex_outputs_list;
    const auto add_vertex_output_info = [&](SceGxmVertexProgramOutputs vo, const char *name, std::uint32_t component_count, std::uint32_t location) {
        vertex_properties_map.emplace(vo, VertexProgramOutputProperties{ name, component_count, location });
        vertex_outputs_list.push_back(vo);
    };
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION, "v_Position", 4, 0);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR0, "v_Color0", 4, 1);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR1, "v_Color1", 4, 2);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_FOG, "v_Fog", 2, 3);

    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD0, "v_TexCoord0", calculate_copy_comp_count(coord_infos[0]), 4);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD1, "v_TexCoord1", calculate_copy_comp_count(coord_infos[1]), 5);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD2, "v_TexCoord2", calculate_copy_comp_count(coord_infos[2]), 6);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD3, "v_TexCoord3", calculate_copy_comp_count(coord_infos[3]), 7);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD4, "v_TexCoord4", calculate_copy_comp_count(coord_infos[4]), 8);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD5, "v_TexCoord5", calculate_copy_comp_count(coord_infos[5]), 9);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD6, "v_TexCoord6", calculate_copy_comp_count(coord_infos[6]), 10);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD7, "v_TexCoord7", calculate_copy_comp_count(coord_infos[7]), 11);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD8, "v_TexCoord8", calculate_copy_comp_count(coord_infos[8]), 12);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_TEXCOORD9, "v_TexCoord9", calculate_copy_comp_count(coord_infos[9]), 13);

    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE, "v_Psize", 1, 14);
    // Each clip plane is one scalar distance, written straight into gl_ClipDistance rather than to a varying
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP0, "v_Clip0", 1, 15);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP1, "v_Clip1", 1, 16);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP2, "v_Clip2", 1, 17);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP3, "v_Clip3", 1, 18);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP4, "v_Clip4", 1, 19);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP5, "v_Clip5", 1, 20);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP6, "v_Clip6", 1, 21);
    add_vertex_output_info(SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP7, "v_Clip7", 1, 22);

    Operand o_op;
    o_op.bank = RegisterBank::OUTPUT;
    o_op.num = 0;
    o_op.swizzle = SWIZZLE_CHANNEL_4_DEFAULT;

    // gl_ClipDistance carries the three eye and far plane guards first, then the planes the program declares
    const bool emit_eye_clip = translation_state.is_vulkan && features.support_clip_distance && (vertex_outputs & SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION);
    const bool near_clip_in_fragment = translation_state.is_vulkan && !features.support_clip_distance && (vertex_outputs & SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION);
    const uint32_t eye_clip_count = emit_eye_clip ? 3 : 0;
    uint32_t gxm_clip_count = 0;
    if (translation_state.is_vulkan && features.support_gxm_clip_planes) {
        for (uint32_t i = 0; i < 8; i++) {
            if (vertex_outputs & (SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP0 << i))
                gxm_clip_count++;
        }
        // Vulkan only guarantees eight clip distances and the guards already claim three
        if (eye_clip_count + gxm_clip_count > 8) {
            LOG_WARN("Vertex program declares {} clip planes, only {} can be translated", gxm_clip_count, 8 - eye_clip_count);
            gxm_clip_count = 8 - eye_clip_count;
        }
    }

    const uint32_t clip_distance_count = eye_clip_count + gxm_clip_count;
    spv::Id clip_var = spv::NoResult;
    if (clip_distance_count > 0) {
        b.addCapability(spv::CapabilityClipDistance);
        const spv::Id clip_type = b.makeArrayType(b.makeFloatType(32), b.makeUintConstant(clip_distance_count), 0);
        clip_var = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, clip_type, "gl_ClipDistance");
        b.addDecoration(clip_var, spv::DecorationBuiltIn, spv::BuiltInClipDistance);
        translation_state.interfaces.push_back(clip_var);
    }
    uint32_t gxm_clip_written = 0;
    constexpr bool colour_outputs_as_unorm8 = true;

    for (const auto vo : vertex_outputs_list) {
        if (vertex_outputs & vo) {
            const auto vo_typed = static_cast<SceGxmVertexProgramOutputs>(vo);
            const VertexProgramOutputProperties &properties = vertex_properties_map.at(vo_typed);

            if (vo >= SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP0) {
                // A clip plane is a distance for the rasteriser, not a varying, so it gets no output variable
                if (gxm_clip_written < gxm_clip_count) {
                    const spv::Id distance = utils::load(b, parameters, utils, features, o_op, 0b1, 0);
                    const spv::Id slot = utils::create_access_chain(b, spv::StorageClassOutput, clip_var, { b.makeIntConstant(eye_clip_count + gxm_clip_written) });
                    b.createStore(distance, slot);
                    gxm_clip_written++;
                }
                o_op.num += properties.component_count;
                continue;
            }

            // TODO: use real component_count, for now only force PSIZE to have a component count of 1 and other to 4
            const int32_t used_component_count = (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE) ? 1 : 4;
            const spv::Id out_type = utils::make_vector_or_scalar_type(b, b.makeFloatType(32), used_component_count);
            const spv::Id out_var = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, out_type, properties.name.c_str());

            if (vo != SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION && vo != SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE)
                // A BuiltIn variable cannot have any Location or Component decorations
                b.addDecoration(out_var, spv::DecorationLocation, properties.location);

            translation_state.interfaces.push_back(out_var);

            // Do store
            const Imm4 load_mask = (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE) ? 0b1 : 0b1111;
            spv::Id o_val = utils::load(b, parameters, utils, features, o_op, load_mask, 0);

            if (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION) {
                b.addDecoration(out_var, spv::DecorationBuiltIn, spv::BuiltInPosition);
                // every pipeline has to compute the same position from the same inputs
                constexpr bool invariant_position = true;
                if (invariant_position)
                    b.addDecoration(out_var, spv::DecorationInvariant);

                // Transform screen space coordinate to ndc when viewport is disabled.
                const spv::Id f32 = b.makeFloatType(32);
                const spv::Id v4 = b.makeVectorType(f32, 4);
                const spv::Id half = b.makeFloatConstant(0.5f);
                const spv::Id one = b.makeFloatConstant(1.0f);
                const spv::Id neg_one = b.makeFloatConstant(-1.0f);
                const spv::Id two = b.makeFloatConstant(2.0f);
                const spv::Id neg_two = b.makeFloatConstant(-2.0f);
                const spv::Id zero = b.makeFloatConstant(0.0f);

                spv::Id screen_scale;
                spv::Id screen_offset;
                // the y axis is inverted in opengl compared to vulkan/gxp
                // do not touch the z and w components
                if (translation_state.is_vulkan) {
                    screen_scale = b.makeCompositeConstant(v4, { two, two, one, one });
                    screen_offset = b.makeCompositeConstant(v4, { neg_one, neg_one, zero, zero });
                } else {
                    screen_scale = b.makeCompositeConstant(v4, { two, neg_two, two, two });
                    screen_offset = b.makeCompositeConstant(v4, { neg_one, one, zero, zero });
                }

                const spv::Id viewport_flag = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_viewport_flag) });
                const spv::Id pred = b.createOp(spv::OpFOrdLessThan, b.makeBoolType(), { b.createLoad(viewport_flag, spv::NoPrecision), half });
                constexpr bool clip_at_near_plane = true;
                spv::Id near_distance_var = spv::NoResult;
                if ((emit_eye_clip || near_clip_in_fragment) && clip_at_near_plane) {
                    near_distance_var = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, f32, "near_distance");
                    b.createStore(one, near_distance_var);
                }
                spv::Builder::If cond_builder(pred, spv::SelectionControlMaskNone, b);

                spv::Id screen_width = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_screen_width) });
                screen_width = b.createLoad(screen_width, spv::NoPrecision);
                spv::Id screen_height = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_screen_height) });
                screen_height = b.createLoad(screen_height, spv::NoPrecision);

                // o_val2 = (x,y,z,w) * (2/width, -2/height, 1, 1) + (-1,1,0,0)
                const spv::Id screen_coords = b.createCompositeConstruct(v4, { screen_width, screen_height, one, one });
                const spv::Id scale = b.createBinOp(spv::OpFDiv, v4, screen_scale, screen_coords);
                spv::Id o_val2 = b.createBinOp(spv::OpFMul, v4, o_val, scale);
                o_val2 = b.createBinOp(spv::OpFAdd, v4, o_val2, screen_offset);

                // on vulkan this is done using the viewport directly
                if (!translation_state.is_vulkan && translation_state.render_info_id != spv::NoResult) {
                    spv::Id flip_vec_id = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_viewport_flip) });
                    flip_vec_id = b.createLoad(flip_vec_id, spv::NoPrecision);
                    o_val2 = b.createBinOp(spv::OpFMul, v4, o_val2, flip_vec_id);
                }

                b.createStore(o_val2, out_var);

                spv::Id z_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(2) });
                spv::Id w_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(3) });

                if (!translation_state.is_vulkan)
                    b.createStore(b.createLoad(w_ref, spv::NoPrecision), z_ref);

                cond_builder.makeBeginElse();

                // Apply the viewport flip if opengl
                if (!translation_state.is_vulkan && translation_state.render_info_id != spv::NoResult) {
                    spv::Id flip_vec_id = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_viewport_flip) });
                    flip_vec_id = b.createLoad(flip_vec_id, spv::NoPrecision);
                    o_val = b.createBinOp(spv::OpFMul, out_type, o_val, flip_vec_id);
                }
                b.createStore(o_val, out_var);
                if (near_distance_var != spv::NoResult)
                    b.createStore(b.createBinOp(spv::OpFAdd, f32, b.createCompositeExtract(o_val, f32, 2), b.createCompositeExtract(o_val, f32, 3)), near_distance_var);

                // scale the depth and w coordinate
                if (translation_state.render_info_id != spv::NoResult) {
                    spv::Id z_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(2) });
                    spv::Id w_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(3) });
                    spv::Id z = b.createLoad(z_ref, spv::NoPrecision);
                    const spv::Id w = b.createLoad(w_ref, spv::NoPrecision);

                    spv::Id z_offset = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_z_offset) });
                    spv::Id z_scale = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_z_scale) });
                    z_offset = b.createLoad(z_offset, spv::NoPrecision);
                    z_scale = b.createLoad(z_scale, spv::NoPrecision);

                    // screen_z = z_offset + z_scale * (z / w)
                    z = b.createBinOp(spv::OpFDiv, f32, z, w);
                    z = b.createBinOp(spv::OpFMul, f32, z, z_scale);
                    z = b.createBinOp(spv::OpFAdd, f32, z, z_offset);

                    // z values below 0 get clamped
                    // z = b.createBuiltinCall(f32, utils.std_builtins, GLSLstd450FMax, { z, zero });      // Nick causes bad clamping - should be removed

                    // Per-fragment depth clamping is handled by depthClampEnable (Vulkan)
                    // or GL_ARB_depth_clamp (OpenGL), matching PowerVR hardware behavior.
                    // Per-vertex clamping here would warp the triangle's depth plane equation.

                    if (!translation_state.is_vulkan) {
                        // convert [0,1] depth range (gxp, vulkan) to [-1,1] depth range (opengl)
                        z = b.createBinOp(spv::OpFMul, f32, z, b.makeFloatConstant(2.0f));
                        z = b.createBinOp(spv::OpFAdd, f32, z, b.makeFloatConstant(-1.0f));
                    }

                    // multiply by w because it will be re-divided by w during screen normalization
                    z = b.createBinOp(spv::OpFMul, f32, z, w);

                    // without clip distances the GPU itself clips at 0 and w
                    if (translation_state.is_vulkan && !features.support_clip_distance) {
                        const auto builtin = [&](const GLSLstd450 op, const std::vector<spv::Id> &args) { return b.createBuiltinCall(f32, utils.std_builtins, op, args); };
                        const spv::Id above_near = builtin(GLSLstd450FMax, { z, zero });
                        const spv::Id inside = builtin(GLSLstd450FMin, { above_near, w });
                        const spv::Id outside_by = builtin(GLSLstd450FAbs, { b.createBinOp(spv::OpFSub, f32, z, inside) });
                        const spv::Id distance = builtin(GLSLstd450FAbs, { w });
                        const spv::Id rounding = b.createBinOp(spv::OpFMul, f32, distance, b.makeFloatConstant(CLIP_PLANE_TOLERANCE));
                        const spv::Id is_rounding = b.createBinOp(spv::OpFOrdLessThanEqual, b.makeBoolType(), outside_by, rounding);
                        z = b.createTriOp(spv::OpSelect, f32, is_rounding, inside, z);
                    }

                    b.createStore(z, z_ref);

                    // no gl_ClipDistance here (Mali) so the eye-plane guard below is not emitted. Workaround it.
                    if (translation_state.is_vulkan && !features.support_clip_distance) {
                        const spv::Id on_eye_plane = b.createBinOp(spv::OpFOrdEqual, b.makeBoolType(), w, zero);
                        spv::Builder::If eye_plane_cond(on_eye_plane, spv::SelectionControlMaskNone, b);
                        b.createStore(b.makeCompositeConstant(v4, { zero, zero, zero, neg_one }), out_var);
                        eye_plane_cond.makeEndIf();
                    }
                }

                cond_builder.makeEndIf();

                // depth clamp disables z-clipping, so clip eye-plane-crossing primitives ourselves:
                // [0] w <= 0 is behind the eye; [1] clip-space z < -w is in front of the near plane
                // (GXM frustum clipping, which is off while the viewport transform is off)
                // [2] z/w beyond the far plane (only for draws whose depth test would fail on real hardware)
                if (emit_eye_clip) {
                    const spv::Id clip_z_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(2) });
                    const spv::Id clip_w_ref = utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(3) });
                    const spv::Id clip_z = b.createLoad(clip_z_ref, spv::NoPrecision);
                    const spv::Id clip_w = b.createLoad(clip_w_ref, spv::NoPrecision);
                    const spv::Id clip_dist0_ref = utils::create_access_chain(b, spv::StorageClassOutput, clip_var, { b.makeIntConstant(0) });
                    const spv::Id clip_dist1_ref = utils::create_access_chain(b, spv::StorageClassOutput, clip_var, { b.makeIntConstant(1) });
                    const spv::Id bool_type = b.makeBoolType();
                    const spv::Id on_eye_plane = b.createBinOp(spv::OpLogicalAnd, bool_type, b.createBinOp(spv::OpFOrdEqual, bool_type, clip_w, zero), b.createUnaryOp(spv::OpLogicalNot, bool_type, pred));
                    b.createStore(b.createTriOp(spv::OpSelect, f32, on_eye_plane, b.makeFloatConstant(-std::numeric_limits<float>::min()), clip_w), clip_dist0_ref);
                    const spv::Id near_distance = near_distance_var != spv::NoResult ? b.createLoad(near_distance_var, spv::NoPrecision) : b.createBinOp(spv::OpFAdd, f32, clip_z, clip_w);
                    b.createStore(near_distance, clip_dist1_ref);

                    const spv::Id clip_dist2_ref = utils::create_access_chain(b, spv::StorageClassOutput, clip_var, { b.makeIntConstant(2) });
                    spv::Id far_distance = b.makeFloatConstant(1.0f);
                    if (translation_state.render_info_id != spv::NoResult) {
                        const spv::Id far_clip_ref = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(VERT_UNIFORM_far_clip) });
                        const spv::Id far_clip = b.createLoad(far_clip_ref, spv::NoPrecision);
                        const spv::Id tolerant_w = b.createBinOp(spv::OpFMul, f32, clip_w, b.makeFloatConstant(1.0f + CLIP_PLANE_TOLERANCE));
                        const spv::Id beyond_far = b.createBinOp(spv::OpFSub, f32, tolerant_w, clip_z);
                        far_distance = b.createBuiltinCall(f32, utils.std_builtins, GLSLstd450FMix, { far_distance, beyond_far, far_clip });
                    }
                    b.createStore(far_distance, clip_dist2_ref);
                }
                if (near_clip_in_fragment) {
                    const spv::Id near_clip_out = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, f32, "v_NearClip");
                    b.addDecoration(near_clip_out, spv::DecorationLocation, NEAR_CLIP_VARYING_LOCATION);
                    translation_state.interfaces.push_back(near_clip_out);
                    spv::Id near_distance = spv::NoResult;
                    if (near_distance_var != spv::NoResult) {
                        near_distance = b.createLoad(near_distance_var, spv::NoPrecision);
                    } else {
                        const spv::Id clip_z = b.createLoad(utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(2) }), spv::NoPrecision);
                        const spv::Id clip_w = b.createLoad(utils::create_access_chain(b, spv::StorageClassOutput, out_var, { b.makeIntConstant(3) }), spv::NoPrecision);
                        near_distance = b.createBinOp(spv::OpFAdd, f32, clip_z, clip_w);
                    }
                    b.createStore(near_distance, near_clip_out);
                }
            } else if (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE) {
                b.addDecoration(out_var, spv::DecorationBuiltIn, spv::BuiltInPointSize);
                b.createStore(o_val, out_var);
            } else if (colour_outputs_as_unorm8 && (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR0 || vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_COLOR1)) {
                const spv::Id zero = b.makeFloatConstant(0.0f);
                const spv::Id one = b.makeFloatConstant(1.0f);
                const spv::Id unorm8_max = b.makeFloatConstant(255.0f);
                const spv::Id zeros = b.makeCompositeConstant(out_type, { zero, zero, zero, zero });
                const spv::Id ones = b.makeCompositeConstant(out_type, { one, one, one, one });
                const spv::Id maxes = b.makeCompositeConstant(out_type, { unorm8_max, unorm8_max, unorm8_max, unorm8_max });
                spv::Id packed = b.createBuiltinCall(out_type, utils.std_builtins, GLSLstd450NClamp, { o_val, zeros, ones });
                packed = b.createBuiltinCall(out_type, utils.std_builtins, GLSLstd450RoundEven, { b.createBinOp(spv::OpFMul, out_type, packed, maxes) });
                packed = b.createBinOp(spv::OpFDiv, out_type, packed, maxes);
                b.createStore(packed, out_var);
            } else {
                b.createStore(o_val, out_var);
            }

            o_op.num += properties.component_count;
        }
    }

    // a fragment program can read iterators this vertex program never writes so declare the missing ones
    if (translation_state.is_vulkan) {
        const spv::Id v4 = b.makeVectorType(b.makeFloatType(32), 4);
        const spv::Id zero = b.makeFloatConstant(0.0f);
        const spv::Id zero_v4 = b.makeCompositeConstant(v4, { zero, zero, zero, zero });
        for (const auto vo : vertex_outputs_list) {
            if (vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_POSITION || vo == SCE_GXM_VERTEX_PROGRAM_OUTPUT_PSIZE || vo >= SCE_GXM_VERTEX_PROGRAM_OUTPUT_CLIP0 || (vertex_outputs & vo))
                continue;
            const VertexProgramOutputProperties &properties = vertex_properties_map.at(vo);
            const spv::Id out_var = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, v4, properties.name.c_str());
            b.addDecoration(out_var, spv::DecorationLocation, properties.location);
            translation_state.interfaces.push_back(out_var);
            b.createStore(zero_v4, out_var);
        }
    }

    b.makeReturn(false);
    b.setBuildPoint(last_build_point);

    return vert_fin_func;
}

static spv::Function *make_vert_store_finalize_function(spv::Builder &b, TranslationState &translation_state) {
    std::vector<std::vector<spv::Decoration>> decorations;
    spv::Block *block;
    spv::Block *last_build_point = b.getBuildPoint();
    spv::Function *func = b.makeFunctionEntry(spv::NoPrecision, b.makeVoidType(), "vert_store_finalize", {}, {}, decorations, &block);
    const spv::Id f32 = b.makeFloatType(32);
    const spv::Id u32 = b.makeUintType(32);
    const spv::Id position = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, b.makeVectorType(f32, 4), "v_Position");
    b.addDecoration(position, spv::DecorationBuiltIn, spv::BuiltInPosition);
    const spv::Id point_size = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, f32, "v_Psize");
    b.addDecoration(point_size, spv::DecorationBuiltIn, spv::BuiltInPointSize);
    translation_state.interfaces.push_back(position);
    translation_state.interfaces.push_back(point_size);
    spv::Id index_var = translation_state.vertex_index_id;
    if (index_var == spv::NoResult) {
        index_var = b.createVariable(spv::NoPrecision, spv::StorageClassInput, b.makeIntType(32), "vertex_index");
        b.addDecoration(index_var, spv::DecorationBuiltIn, spv::BuiltInVertexIndex);
        translation_state.interfaces.push_back(index_var);
    }
    spv::Id index = b.createLoad(index_var, spv::NoPrecision);
    if (b.getNumComponents(index) > 1)
        index = b.createCompositeExtract(index, b.getScalarTypeId(b.getTypeId(index)), 0);
    if (b.getTypeId(index) != u32)
        index = b.createUnaryOp(spv::OpBitcast, u32, index);
    const spv::Id one = b.makeFloatConstant(1.0f);
    const auto grid_cell = [&](spv::Id bits) {
        const spv::Id cell = b.createUnaryOp(spv::OpConvertUToF, f32, b.createBinOp(spv::OpBitwiseAnd, u32, bits, b.makeUintConstant(31)));
        return b.createBinOp(spv::OpFSub, f32, b.createBinOp(spv::OpFMul, f32, b.createBinOp(spv::OpFAdd, f32, cell, b.makeFloatConstant(0.5f)), b.makeFloatConstant(1.0f / 16.0f)), one);
    };
    const spv::Id x = grid_cell(index);
    const spv::Id y = grid_cell(b.createBinOp(spv::OpShiftRightLogical, u32, index, b.makeUintConstant(5)));
    b.createStore(b.createCompositeConstruct(b.makeVectorType(f32, 4), { x, y, b.makeFloatConstant(0.5f), one }), position);
    b.createStore(one, point_size);
    b.makeReturn(false);
    b.setBuildPoint(last_build_point);
    return func;
}

static spv::Function *make_frag_initialize_function(spv::Builder &b, const utils::SpirvUtilFunctions &utils, TranslationState &translate_state) {
    std::vector<std::vector<spv::Decoration>> decorations;

    spv::Block *frag_init_block;
    spv::Block *last_build_point = b.getBuildPoint();

    spv::Function *frag_init_func = b.makeFunctionEntry(
        spv::NoPrecision, b.makeVoidType(), "frag_init", {}, {},
        decorations, &frag_init_block);

    // Note! We use CCW as Front face, however we invert the coordinates so the front face is actually CW, identical to GXM (GXM also has front-face as CW)
    spv::Id booltype = b.makeBoolType();
    spv::Id zero = b.makeFloatConstant(0.0f);

    spv::Id front_facing = translate_state.front_facing_id;
    if (front_facing == spv::NoResult) {
        front_facing = b.createVariable(spv::NoPrecision, spv::StorageClassInput, booltype, "gl_FrontFacing");
        b.addDecoration(front_facing, spv::DecorationBuiltIn, spv::BuiltInFrontFacing);
        translate_state.interfaces.push_back(front_facing);
        translate_state.front_facing_id = front_facing;
    }
    spv::Id front_disabled = utils::create_access_chain(b, spv::StorageClassUniform, translate_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_front_disabled) });
    spv::Id back_disabled = utils::create_access_chain(b, spv::StorageClassUniform, translate_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_back_disabled) });
    front_facing = b.createLoad(front_facing, spv::NoPrecision);

    spv::Id pred = b.createOp(spv::OpLogicalAnd, booltype, { b.createBinOp(spv::OpFOrdNotEqual, booltype, b.createLoad(front_disabled, spv::NoPrecision), zero), front_facing });

    spv::Builder::If front_disabled_cond_builder(pred, spv::SelectionControlMaskNone, b);
    utils::kill_pixel(b, utils, "kill");
    front_disabled_cond_builder.makeEndIf();

    pred = b.createOp(spv::OpLogicalAnd, booltype, { b.createBinOp(spv::OpFOrdNotEqual, booltype, b.createLoad(back_disabled, spv::NoPrecision), zero), b.createUnaryOp(spv::OpLogicalNot, booltype, front_facing) });

    spv::Builder::If back_disabled_cond_builder(pred, spv::SelectionControlMaskNone, b);
    utils::kill_pixel(b, utils, "kill");
    back_disabled_cond_builder.makeEndIf();

    b.makeReturn(false);
    b.setBuildPoint(last_build_point);

    return frag_init_func;
}

static void generate_update_mask_body(spv::Builder &b, TranslationState &translate_state) {
    const spv::Id writing_mask_var = utils::create_access_chain(b, spv::StorageClassUniform, translate_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_writing_mask) });
    const spv::Id writing_mask = b.createLoad(writing_mask_var, spv::NoPrecision);

    const spv::Id v4 = b.makeVectorType(b.makeFloatType(32), 4);
    const spv::Id mask_v = b.createCompositeConstruct(v4, { writing_mask, writing_mask, writing_mask, writing_mask });

    const spv::Id out = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, v4, "out_color");
    translate_state.interfaces.push_back(out);
    b.addDecoration(out, spv::DecorationLocation, 0);

    b.createStore(mask_v, out);
}

// pN (iteration n of a repeated instruction uses predicate n) is decoded but not translated.
// Not found a game using it so a shader that does is just named in the log for now
static void log_pn_predicates(const SceGxmProgram &program, const std::string &hash) {
    const uint64_t *primary = program.primary_program_start();
    const uint64_t primary_count = program.primary_program_instr_count;
    const uint64_t *secondary = program.secondary_program_start();
    const uint64_t secondary_count = program.secondary_program_end() > secondary ? program.secondary_program_end() - secondary : 0;

    uint32_t vector_ops = 0;
    uint32_t other_ops = 0;
    std::string listed;
    const auto scan = [&](const uint64_t *code, const uint64_t count, const char *phase) {
        for (uint64_t i = 0; i < count; i++) {
            if (!usse::uses_pn_predicate(code[i]))
                continue;
            const uint32_t opcode = static_cast<uint32_t>(code[i] >> 59);
            if (opcode >= 1 && opcode <= 3)
                vector_ops++;
            else
                other_ops++;
            if (vector_ops + other_ops <= 16)
                listed += fmt::format(" {}[{}]=0x{:016X}", phase, i, code[i]);
        }
    };
    scan(primary, primary_count, "primary");
    scan(secondary, secondary_count, "secondary");
    if (vector_ops + other_ops == 0)
        return;

    static std::atomic<uint32_t> shaders_with_pn{ 0 };
    LOG_WARN("[USSE-PN] {} shader {} ({} primary + {} secondary instructions): {} use the pN predicate, which is not translated: "
             "{} vector op(s) run unconditionally, {} read a predicate that does not exist. Shaders with pN so far: {}. First ones:{}",
        program.is_fragment() ? "fragment" : "vertex", hash, primary_count, secondary_count, vector_ops + other_ops, vector_ops, other_ops,
        ++shaders_with_pn, listed);
}

static SpirvCode convert_gxp_to_spirv_impl(const SceGxmProgram &program, const std::string &shader_hash, const FeatureState &features, TranslationState &translation_state, bool force_shader_debug, const std::function<bool(const std::string &ext, const std::string &dump)> &dumper) {
    SpirvCode spirv;

    SceGxmProgramType program_type = program.get_type();

    // SPV 1.3 is only supported by Vulkan 1.1
    const unsigned int spv_version = translation_state.is_vulkan ? spv::Spv_1_0 : spv::Spv_1_3;

    spv::SpvBuildLogger spv_logger;
    spv::Builder b(spv_version, 0x1337 << 12, &spv_logger);
    b.setEmitSpirvDebugInfo();
    b.setDebugMainSourceFile(shader_hash);
    b.addSourceExtension("gxp");
    if (features.enable_memory_mapping)
        b.setMemoryModel(spv::AddressingModelPhysicalStorageBuffer64, spv::MemoryModelGLSL450);
    else
        b.setMemoryModel(spv::AddressingModelLogical, spv::MemoryModelGLSL450);

    // Capabilities
    b.addCapability(spv::CapabilityShader);
    if (translation_state.is_fragment)
        b.addCapability(spv::CapabilityImageQuery);
    if (features.support_unknown_format)
        b.addCapability(spv::CapabilityStorageImageReadWithoutFormat);
    if (features.enable_memory_mapping) {
        b.addExtension("SPV_KHR_physical_storage_buffer");
        b.addCapability(spv::CapabilityPhysicalStorageBufferAddresses);
    }

    NonDependentTextureQueryCallInfos texture_queries;
    utils::SpirvUtilFunctions utils;
    utils.std_builtins = b.import("GLSL.std.450");

    std::string entry_point_name;
    spv::ExecutionModel execution_model;

    translation_state.hash = shader_hash;

    switch (program_type) {
    default:
        LOG_ERROR("Unknown GXM program type");
        [[fallthrough]];
    // fallthrough
    case Vertex:
        entry_point_name = "main_vs";
        execution_model = spv::ExecutionModelVertex;
        break;
    case Fragment:
        entry_point_name = "main_fs";
        execution_model = spv::ExecutionModelFragment;
        break;
    }

    std::stringstream disasm_dump;

    // Put disasm storage
    disasm::disasm_storage = &disasm_dump;

    // Entry point
    spv::Function *spv_func_main = b.makeEntryPoint(entry_point_name.c_str());
    spv::Function *end_hook_func = nullptr;
    spv::Function *begin_hook_func = nullptr;

    std::vector<spv::Id> empty_args;

    if (translation_state.is_vulkan && !features.enable_memory_mapping)
        // core in spv 1.3
        b.addExtension("SPV_KHR_storage_buffer_storage_class");

    // Texture barrier will have glTextureBarrier() called so we don't have to worry too much.
    // Texture barrier will not be accurate and may be broken though.
    if (program_type == SceGxmProgramType::Fragment) {
        // in Vulkan, the coordinate (-1,-1) is in the top-left quadrant whereas it is in the bottom left quadrant in opengl
        if (translation_state.is_vulkan)
            b.addExecutionMode(spv_func_main, spv::ExecutionModeOriginUpperLeft);
        else
            b.addExecutionMode(spv_func_main, spv::ExecutionModeOriginLowerLeft);

        const bool needs_near_clip = translation_state.is_vulkan && !features.support_clip_distance;
        const bool fetches_from_image = program.is_frag_color_used() && features.should_use_shader_interlock();
        const bool interlocked = fetches_from_image && !fetches_color_without_lock(program, features);
        if (interlocked && (!translation_state.is_vulkan || needs_near_clip || features.use_mask_bit || usse::has_kill(program)))
            utils.pixel_killed = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, b.makeBoolType(), "pixel_killed", b.makeBoolConstant(false));

        // no gl_ClipDistance on Mali so drop the fragments in front of the GXM near plane which the vertex program could not clip
        // where the GPU clips them itself the test is left out: with it the depth and stencil tests cannot be done before the shader
        if (needs_near_clip) {
            const spv::Id near_clip_test = b.makeBoolConstant(true, true);
            b.addDecoration(near_clip_test, spv::DecorationSpecId, (int)NEAR_CLIP_TEST_SPECIALIZATION_ID);
            b.addName(near_clip_test, "near_clip_test");
            const spv::Id near_clip_in = b.createVariable(spv::NoPrecision, spv::StorageClassInput, b.makeFloatType(32), "v_NearClip");
            b.addDecoration(near_clip_in, spv::DecorationLocation, NEAR_CLIP_VARYING_LOCATION);
            translation_state.interfaces.push_back(near_clip_in);
            spv::Builder::If near_clip_test_cond(near_clip_test, spv::SelectionControlMaskNone, b);
            const spv::Id in_front = b.createBinOp(spv::OpFOrdLessThan, b.makeBoolType(), b.createLoad(near_clip_in, spv::NoPrecision), b.makeFloatConstant(0.0f));
            spv::Builder::If near_clip_cond(in_front, spv::SelectionControlMaskNone, b);
            utils::kill_pixel(b, utils, "near_clip");
            near_clip_cond.makeEndIf();
            near_clip_test_cond.makeEndIf();
        }

        if (interlocked) {
            b.addExtension("SPV_EXT_fragment_shader_interlock");
            b.addCapability(spv::CapabilityFragmentShaderSampleInterlockEXT);
            b.addExecutionMode(spv_func_main, spv::ExecutionModeSampleInterlockOrderedEXT);
        }
        if (fetches_from_image) {
            // early tests would ignore the depth the program writes
            if (!(translation_state.is_vulkan && uses_depth_mirror(program, features)))
                b.addExecutionMode(spv_func_main, spv::ExecutionModeEarlyFragmentTests);
        } else if (usse::early_tests_for_buffer_stores && translation_state.is_vulkan && features.enable_memory_mapping
            && (program.program_flags & SCE_GXM_PROGRAM_FLAG_BUFFER_STORE) && !program.is_discard_used() && !program.is_depth_replace_used()) {
            b.addExecutionMode(spv_func_main, spv::ExecutionModeEarlyFragmentTests);
        }
    }

    // Generate parameters
    SpirvShaderParameters parameters = create_parameters(b, program, utils, features, translation_state, program_type, texture_queries);

    if (program.is_fragment() && translation_state.hints && fragment_output_uses_requested_format(program, translation_state.hints, translation_state.hash)) {
        parameters.frag_output_holds_declared_type = b.createVariable(spv::NoPrecision, spv::StorageClassPrivate, b.makeBoolType(), "o0_holds_declared_type", b.makeBoolConstant(false));
        LOG_INFO_IF(gxm::LOG_FRAGOUT, "[FRAGOUT] shader {}: native colour, patcher register format {}: o0 layout decided by the program's last write to it (typed float result -> declared type, raw move or integer -> requested format)",
            translation_state.hash, output_register_format_name(translation_state.hints->output_register_format));
    }

    if (!translation_state.is_maskupdate) {
        if (program.is_fragment()) {
            if (!translation_state.is_vulkan)
                begin_hook_func = make_frag_initialize_function(b, utils, translation_state);

            end_hook_func = make_frag_finalize_function(b, parameters, program, utils, features, translation_state);
        } else if (translation_state.is_vulkan && emulates_vertex_stores(program, features) && translation_state.hints->vertex_store_pass) {
            utils.vertex_stores = b.createVariable(spv::NoPrecision, spv::StorageClassOutput, b.makeArrayType(b.makeVectorType(b.makeUintType(32), 4), b.makeUintConstant(features.vertex_store_slots), 0), "vertex_stores");
            b.addDecoration(utils.vertex_stores, spv::DecorationLocation, 0);
            translation_state.interfaces.push_back(utils.vertex_stores);
            utils.vertex_store_capacity = features.vertex_store_slots;
            end_hook_func = make_vert_store_finalize_function(b, translation_state);
        } else {
            utils.drop_buffer_stores = translation_state.is_vulkan && emulates_vertex_stores(program, features);
            end_hook_func = make_vert_finalize_function(b, parameters, program, utils, features, translation_state);
        }

        // DOA5 black clothes root cause
        spv::Id iterator_mask_u = spv::NoResult;
        if (program.is_fragment() && translation_state.render_info_id != spv::NoResult) {
            const spv::Id mask_ptr = utils::create_access_chain(b, spv::StorageClassUniform, translation_state.render_info_id, { b.makeIntConstant(FRAG_UNIFORM_iterator_written_mask) });
            iterator_mask_u = b.createUnaryOp(spv::OpConvertFToU, b.makeUintType(32), b.createLoad(mask_ptr, spv::NoPrecision));
        }
        for (auto &var_to_reg : translation_state.var_to_regs) {
            spv::Id source = var_to_reg.var;
            if (program.is_fragment() && iterator_mask_u != spv::NoResult && var_to_reg.location >= 0 && var_to_reg.location < 24) {
                source = utils::load_iterator(b, iterator_mask_u, var_to_reg.var, var_to_reg.location);
                if (var_to_reg.location >= TEXCOORD_BASE_LOCATION && var_to_reg.dtype == DataType::F16)
                    parameters.half_coords.push_back({ static_cast<int>(var_to_reg.offset), static_cast<int>(var_to_reg.size), var_to_reg.location, var_to_reg.var });
            }
            create_input_variable(b, parameters, utils, features, translation_state, "", var_to_reg.pa ? RegisterBank::PRIMATTR : RegisterBank::SECATTR, var_to_reg.offset, spv::NoResult, var_to_reg.size, source, var_to_reg.dtype, var_to_reg.convert_to_float);
        }

        utils.written_inputs.reset();

        // Initialize vertex output to 0
        // with one store of the whole array: zeroing it in a loop crashes the stock Adreno shader compiler
        if (program.is_vertex())
            b.createStore(b.makeNullConstant(b.getContainedTypeId(b.getTypeId(parameters.outs))), parameters.outs);
        if (utils.vertex_stores != spv::NoResult)
            b.createStore(b.makeNullConstant(b.getContainedTypeId(b.getTypeId(utils.vertex_stores))), utils.vertex_stores);

        log_pn_predicates(program, translation_state.hash);
        generate_shader_body(b, parameters, program, features, utils, begin_hook_func, end_hook_func, texture_queries, translation_state.render_info_id, spv_func_main, translation_state.interfaces);
        if (program.is_fragment() && !features.force_full_precision) {
            for (const auto &var_to_reg : translation_state.var_to_regs) {
                if (var_to_reg.location >= TEXCOORD_BASE_LOCATION && get_data_type_size(var_to_reg.dtype) < 4 && !utils.coord_inputs[var_to_reg.location])
                    b.setPrecision(var_to_reg.var, spv::DecorationRelaxedPrecision);
            }
        }
        if (utils.vertex_store_count > utils.vertex_store_capacity)
            LOG_WARN("Vertex shader {} writes memory {} times, more than the {} emulated vertex stores can carry: the extra writes are not supported and get lost", shader_hash, utils.vertex_store_count, utils.vertex_store_capacity);
        else if (utils.vertex_store_in_loop)
            LOG_WARN("Vertex shader {} writes memory inside a loop: not supported by emulated vertex stores, only the last pass of the loop lands", shader_hash);
    } else {
        generate_update_mask_body(b, translation_state);
    }
    b.leaveFunction();

    // Add entry point to Builder
    auto entrypoint = b.addEntryPoint(execution_model, spv_func_main, entry_point_name.c_str());
    for (auto &i : translation_state.interfaces) {
        entrypoint->addIdOperand(i);
    }

    auto spirv_log = spv_logger.getAllMessages();
    if (!spirv_log.empty())
        LOG_ERROR("SPIR-V Error:\n{}", spirv_log);

    if (dumper) {
        dumper("dsm", disasm_dump.str());
    }

    b.dump(spirv);

    if (LOG_SHADER_CODE || force_shader_debug) {
        std::string spirv_dump;
        spirv_disasm_print(spirv, &spirv_dump);
        if (dumper) {
            dumper("spv", spirv_dump);
        }
    }

    if (DUMP_SPIRV_BINARIES) {
        // TODO: use base path host var
        std::ofstream spirv_dump(shader_hash + ".spv", std::ios::binary);
        spirv_dump.write((char *)&spirv, spirv.size() * sizeof(uint32_t));
        spirv_dump.close();
    }

    return spirv;
}

static std::string convert_spirv_to_glsl(const std::string &shader_name, SpirvCode &spirv_binary, const FeatureState &features, TranslationState &translation_state) {
    spirv_cross::CompilerGLSL glsl(std::move(spirv_binary));

    spirv_cross::CompilerGLSL::Options options;

#ifdef __ANDROID__
    options.fragment.default_float_precision = options.Highp;
    options.version = 320;
    options.es = true;
#else
    options.version = 430;
    options.es = false;
    options.enable_420pack_extension = true;
#endif

    // TODO: this might be needed in the future
    // options.vertex.flip_vert_y = true;

    glsl.set_common_options(options);
    glsl.add_header_line("// Shader Name: " + shader_name);

    if (features.direct_fragcolor && translation_state.last_frag_data_id != spv::NoResult) {
        // The first 0 is the input attachment index, which we specified as 0 for last_frag_data
        // the second 0 is the color location, we want what is gl_LastFragData[0]
        glsl.remap_ext_framebuffer_fetch(0, 0, true);
    }

    if (translation_state.frag_coord_id != spv::NoResult) {
        glsl.set_remapped_variable_state(translation_state.frag_coord_id, true);
    }
    if (features.support_shader_interlock) {
        glsl.require_extension("GL_ARB_fragment_shader_interlock");
    }
    // Compile to GLSL, ready to give to GL driver.
    std::string source = glsl.compile();
    return source;
}

// ***********************
// * Functions (utility) *
// ***********************

void spirv_disasm_print(const usse::SpirvCode &spirv_binary, std::string *spirv_dump) {
    std::stringstream spirv_disasm;
    spv::Disassemble(spirv_disasm, spirv_binary);

    if (spirv_dump) {
        *spirv_dump = spirv_disasm.str();
    }

    LOG_DEBUG("SPIR-V Disassembly:\n{}", spirv_dump ? *spirv_dump : spirv_disasm.str());
}

static spv::ImageFormat translate_color_format(const SceGxmColorBaseFormat format, const bool is_vulkan) {
    switch (format) {
    case SCE_GXM_COLOR_BASE_FORMAT_U8U8U8U8:
        return spv::ImageFormat::ImageFormatRgba8;

    case SCE_GXM_COLOR_BASE_FORMAT_S8S8S8S8:
        return spv::ImageFormat::ImageFormatRgba8Snorm;

    case SCE_GXM_COLOR_BASE_FORMAT_F16F16F16F16:
        return spv::ImageFormat::ImageFormatRgba16f;

    case SCE_GXM_COLOR_BASE_FORMAT_U2F10F10F10:
    case SCE_GXM_COLOR_BASE_FORMAT_SE5M9M9M9:
        // Vulkan backs both with RGBA16F images
        return is_vulkan ? spv::ImageFormat::ImageFormatRgba16f : spv::ImageFormat::ImageFormatRgba8;

    case SCE_GXM_COLOR_BASE_FORMAT_U2U10U10U10:
        return spv::ImageFormat::ImageFormatRgb10A2;

    case SCE_GXM_COLOR_BASE_FORMAT_F11F11F10:
        return spv::ImageFormat::ImageFormatR11fG11fB10f;

    case SCE_GXM_COLOR_BASE_FORMAT_F32F32:
        return spv::ImageFormat::ImageFormatRg32f;

    default:
        return spv::ImageFormat::ImageFormatRgba8;
    }
}

// ***************************
// * Functions (exposed API) *
// ***************************

GeneratedShader convert_gxp(const SceGxmProgram &program, const std::string &shader_hash, const FeatureState &features, const Target target, const Hints &hints, bool maskupdate,
    bool force_shader_debug, const std::function<bool(const std::string &ext, const std::string &dump)> &dumper) {
    TranslationState translation_state;
    translation_state.is_fragment = program.is_fragment();
    translation_state.is_maskupdate = maskupdate;
    translation_state.is_target_glsl = (target == Target::GLSLOpenGL);
    translation_state.is_vulkan = (target == Target::SpirVVulkan);
    translation_state.hints = &hints;

    if (!features.support_unknown_format) {
        // take the color format of the current surface, hoping the shader is not used on two surfaces with different formats (this should be the case)
        translation_state.image_storage_format = translate_color_format(gxm::get_base_format(hints.color_format), translation_state.is_vulkan);
    }

    GeneratedShader shader{};
    shader.spirv = convert_gxp_to_spirv_impl(program, shader_hash, features, translation_state, force_shader_debug, dumper);

    constexpr bool strip_relaxed_precision = false;
    if (strip_relaxed_precision && !shader.spirv.empty() && shader.spirv.size() > 5) {
        constexpr uint32_t OpDecorate = 71, OpMemberDecorate = 72, DecorationRelaxedPrecision = 0;
        std::vector<uint32_t> filtered;
        filtered.reserve(shader.spirv.size());
        filtered.insert(filtered.end(), shader.spirv.begin(), shader.spirv.begin() + 5);
        size_t i = 5, stripped = 0;
        while (i < shader.spirv.size()) {
            const uint32_t word_count = shader.spirv[i] >> 16;
            const uint32_t opcode = shader.spirv[i] & 0xFFFF;
            if (word_count == 0 || i + word_count > shader.spirv.size())
                break; // malformed so keep the rest untouched
            const bool is_relaxed = (opcode == OpDecorate && word_count >= 3 && shader.spirv[i + 2] == DecorationRelaxedPrecision)
                || (opcode == OpMemberDecorate && word_count >= 4 && shader.spirv[i + 3] == DecorationRelaxedPrecision);
            if (is_relaxed)
                stripped++;
            else
                filtered.insert(filtered.end(), shader.spirv.begin() + i, shader.spirv.begin() + i + word_count);
            i += word_count;
        }
        if (stripped > 0) {
            LOG_INFO("[PRECISION] stripped {} RelaxedPrecision decorations from {}", stripped, shader_hash);
            shader.spirv = std::move(filtered);
        }
    }

    if (translation_state.is_target_glsl) {
        // also generate the glsl file
        // this destroys shader.spirv
        shader.glsl = convert_spirv_to_glsl(shader_hash, shader.spirv, features, translation_state);

        if (LOG_SHADER_CODE || force_shader_debug) {
            LOG_INFO("Generated GLSL:\n{}", shader.glsl);
        }

        if (dumper) {
            if (program.is_fragment()) {
                dumper("frag", shader.glsl);
            } else {
                dumper("vert", shader.glsl);
            }
        }
    }

    return shader;
}

usse::SpirvCode generate_vertex_store_fragment_shader(const int slots) {
    spv::SpvBuildLogger spv_logger;
    spv::Builder b(spv::Spv_1_0, 0x1337 << 12, &spv_logger);
    b.setMemoryModel(spv::AddressingModelPhysicalStorageBuffer64, spv::MemoryModelGLSL450);
    b.addCapability(spv::CapabilityShader);
    b.addExtension("SPV_KHR_physical_storage_buffer");
    b.addCapability(spv::CapabilityPhysicalStorageBufferAddresses);
    spv::Function *main = b.makeEntryPoint("main_fs");
    b.addExecutionMode(main, spv::ExecutionModeOriginUpperLeft);
    const spv::Id u32 = b.makeUintType(32);
    const spv::Id stores = b.createVariable(spv::NoPrecision, spv::StorageClassInput, b.makeArrayType(b.makeVectorType(u32, 4), b.makeUintConstant(slots), 0), "vertex_stores");
    b.addDecoration(stores, spv::DecorationLocation, 0);
    b.addDecoration(stores, spv::DecorationFlat);
    const spv::Id words = b.makeRuntimeArray(u32);
    b.addDecoration(words, spv::DecorationArrayStride, 4);
    const spv::Id target_block = b.makeStructType({ words }, "vertex_store_target");
    b.addDecoration(target_block, spv::DecorationBlock);
    b.addMemberDecoration(target_block, 0, spv::DecorationOffset, 0);
    const spv::Id target_ptr = b.makePointer(spv::StorageClassPhysicalStorageBuffer, target_block);
    const spv::Id zero = b.makeIntConstant(0);
    for (int i = 0; i < slots; i++) {
        const spv::Id slot = b.createLoad(utils::create_access_chain(b, spv::StorageClassInput, stores, { b.makeIntConstant(i) }), spv::NoPrecision);
        spv::Builder::If written(b.createBinOp(spv::OpINotEqual, b.makeBoolType(), b.createCompositeExtract(slot, u32, 3), b.makeUintConstant(0)), spv::SelectionControlMaskNone, b);
        const spv::Id address = b.createCompositeConstruct(b.makeVectorType(u32, 2), { b.createCompositeExtract(slot, u32, 0), b.createCompositeExtract(slot, u32, 1) });
        const spv::Id target = b.createUnaryOp(spv::OpBitcast, target_ptr, address);
        b.createStore(b.createCompositeExtract(slot, u32, 2), utils::create_access_chain(b, spv::StorageClassPhysicalStorageBuffer, target, { zero, zero }), spv::MemoryAccessAlignedMask, spv::ScopeMax, 4);
        written.makeEndIf();
    }
    b.leaveFunction();
    b.addEntryPoint(spv::ExecutionModelFragment, main, "main_fs")->addIdOperand(stores);
    const auto spirv_log = spv_logger.getAllMessages();
    if (!spirv_log.empty())
        LOG_ERROR("SPIR-V Error:\n{}", spirv_log);
    usse::SpirvCode spirv;
    b.dump(spirv);
    return spirv;
}

void convert_gxp_to_glsl_from_filepath(const std::string &shader_filepath_utf8) {
    std::vector<char> gxp_program(0);
    fs::path shader_filepath_str = fs_utils::utf8_to_path(shader_filepath_utf8);
    if (!fs_utils::read_data(shader_filepath_str, gxp_program))
        return;

    // match what a real Vulkan device gives us, otherwise the offline dump never exercises the clip paths
    FeatureState features{
        .support_shader_interlock = true,
        .direct_fragcolor = false
    };
    features.support_clip_distance = true;
    features.support_gxm_clip_planes = true;
    features.support_depth_mirror = true;

    // use some default hints because we don't have them available
    Hints hints{
        .attributes = nullptr,
        .color_format = SCE_GXM_COLOR_FORMAT_U8U8U8U8_ABGR,
    };
    std::fill_n(hints.vertex_textures, SCE_GXM_MAX_TEXTURE_UNITS, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR);
    std::fill_n(hints.fragment_textures, SCE_GXM_MAX_TEXTURE_UNITS, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR);

    convert_gxp(*reinterpret_cast<SceGxmProgram *>(gxp_program.data()), shader_filepath_str.filename().string(), features, shader::Target::GLSLOpenGL, hints, false, true);

    FeatureState vk_features = features;
    vk_features.enable_memory_mapping = true;
    const GeneratedShader vk_shader = convert_gxp(*reinterpret_cast<SceGxmProgram *>(gxp_program.data()), shader_filepath_str.filename().string(), vk_features, shader::Target::SpirVVulkan, hints, false, false);
    if (!vk_shader.spirv.empty()) {
        fs::path spv_path = shader_filepath_str;
        spv_path.replace_extension(".vk.spv");
        fs::ofstream spv_file(spv_path, std::ios::binary);
        if (spv_file) {
            spv_file.write(reinterpret_cast<const char *>(vk_shader.spirv.data()), static_cast<std::streamsize>(vk_shader.spirv.size() * sizeof(uint32_t)));
            spv_file.close();
            LOG_INFO("Wrote Vulkan SPIR-V to {} ({} words) - check it with: spirv-val --target-env vulkan1.1 <file>", spv_path.string(), vk_shader.spirv.size());
        } else {
            LOG_ERROR("Could not write {}", spv_path.string());
        }
    }

    // Emit the UCHAR4 and CHAR4 variants for every fragment program so each decode class
    // can be inspected offline (using spirv-dis, etc) without me having to run the game :)
    const SceGxmProgram &gxp = *reinterpret_cast<SceGxmProgram *>(gxp_program.data());

    // With memory mapping off Vulkan copies named uniform buffers into the SA bank through copy_uniform_block_to_register
    FeatureState nomap_features = vk_features;
    nomap_features.enable_memory_mapping = false;
    const GeneratedShader nomap = convert_gxp(gxp, shader_filepath_str.filename().string(), nomap_features, shader::Target::SpirVVulkan, hints, false, false);
    if (!nomap.spirv.empty()) {
        fs::path nomap_path = shader_filepath_str;
        nomap_path.replace_extension(".vk.nomap.spv");
        fs::ofstream nomap_file(nomap_path, std::ios::binary);
        if (nomap_file) {
            nomap_file.write(reinterpret_cast<const char *>(nomap.spirv.data()), static_cast<std::streamsize>(nomap.spirv.size() * sizeof(uint32_t)));
            LOG_INFO("Wrote the memory-mapping-off variant to {} ({} words)", nomap_path.string(), nomap.spirv.size());
        }
    }

    FeatureState f16dn_features = vk_features;
    f16dn_features.emulate_f16_denormals = true;
    for (const bool mapped : { true, false }) {
        f16dn_features.enable_memory_mapping = mapped;
        const GeneratedShader f16dn = convert_gxp(gxp, shader_filepath_str.filename().string(), f16dn_features, shader::Target::SpirVVulkan, hints, false, false);
        if (f16dn.spirv.empty())
            continue;
        fs::path f16dn_path = shader_filepath_str;
        f16dn_path.replace_extension(mapped ? ".vk.f16dn.spv" : ".vk.nomap.f16dn.spv");
        fs::ofstream f16dn_file(f16dn_path, std::ios::binary);
        if (f16dn_file) {
            f16dn_file.write(reinterpret_cast<const char *>(f16dn.spirv.data()), static_cast<std::streamsize>(f16dn.spirv.size() * sizeof(uint32_t)));
            LOG_INFO("Wrote the fp16-denormal variant to {} ({} words)", f16dn_path.string(), f16dn.spirv.size());
        }
    }

    if (gxp.is_fragment()) {
        const std::pair<SceGxmOutputRegisterFormat, const char *> variants[] = {
            { SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, ".vk.u8.spv" },
            { SCE_GXM_OUTPUT_REGISTER_FORMAT_CHAR4, ".vk.s8.spv" },
        };
        for (const auto &[format, ext] : variants) {
            Hints variant_hints = hints;
            variant_hints.output_register_format = format;
            const GeneratedShader variant = convert_gxp(gxp, shader_filepath_str.filename().string(), vk_features, shader::Target::SpirVVulkan, variant_hints, false, false);
            if (variant.spirv.empty())
                continue;
            fs::path variant_path = shader_filepath_str;
            variant_path.replace_extension(ext);
            fs::ofstream variant_file(variant_path, std::ios::binary);
            if (variant_file) {
                variant_file.write(reinterpret_cast<const char *>(variant.spirv.data()), static_cast<std::streamsize>(variant.spirv.size() * sizeof(uint32_t)));
                LOG_INFO("Wrote the {} output-register variant to {} ({} words)", output_register_format_name(format), variant_path.string(), variant.spirv.size());
            }
        }

        // The A8 surface variant so the one-channel output path can be validated offline too
        Hints a8_hints = hints;
        a8_hints.color_format = SCE_GXM_COLOR_FORMAT_U8_A;
        const GeneratedShader a8 = convert_gxp(gxp, shader_filepath_str.filename().string(), vk_features, shader::Target::SpirVVulkan, a8_hints, false, false);
        if (!a8.spirv.empty()) {
            fs::path a8_path = shader_filepath_str;
            a8_path.replace_extension(".vk.a8.spv");
            fs::ofstream a8_file(a8_path, std::ios::binary);
            if (a8_file) {
                a8_file.write(reinterpret_cast<const char *>(a8.spirv.data()), static_cast<std::streamsize>(a8.spirv.size() * sizeof(uint32_t)));
                LOG_INFO("Wrote the U8_A one-channel-surface variant to {} ({} words)", a8_path.string(), a8.spirv.size());
            }
        }

        // The subpass-input framebuffer fetch on an F16 surface with its raw attachment
        if (gxp.is_frag_color_used()) {
            FeatureState fetch_features = vk_features;
            fetch_features.support_shader_interlock = false;
            fetch_features.direct_fragcolor = true;
            fetch_features.preserve_f16_nan_as_u16 = true;
            Hints fetch_hints = hints;
            fetch_hints.color_format = SCE_GXM_COLOR_FORMAT_F16F16F16F16_RGBA;
            fetch_hints.raw_color_attachment_input = true;
            const GeneratedShader fetch = convert_gxp(gxp, shader_filepath_str.filename().string(), fetch_features, shader::Target::SpirVVulkan, fetch_hints, false, false);
            if (!fetch.spirv.empty()) {
                fs::path fetch_path = shader_filepath_str;
                fetch_path.replace_extension(".vk.rawfetch.spv");
                fs::ofstream fetch_file(fetch_path, std::ios::binary);
                if (fetch_file) {
                    fetch_file.write(reinterpret_cast<const char *>(fetch.spirv.data()), static_cast<std::streamsize>(fetch.spirv.size() * sizeof(uint32_t)));
                    LOG_INFO("Wrote the raw framebuffer-fetch variant to {} ({} words)", fetch_path.string(), fetch.spirv.size());
                }
            }
        }
    }
}

} // namespace shader
