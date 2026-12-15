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

#include <motion/event_handler.h>
#include <motion/functions.h>
#include <motion/state.h>

#include <ctrl/state.h>

#include <util/log.h>

#include <SDL3/SDL_gamepad.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>

void set_display_rotation(MotionState &state, int rotation) {
    state.device_native_rotation = static_cast<DeviceRotation>(rotation);
}

static void detect_device_motion_support(MotionState &state) {
    state.device_accel_id = 0;
    state.device_gyro_id = 0;

    int num_sensors;
    auto sensors_id = SDL_GetSensors(&num_sensors);
    if (!sensors_id || (num_sensors <= 0)) {
        state.has_device_motion_support = false;
        return;
    }

    for (int idx = 0; idx < num_sensors; idx++) {
        switch (SDL_GetSensorTypeForID(sensors_id[idx])) {
        case SDL_SENSOR_ACCEL:
            state.device_accel_id = sensors_id[idx];
            break;
        case SDL_SENSOR_GYRO:
            state.device_gyro_id = sensors_id[idx];
            break;
        default:
            break;
        }

        if ((state.device_accel_id != 0) && (state.device_gyro_id != 0))
            break;
    }

    SDL_free(sensors_id);

    state.has_device_motion_support = ((state.device_accel_id != 0) && (state.device_gyro_id != 0));
#ifdef __ANDROID__
    state.has_device_gravity_only = ((state.device_accel_id != 0) && (state.device_gyro_id == 0));
#endif
}

static std::string device_rotation_to_string(DeviceRotation rotation) {
    switch (rotation) {
    case ROTATION_0:
        return "ROTATION_0";
    case ROTATION_90:
        return "ROTATION_90";
    case ROTATION_180:
        return "ROTATION_180";
    case ROTATION_270:
        return "ROTATION_270";
    default:
        return "UNKNOWN_ROTATION";
    }
}

void MotionState::init() {
    reset_runtime();
    has_device_motion_support = false;
    has_device_gravity_only = false;
    device_accel_id = 0;
    device_gyro_id = 0;
}

void MotionState::clear_device_motion_support() {
    stop_sensor_sampling();
    has_device_motion_support = false;
    has_device_gravity_only = false;
    device_accel_id = 0;
    device_gyro_id = 0;
}

void MotionState::refresh_device_motion_support() {
    clear_device_motion_support();
    detect_device_motion_support(*this);

    if (has_device_motion_support)
        LOG_INFO("Device has a built-in accelerometer and gyroscope (native display rotation: {}).", device_rotation_to_string(device_native_rotation));
    else if (has_device_gravity_only)
        LOG_INFO("Device has an accelerometer but no gyroscope, tilting is worked out from gravity (native display rotation: {}).", device_rotation_to_string(device_native_rotation));
}

void MotionState::stop_sensor_sampling() {
    is_sampling = false;
    device_accel.reset();
    device_gyro.reset();
}

void MotionState::start_sensor_sampling() {
    is_sampling = true;
    if (!has_device_motion_support && !has_device_gravity_only)
        return;

    const auto open_sensor = [](SDL_SensorPtr &sensor, uint32_t sensor_id, const char *name) {
        if (sensor_id == 0) {
            LOG_ERROR("No {} sensor ID available to open.", name);
            return false;
        }

        SDL_Sensor *raw_sensor = SDL_OpenSensor(sensor_id);
        if (!raw_sensor) {
            LOG_ERROR("Failed to open {} sensor with ID {}: {}", name, sensor_id, SDL_GetError());
            return false;
        }

        sensor.reset(raw_sensor);
        return true;
    };

    if (has_device_gravity_only) {
        has_device_gravity_only = open_sensor(device_accel, device_accel_id, "accelerometer");
        return;
    }

    if (!open_sensor(device_accel, device_accel_id, "accelerometer") || !open_sensor(device_gyro, device_gyro_id, "gyroscope"))
        clear_device_motion_support();
}

void MotionState::reset_runtime() {
    stop_sensor_sampling();
    synthetic_tilt = false;
    synthetic_pose = { {}, 1.0f };
    synthetic_rotation = {};
    synthetic_rotation_rate = {};
    synthetic_turn = 0.0f;
    synthetic_turn_rate = 0.0f;
    synthetic_gyro = {};
    synthetic_yaw = 0.0f;
    synthetic_timestamp = 0;
    gravity_sample = {};
    gravity = {};
    gravity_rate = {};
    gravity_timestamp = 0;
    motion_data.ResetQuaternion();
    motion_data.ResetRotations();
    last_counter = 0;
    last_gyro_timestamp = 0;
    last_accel_timestamp = 0;
    last_updated_gyro_timestamp = 0;
    last_updated_accel_timestamp = 0;
}

static Util::Quaternion<SceFloat> tilt_quaternion(const Util::Vec3f &rotation) {
    const float angle = rotation.Length();
    if (angle <= 0.0f)
        return { {}, 1.0f };
    return Util::MakeQuaternion(rotation / angle, angle);
}

static Util::Quaternion<SceFloat> pose_quaternion(const Util::Vec3f &rotation, const float turn) {
    return Util::MakeQuaternion({ 0.0f, 0.0f, 1.0f }, turn) * tilt_quaternion(rotation);
}

static Util::Quaternion<SceFloat> synthetic_orientation(const MotionState &state) {
    return Util::MakeQuaternion({ 0.0f, 0.0f, 1.0f }, state.synthetic_yaw) * state.synthetic_pose;
}

static Util::Vec3f rotation_rate(const Util::Quaternion<SceFloat> &previous, const Util::Quaternion<SceFloat> &current, const float dt) {
    auto step = previous.Inverse() * current;
    if (step.w < 0.0f)
        step = { -step.xyz, -step.w };
    const float half_sine = step.xyz.Length();
    return half_sine > 0.0f ? step.xyz * (2.0f * std::atan2(half_sine, step.w) / half_sine / dt) : Util::Vec3f{};
}

SceFVector3 get_acceleration(const MotionState &state) {
    Util::Vec3f accelerometer = state.motion_data.GetAcceleration();
    return {
        accelerometer.x,
        accelerometer.y,
        accelerometer.z,
    };
}

SceFVector3 get_gyroscope(const MotionState &state) {
    if (state.synthetic_tilt)
        return { state.synthetic_gyro.x, state.synthetic_gyro.y, state.synthetic_gyro.z };

    Util::Vec3f gyroscope = state.motion_data.GetGyroscope() * 2.f * std::numbers::pi_v<float>;
    return {
        gyroscope.x,
        gyroscope.y,
        gyroscope.z,
    };
}

Util::Quaternion<SceFloat> get_orientation(const MotionState &state) {
    if (state.synthetic_tilt)
        return synthetic_orientation(state);

    auto quat = state.motion_data.GetOrientation();
    return {
        { -quat.xyz[1], -quat.w, quat.xyz[0] },
        -quat.xyz[2],
    };
}

SceBool get_gyro_bias_correction(const MotionState &state) {
    return state.motion_data.IsGyroBiasEnabled();
}

void set_gyro_bias_correction(MotionState &state, SceBool setValue) {
    state.motion_data.EnableGyroBias(setValue);
}

SceBool get_tilt_correction(MotionState &state) {
    return state.motion_data.IsTiltCorrectionEnabled();
}

void set_tilt_correction(MotionState &state, SceBool setValue) {
    state.motion_data.EnableTiltCorrection(setValue);
}

SceBool get_deadband(MotionState &state) {
    return state.motion_data.IsDeadbandEnabled();
}

void set_deadband(MotionState &state, SceBool setValue) {
    state.motion_data.EnableDeadband(setValue);
}

SceFloat get_angle_threshold(const MotionState &state) {
    return state.motion_data.GetAngleThreshold();
}

void set_angle_threshold(MotionState &state, SceFloat setValue) {
    state.motion_data.SetAngleThreshold(setValue);
}

SceFVector3 get_basic_orientation(const MotionState &state) {
    return state.motion_data.GetBasicOrientation();
}

constexpr uint64_t to_microseconds(uint64_t ns) {
    return ns / 1000;
}

template <typename SensorEvent>
static void handle_motion_event(EmuEnvState &emuenv, int32_t sensor_type, const SensorEvent &sensor) {
    if (!emuenv.motion.is_sampling)
        return;

    const auto from_gamepad = sensor.type == SDL_EVENT_GAMEPAD_SENSOR_UPDATE;
    const bool gravity_only = !from_gamepad && emuenv.motion.has_device_gravity_only;
    if (!emuenv.ctrl.has_motion_support && !emuenv.motion.has_device_motion_support && !gravity_only)
        return;

    const auto get_processed_sensor_data = [&]() {
        Util::Vec3f data = { sensor.data[0], sensor.data[1], sensor.data[2] };
        if (!from_gamepad) {
            switch (emuenv.motion.device_native_rotation) {
            case ROTATION_90: // portrait -> landscape left
                std::tie(data.x, data.y, data.z) = std::make_tuple(-data.y, data.x, data.z);
                break;
            case ROTATION_180: // upside-down
                data.x *= -1.f;
                data.y *= -1.f;
                break;
            case ROTATION_270: // portrait -> landscape right
                std::tie(data.x, data.y, data.z) = std::make_tuple(data.y, -data.x, data.z);
                break;
            default: // ROTATION_0 or unknown: no transform
                break;
            }
        } else
            std::tie(data.x, data.y, data.z) = std::make_tuple(data.x, -data.z, data.y);

        return data;
    };

    const uint64_t sensor_timestamp = (sensor.sensor_timestamp > 0)
        ? to_microseconds(sensor.sensor_timestamp) // convert ns -> us
        : std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

    auto sensor_data = get_processed_sensor_data();

    if (sensor_type == SDL_SENSOR_ACCEL) {
        sensor_data /= -SDL_STANDARD_GRAVITY;
        if (gravity_only) {
            const std::lock_guard<std::mutex> guard(emuenv.motion.mutex);
            emuenv.motion.gravity_sample = sensor_data;
            return;
        }
        emuenv.motion.motion_data.SetAcceleration(sensor_data);
        emuenv.motion.last_updated_accel_timestamp = sensor_timestamp;
    } else if (sensor_type == SDL_SENSOR_GYRO) {
        sensor_data /= 2.f * std::numbers::pi_v<float>;
        emuenv.motion.motion_data.SetGyroscope(sensor_data);
        emuenv.motion.last_updated_gyro_timestamp = sensor_timestamp;
    }
}

void handle_motion_event(EmuEnvState &emuenv, int32_t sensor_type, const SDL_SensorEvent &sensor) {
    handle_motion_event<SDL_SensorEvent>(emuenv, sensor_type, sensor);
}

void handle_motion_event(EmuEnvState &emuenv, int32_t sensor_type, const SDL_GamepadSensorEvent &sensor) {
    handle_motion_event<SDL_GamepadSensorEvent>(emuenv, sensor_type, sensor);
}

void set_touch_tilt(MotionState &state, const CtrlState &ctrl_state, const bool active, const float x, const float y) {
    if (!state.is_sampling)
        return;

    state.gravity_timestamp = 0;

    if (ctrl_state.has_motion_support || state.has_device_motion_support) {
        if (state.synthetic_tilt) {
            const std::lock_guard<std::mutex> guard(state.mutex);
            state.synthetic_tilt = false;
            state.synthetic_rotation = {};
            state.synthetic_rotation_rate = {};
            state.synthetic_turn = 0.0f;
            state.synthetic_turn_rate = 0.0f;
            state.synthetic_gyro = {};
        }
        return;
    }

    if (!active && !state.synthetic_tilt)
        return;

    constexpr float max_tilt = std::numbers::pi_v<float> / 4.0f;
    constexpr float max_turn = 2.0f * std::numbers::pi_v<float> / 3.0f;
    constexpr float response = 15.0f;
    const float reach = std::sqrt(x * x + y * y);
    Util::Vec3f target;
    if (active && reach > 0.0f) {
        const float angle = std::min(reach, 1.0f) * max_tilt;
        target = { y / reach * angle, x / reach * angle, 0.0f };
    }
    const float target_turn = active ? -std::clamp(x, -1.0f, 1.0f) * max_turn : 0.0f;
    const uint64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

    const std::lock_guard<std::mutex> guard(state.mutex);
    float dt = 1.0f / 60.0f;
    if (!state.synthetic_tilt) {
        state.synthetic_tilt = true;
        state.synthetic_rotation = {};
        state.synthetic_rotation_rate = {};
        state.synthetic_turn = 0.0f;
        state.synthetic_turn_rate = 0.0f;
    } else if (now > state.synthetic_timestamp) {
        dt = std::min(static_cast<float>(now - state.synthetic_timestamp) / 1000000.0f, 0.1f);
    }
    state.synthetic_timestamp = now;

    const Util::Vec3f error = state.synthetic_rotation - target;
    const Util::Vec3f slope = state.synthetic_rotation_rate + error * response;
    const float decay = std::exp(-response * dt);
    Util::Vec3f next_error = (error + slope * dt) * decay;
    Util::Vec3f next_rate = (state.synthetic_rotation_rate - slope * (response * dt)) * decay;
    if (next_error.Length() < 1e-5f && next_rate.Length() < 1e-4f) {
        next_error = {};
        next_rate = {};
    }

    const float turn_error = state.synthetic_turn - target_turn;
    const float turn_slope = state.synthetic_turn_rate + turn_error * response;
    float next_turn_error = (turn_error + turn_slope * dt) * decay;
    float next_turn_rate = (state.synthetic_turn_rate - turn_slope * (response * dt)) * decay;
    if (std::abs(next_turn_error) < 1e-5f && std::abs(next_turn_rate) < 1e-4f) {
        next_turn_error = 0.0f;
        next_turn_rate = 0.0f;
    }

    const auto previous = pose_quaternion(state.synthetic_rotation, state.synthetic_turn);
    state.synthetic_rotation = target + next_error;
    state.synthetic_rotation_rate = next_rate;
    state.synthetic_turn = target_turn + next_turn_error;
    state.synthetic_turn_rate = next_turn_rate;
    const auto current = pose_quaternion(state.synthetic_rotation, state.synthetic_turn);

    state.synthetic_pose = current;
    state.synthetic_gyro = rotation_rate(previous, current, dt);

    state.motion_data.SetAcceleration(Util::QuaternionRotate(current.Inverse(), Util::Vec3f{ 0.0f, 0.0f, -1.0f }));
    state.last_updated_accel_timestamp = now;
}

void set_gravity_tilt(MotionState &state) {
    if (!state.is_sampling)
        return;

    constexpr float response = 20.0f;
    const uint64_t now = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

    const std::lock_guard<std::mutex> guard(state.mutex);
    const float strength = state.gravity_sample.Length();
    const bool first = (state.gravity_timestamp == 0) || (now - state.gravity_timestamp > 250000);
    if (first) {
        if (std::abs(strength - 1.0f) > 0.5f)
            return;
        state.gravity = state.gravity_sample / strength;
        state.gravity_rate = {};
        state.synthetic_pose = { {}, 1.0f };
    }
    const float dt = first ? 1.0f / 60.0f : std::clamp(static_cast<float>(now - state.gravity_timestamp) / 1000000.0f, 0.001f, 0.1f);
    state.gravity_timestamp = now;

    // a reading far from 1 g or from the last direction is the device being shaken
    const Util::Vec3f reading = strength > 0.5f ? state.gravity_sample / strength : state.gravity;
    const float trust = std::clamp(2.0f - 4.0f * std::abs(strength - 1.0f), 0.0f, 1.0f) * std::max(Util::Dot(reading, state.gravity), 0.1f);
    const Util::Vec3f target = Util::Lerp(state.gravity, reading, std::min(trust, 1.0f));
    const Util::Vec3f error = state.gravity - target;
    const Util::Vec3f slope = state.gravity_rate + error * response;
    const float decay = std::exp(-response * dt);
    state.gravity = target + (error + slope * dt) * decay;
    state.gravity_rate = (state.gravity_rate - slope * (response * dt)) * decay;

    // the smallest rotation that puts down where gravity is
    const auto previous = state.synthetic_pose;
    const Util::Vec3f old_down = Util::QuaternionRotate(previous.Inverse(), Util::Vec3f{ 0.0f, 0.0f, -1.0f });
    const float length = state.gravity.Length();
    const Util::Vec3f down = length > 0.1f ? state.gravity / length : old_down;
    Util::Quaternion<SceFloat> step{ Util::Cross(down, old_down), 1.0f + Util::Dot(down, old_down) };
    if (step.w < 1e-4f)
        step = { { 1.0f, 0.0f, 0.0f }, 0.0f };
    auto pose = previous * step.Normalized();

    // gravity does not show the heading - the screen of a raised device is taken to keep facing the player, a flat one only tilts
    const Util::Vec3f screen = Util::QuaternionRotate(pose, Util::Vec3f{ 0.0f, 0.0f, 1.0f });
    const float facing = std::atan2(-screen.x, -screen.y);
    const float twist = -2.0f * std::atan2(pose.w < 0.0f ? -pose.xyz.z : pose.xyz.z, std::abs(pose.w));
    const float lean = std::sqrt(down.x * down.x + down.y * down.y);
    const float raised = std::clamp(((lean - down.y) / 2.0f - 0.2f) / 0.3f, 0.0f, 1.0f);
    const float flat = down.z < 0.0f ? std::clamp(1.0f - lean / 0.35f, 0.0f, 1.0f) : 0.0f;
    float heading = facing * raised * raised * raised + twist * flat * 0.1f;
    if (first)
        heading = raised > 0.0f ? facing : 0.0f;
    else
        heading = std::clamp(heading, -2.0f * std::numbers::pi_v<float> * dt, 2.0f * std::numbers::pi_v<float> * dt);
    pose = (Util::MakeQuaternion({ 0.0f, 0.0f, 1.0f }, heading) * pose).Normalized();

    if (first) {
        constexpr float degrees = 180.0f / std::numbers::pi_v<float>;
        LOG_INFO("Tilting from gravity starts: device raised by {:.0f} degrees, turned by {:.0f} (display rotation: {}).",
            std::atan2(lean, -down.z) * degrees, std::atan2(-down.x, -down.y) * degrees, device_rotation_to_string(state.device_native_rotation));
    }

    state.synthetic_gyro = first ? Util::Vec3f{} : rotation_rate(previous, pose, dt);
    state.synthetic_pose = pose;
    state.synthetic_tilt = true;
    state.motion_data.SetAcceleration(state.gravity_sample);
    state.last_updated_accel_timestamp = now;
}

void refresh_motion(MotionState &state, CtrlState &ctrl_state) {
    if (!state.is_sampling)
        return;

    if (state.synthetic_tilt) {
        state.motion_data.UpdateBasicOrientation();
        state.last_accel_timestamp = state.last_updated_accel_timestamp;
        state.last_counter++;
        return;
    }

    if (!ctrl_state.has_motion_support && !state.has_device_motion_support)
        return;

    state.motion_data.UpdateOrientation(state.last_updated_accel_timestamp - state.last_accel_timestamp);
    state.motion_data.UpdateBasicOrientation();
    state.motion_data.UpdateRotation(state.last_updated_gyro_timestamp - state.last_gyro_timestamp);

    state.last_accel_timestamp = state.last_updated_accel_timestamp;
    state.last_gyro_timestamp = state.last_updated_gyro_timestamp;

    state.last_counter++;
}
