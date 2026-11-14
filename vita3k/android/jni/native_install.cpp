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

#include "android_state.h"
#include "archive.h"

#include <app/functions.h>
#include <packages/functions.h>
#include <packages/license.h>
#include <packages/pkg.h>
#include <rif2zrif.h>
#include <util/log.h>

#include <mutex>

namespace {

std::mutex s_install_failure_mutex;
std::string s_install_failure;

void set_install_failure(std::string text) {
    const std::lock_guard<std::mutex> lock(s_install_failure_mutex);
    s_install_failure = std::move(text);
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_vita3k_emulator_NativeLib_installFirmware(JNIEnv *env, jclass, jstring path_str, jobject callback) {
    auto *emuenv = get_emuenv();
    if (!emuenv)
        return env->NewStringUTF("");

    const std::string path = jstring_to_string(env, path_str);
    ScopedJniCallback progress_callback(env, callback, "onProgress", "(ILjava/lang/String;)V");

    auto progress_fn = [&progress_callback](uint32_t percent) {
        progress_callback.call_progress(static_cast<int>(percent), "Installing firmware...");
    };

    const std::string version = install_pup(emuenv->vita_fs_path, fs::path(path), progress_fn);
    if (!version.empty()) {
        LOG_INFO("Firmware {} installed successfully", version);
        app::scan_apps(*emuenv);
    } else {
        LOG_ERROR("Firmware installation failed for: {}", path);
    }

    return env->NewStringUTF(version.c_str());
}

JNIEXPORT jboolean JNICALL
Java_org_vita3k_emulator_NativeLib_installPkg(JNIEnv *env, jclass, jstring path_str, jstring zrif_str, jobject callback) {
    set_install_failure("The emulator is not ready to install yet.");
    auto *emuenv = get_emuenv();
    if (!emuenv)
        return JNI_FALSE;

    const std::string path = jstring_to_string(env, path_str);
    std::string zrif = jstring_to_string(env, zrif_str);
    ScopedJniCallback progress_callback(env, callback, "onProgress", "(ILjava/lang/String;)V");

    auto progress_fn = [&progress_callback](float percent) {
        progress_callback.call_progress(static_cast<int>(percent), "Installing package...");
    };

    std::string failure;
    const bool success = install_pkg(fs::path(path), *emuenv, zrif, progress_fn, &failure);
    if (success) {
        LOG_INFO("PKG installed successfully");
        set_install_failure({});
        app::scan_apps(*emuenv);
    } else {
        LOG_ERROR("PKG installation failed for: {} (zRIF {}): {}", path, zrif.empty() ? "not provided" : "provided", failure);
        set_install_failure(failure.empty() ? std::string("The package could not be installed. The log has the details.") : failure);
    }

    return success ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_vita3k_emulator_NativeLib_installArchive(JNIEnv *env, jclass, jstring path_str, jobject callback, jboolean force_reinstall) {
    const std::string path = jstring_to_string(env, path_str);
    LOG_INFO("installArchive: '{}' force_reinstall={}", path, static_cast<bool>(force_reinstall));
    set_install_failure("The emulator is not ready to install yet.");

    auto *emuenv = get_emuenv();
    if (!emuenv) {
        LOG_ERROR("installArchive: no emulator session initialised - cannot install");
        return JNI_FALSE;
    }

    ScopedJniCallback progress_callback(env, callback, "onProgress", "(ILjava/lang/String;)V");

    auto progress_fn = [&progress_callback](ArchiveContents contents) {
        int percent = 0;
        if (contents.progress.has_value()) {
            percent = static_cast<int>(contents.progress.value());
        } else if (contents.count.has_value() && contents.current.has_value() && contents.count.value() > 0) {
            percent = static_cast<int>((static_cast<float>(contents.current.value()) / contents.count.value()) * 100.0f);
        }
        progress_callback.call_progress(percent, "Installing archive...");
    };

    const auto reinstall_fn = [force_reinstall](const std::string &, const std::string &) -> bool { return static_cast<bool>(force_reinstall); };
    std::string archive_failure;
    const auto result = install_archive(*emuenv, fs::path(path), progress_fn, reinstall_fn, &archive_failure);
    bool any_installed = false;
    std::string failures;
    for (const auto &content : result) {
        LOG_INFO("installArchive: content '{}' [{}] -> {}{}", content.title, content.title_id, content.state ? "installed" : "FAILED", content.failure.empty() ? "" : ": " + content.failure);
        any_installed |= content.state;
        if (!content.state)
            failures += (failures.empty() ? "" : "\n\n") + (content.failure.empty() ? content.title + " could not be installed." : content.failure);
    }
    if (result.empty())
        failures = archive_failure.empty() ? std::string("Nothing could be installed from the archive.") : archive_failure;
    set_install_failure(failures);
    if (any_installed)
        app::scan_apps(*emuenv);

    return any_installed ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jintArray JNICALL
Java_org_vita3k_emulator_NativeLib_archiveInstallOrder(JNIEnv *env, jclass, jobjectArray paths_array) {
    const jsize count = env->GetArrayLength(paths_array);
    std::vector<fs::path> paths;
    paths.reserve(count);
    for (jsize i = 0; i < count; i++) {
        const auto path_str = static_cast<jstring>(env->GetObjectArrayElement(paths_array, i));
        paths.emplace_back(jstring_to_string(env, path_str));
        env->DeleteLocalRef(path_str);
    }

    const std::vector<size_t> order = archive_install_order(paths);
    std::vector<jint> indices(order.begin(), order.end());
    jintArray result = env->NewIntArray(count);
    if (result && count > 0)
        env->SetIntArrayRegion(result, 0, count, indices.data());
    return result;
}

JNIEXPORT jboolean JNICALL
Java_org_vita3k_emulator_NativeLib_copyLicense(JNIEnv *env, jclass, jstring path_str) {
    auto *emuenv = get_emuenv();
    if (!emuenv)
        return JNI_FALSE;

    const std::string path = jstring_to_string(env, path_str);
    return copy_license(*emuenv, fs::path(path)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_vita3k_emulator_NativeLib_createLicense(JNIEnv *env, jclass, jstring zrif_str) {
    auto *emuenv = get_emuenv();
    if (!emuenv)
        return JNI_FALSE;

    const std::string zrif = jstring_to_string(env, zrif_str);
    return create_license(*emuenv, zrif) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_org_vita3k_emulator_NativeLib_findPkgZrif(JNIEnv *env, jclass, jstring pkg_path_str) {
    auto *emuenv = get_emuenv();
    if (!emuenv)
        return env->NewStringUTF("");

    const std::string path = jstring_to_string(env, pkg_path_str);
    const std::string zrif = find_pkg_zrif(fs::path(path), emuenv->vita_fs_path);
    return env->NewStringUTF(zrif.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_vita3k_emulator_NativeLib_convertRifToZrif(JNIEnv *env, jclass, jstring path_str) {
    const std::string path = jstring_to_string(env, path_str);
    fs::ifstream binfile(path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!binfile.is_open()) {
        LOG_ERROR("Failed to open license from path: {}", path);
        return env->NewStringUTF("");
    }

    const std::string zrif = rif2zrif(binfile);
    return env->NewStringUTF(zrif.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_vita3k_emulator_NativeLib_lastInstallFailure(JNIEnv *env, jclass) {
    const std::lock_guard<std::mutex> lock(s_install_failure_mutex);
    return env->NewStringUTF(s_install_failure.c_str());
}

} // extern "C"
