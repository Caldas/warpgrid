// WarpGrid Android JNI Bridge for com.warpgrid.android.WarpGridNative.
//
// Compiled ONLY when building libwarpgrid_android.so (ANDROID=1 ANDROID_JNI=1).
// Zero bytes added to desktop or standalone CLI binaries.
//
// Kotlin/Java declaration:
//   package com.warpgrid.android
//   object WarpGridNative {
//       init { System.loadLibrary("warpgrid_android") }
//       fun interface TokenCallback { fun onToken(piece: String): Boolean }
//       external fun nativeInit(): Int
//       external fun nativeLoadModel(modelPath: String, maxSeq: Int, threads: Int, useVulkan: Boolean, kvQ8: Int): Int
//       external fun nativeGenerate(prompt: String, maxTokens: Int, temp: Float, callback: TokenCallback?): Int
//       external fun nativeCancel()
//       external fun nativeUnload()
//       external fun nativeIsLoaded(): Boolean
//       external fun nativeHwInfoJson(): String
//       external fun nativeMetricsJson(): String
//       external fun nativeLastError(): String
//   }

#define WARPGRID_MOBILE_API_IMPLEMENTATION
#include "warpgrid_mobile_api.h"

#include <jni.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Strict RFC 3629 UTF-8 -> UTF-16 jstring conversion.
// Rejects overlong encodings, encoded surrogates (U+D800..U+DFFF), > U+10FFFF, and invalid
// continuations by emitting U+FFFD. Avoids JNI NewStringUTF Modified-UTF-8 aborts on 4-byte emoji.
static jstring utf8_to_jstring(JNIEnv* env, const char* utf8) {
    if (!utf8) {
        static const jchar kEmpty = 0;
        return env->NewString(&kEmpty, 0);
    }
    const auto* data = reinterpret_cast<const unsigned char*>(utf8);
    const size_t n = std::strlen(utf8);
    std::vector<jchar> out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const int r = warpgrid::mobile::detail::utf8_classify_one(data + i, n - i, cp);
        if (r > 0) {
            if (cp <= 0xFFFFu) {
                out.push_back(static_cast<jchar>(cp));
            } else {
                cp -= 0x10000u;
                out.push_back(static_cast<jchar>(0xD800u | (cp >> 10)));
                out.push_back(static_cast<jchar>(0xDC00u | (cp & 0x3FFu)));
            }
            i += static_cast<size_t>(r);
        } else if (r == 0) {
            out.push_back(static_cast<jchar>(0xFFFDu));
            break;
        } else {
            out.push_back(static_cast<jchar>(0xFFFDu));
            i += static_cast<size_t>(-r);
        }
    }
    return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

// Strict UTF-16 jstring -> RFC 3629 UTF-8 conversion.
// Replaces unpaired high/low surrogates with U+FFFD and preserves JNI exceptions on failure.
static bool jstring_to_utf8(JNIEnv* env, jstring jstr, std::string& out) {
    out.clear();
    if (!jstr) return true;
    const jsize len = env->GetStringLength(jstr);
    if (env->ExceptionCheck()) return false;
    if (len <= 0) return true;
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (!chars || env->ExceptionCheck()) return false;

    out.reserve(static_cast<size_t>(len) * 2);
    for (jsize i = 0; i < len; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            // High surrogate: must pair with a following low surrogate, else U+FFFD.
            if (i + 1 < len && chars[i + 1] >= 0xDC00u && chars[i + 1] <= 0xDFFFu) {
                const uint32_t lo = chars[i + 1];
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                ++i;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            // Unpaired low surrogate -> U+FFFD.
            cp = 0xFFFDu;
        }

        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    env->ReleaseStringChars(jstr, chars);
    return !env->ExceptionCheck();
}

struct JniCallbackCtx {
    JNIEnv* env = nullptr;
    jobject callback_obj = nullptr;
    jmethodID on_token_bool = nullptr;
};

static int jni_token_trampoline(const char* utf8_piece, void* user_data) {
    auto* ctx = static_cast<JniCallbackCtx*>(user_data);
    if (!ctx || !ctx->env || !ctx->callback_obj || !ctx->on_token_bool) return 0;
    if (ctx->env->ExceptionCheck()) return 1;
    jstring jpiece = utf8_to_jstring(ctx->env, utf8_piece);
    if (!jpiece || ctx->env->ExceptionCheck()) return 1;
    const jboolean keep_going = ctx->env->CallBooleanMethod(ctx->callback_obj, ctx->on_token_bool, jpiece);
    ctx->env->DeleteLocalRef(jpiece);
    if (ctx->env->ExceptionCheck() || keep_going == JNI_FALSE) return 1;
    return 0;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeInit(JNIEnv* /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(wg_mobile_init());
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLoadModel(JNIEnv* env,
                                                         jobject /*thiz*/,
                                                         jstring model_path,
                                                         jint max_seq,
                                                         jint threads,
                                                         jboolean use_vulkan,
                                                         jint kv_q8) {
    std::string path;
    if (!jstring_to_utf8(env, model_path, path)) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
    return static_cast<jint>(wg_mobile_load_model(
        path.c_str(), static_cast<int>(max_seq), static_cast<int>(threads),
        use_vulkan == JNI_TRUE ? 1 : 0, static_cast<int>(kv_q8)));
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeGenerate(JNIEnv* env,
                                                        jobject /*thiz*/,
                                                        jstring prompt,
                                                        jint max_tokens,
                                                        jfloat temp,
                                                        jobject callback) {
    std::string prompt_utf8;
    if (!jstring_to_utf8(env, prompt, prompt_utf8)) return static_cast<jint>(WG_MOBILE_ERR_INVALID);

    JniCallbackCtx ctx;
    wg_mobile_token_cb cb = nullptr;
    if (callback != nullptr) {
        jclass cls = env->GetObjectClass(callback);
        if (!cls || env->ExceptionCheck()) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
        // Exact declared contract: fun onToken(piece: String): Boolean (never swallows Java exceptions).
        jmethodID mid = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(cls);
        if (!mid || env->ExceptionCheck()) return static_cast<jint>(WG_MOBILE_ERR_INVALID);
        ctx.env = env;
        ctx.callback_obj = callback;
        ctx.on_token_bool = mid;
        cb = &jni_token_trampoline;
    }

    return static_cast<jint>(wg_mobile_generate(
        prompt_utf8.c_str(), static_cast<int>(max_tokens), static_cast<float>(temp), cb, &ctx));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeCancel(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_cancel();
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_unload();
}

JNIEXPORT jboolean JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeIsLoaded(JNIEnv* /*env*/, jobject /*thiz*/) {
    return wg_mobile_is_loaded() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeHwInfoJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_hw_info_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeMetricsJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_metrics_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLastError(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_last_error());
}

}  // extern "C"
