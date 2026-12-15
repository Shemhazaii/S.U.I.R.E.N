// ELF wrapper for tauri's cached linuxdeploy that keeps CUDA out of the
// AppImage. Strategy (linuxdeploy has no way to make its INPUT plugins
// honour --exclude-library, and its nested-AppImage patcher corrupts
// shell-script wrappers, hence this compiled ELF):
//
// 1. Run the real linuxdeploy (payload) WITHOUT "--output appimage"
//    (tauri passes that; we strip it) plus --exclude-library patterns so
//    the main libdep pass skips the CUDA stack.
// 2. After linuxdeploy finishes, delete CUDA/driver libraries that input
//    plugins (gtk) deployed anyway, plus system duplicates of our bundled
//    llama .so files.
// 3. Invoke linuxdeploy-plugin-appimage.AppImage ourselves to produce the
//    <AppDir>-x86_64.AppImage that tauri then renames as usual.
//
// Install: compile and write over
//   ~/.cache/tauri/linuxdeploy-<hash>-x86_64/linuxdeploy-<hash>-x86_64.AppImage
// keeping the real binary alongside as linuxdeploy-<hash>-x86_64.real.AppImage.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <glob.h>

#define CACHE_DIR "/home/shemhazai/.cache/tauri/linuxdeploy-07333c6-x86_64"

static const char *PAYLOAD =
    CACHE_DIR "/linuxdeploy-07333c6-x86_64.real.AppImage";

static void sq_append(char *dst, size_t dstsz, const char *s) {
    // append shell-single-quoted s to dst if it fits
    size_t l = strlen(dst);
    int ok = 1;
    if (l + strlen(s) * 2 + 3 >= dstsz) ok = 0;
    if (ok) {
        strncat(dst, "'", dstsz - l - 1);
        l = strlen(dst);
        for (; *s; s++) {
            if (*s == '\'') strncat(dst, "'\\''", dstsz - strlen(dst) - 1);
            else { char c[2] = { *s, 0 }; strncat(dst, c, dstsz - strlen(dst) - 1); }
        }
        strncat(dst, "' ", dstsz - strlen(dst) - 1);
    }
}

int main(int argc, char **argv) {
    char dir[4096];
    const char *slash = strrchr(argv[0], '/');
    if (!slash) { fprintf(stderr, "wrapper: bad argv[0]\n"); return 1; }
    int dlen = (int)(slash - argv[0]);
    if (dlen <= 0 || dlen >= (int)sizeof(dir)) { fprintf(stderr, "wrapper: bad argv[0]\n"); return 1; }
    memcpy(dir, argv[0], (size_t)dlen);
    dir[dlen] = '\0';

    // Ensure the payload sits next to us (linuxdeploy unpacks plugins next to
    // its own /proc/self/exe, and tauri runs this wrapper from tools/).
    char local[4200];
    snprintf(local, sizeof(local), "%s/linuxdeploy-payload.real.AppImage", dir);
    if (access(local, X_OK) != 0) {
        char cmd[8500];
        snprintf(cmd, sizeof(cmd), "cp '%s' '%s' && chmod +x '%s'", PAYLOAD, local, local);
        if (system(cmd) != 0) return 127;
    }

    // Find --appdir value for the cleanup + plugin steps.
    char appdir[4096] = "";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--appdir") == 0 && i + 1 < argc) {
            snprintf(appdir, sizeof(appdir), "%s", argv[i + 1]);
            break;
        }
        if (strncmp(argv[i], "--appdir=", 9) == 0) {
            snprintf(appdir, sizeof(appdir), "%s", argv[i] + 9);
            break;
        }
    }
    if (!appdir[0]) { fprintf(stderr, "wrapper: no --appdir found\n"); return 2; }

    // Make tauri's nested resource dirs (usr/lib/<product>/llama, /ort)
    // visible to linuxdeploy + the gtk plugin's dependency scan, else the
    // scan aborts on the sidecars' llama links ("Could not find dependency").
    {
        const char *pats[] = { "/usr/lib/*/llama", "/usr/lib/*/llama/backends", "/usr/lib/*/ort" };
        for (int k = 0; k < 3; k++) {
            char pat[4300];
            snprintf(pat, sizeof(pat), "%s%s", appdir, pats[k]);
            glob_t g;
            if (glob(pat, 0, NULL, &g) == 0) {
                for (size_t i = 0; i < g.gl_pathc; i++) {
                    const char *cur = getenv("LD_LIBRARY_PATH");
                    char buf[9000];
                    snprintf(buf, sizeof(buf), "%s%s%s", cur ? cur : "", cur ? ":" : "", g.gl_pathv[i]);
                    setenv("LD_LIBRARY_PATH", buf, 1);
                }
                globfree(&g);
            }
        }
    }

    // Build payload command: all original args EXCEPT "--output appimage"
    // (we run the appimage plugin ourselves after cleanup), + excludes.
    char cmd[16384] = "";
    sq_append(cmd, sizeof(cmd), local);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--output") == 0 && i + 1 < argc && strcmp(argv[i + 1], "appimage") == 0) { i++; continue; }
        if (strncmp(argv[i], "--output=appimage", 17) == 0) continue;
        sq_append(cmd, sizeof(cmd), argv[i]);
    }
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libcuda.so.*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libcublas*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libcudart*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libnvidia*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libggml*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libllama*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libmtmd*");
    // ldd reports unresolvable deps as bare names (no slash) — the
    // path-style patterns above miss them, making the libdep pass abort
    // on our sidecar's llama links (they ship as tauri resources instead).
    sq_append(cmd, sizeof(cmd), "--exclude-library=libggml*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libllama*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libmtmd*");
    // CUDA math libs: the GPU runtime is no longer bundled at all (lazy
    // pack in <app_data>/runtime-libs), but belt-and-braces the bare-name
    // pattern in case any staged ELF still NEEDs them — path-style
    // patterns alone miss ldd's bare-name reporting.
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libcurand*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libcublas*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libcurand*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libcudart*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libcuda.so.*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libnvidia*");
    // NB: do NOT exclude libcudnn.so.9 — the sidecar has a load-time NEEDED
    // link to the thin cudnn frontend (the cudnn9 dispatcher, ~100 KB);
    // removing it from the bundle kills the engine at spawn. The heavyweight
    // cudnn module libs are never scanned (nothing links them).
    // The ORT TensorRT provider is shipped inert: its nvinfer deps resolve
    // at RUNTIME from <app_data>/trt-libs, not inside the AppImage.
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libnvinfer*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=*/libnvonnxparser*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libnvinfer*");
    sq_append(cmd, sizeof(cmd), "--exclude-library=libnvonnxparser*");
    // The gtk plugin's "deploy dependencies for existing files" pass ignores
    // --exclude-library, and the inert ORT TensorRT provider resolves
    // libnvinfer/libnvonnxparser only at RUNTIME (from <app_data>/trt-libs).
    // Hide the provider while the payload scans, then put it back so
    // appimagetool still packs it.
    {
        char mv[9000];
        snprintf(mv, sizeof(mv),
            "for f in \"%s\"/usr/lib/*/ort/libonnxruntime_providers_tensorrt.so; do "
            "[ -f \"$f\" ] && mv \"$f\" /tmp/ldwrap_trt_prov_$$.so; done; true",
            appdir);
        if (system(mv) != 0) fprintf(stderr, "wrapper: stash warning\n");
    }
    int rc = system(cmd);
    if (rc != 0) { fprintf(stderr, "wrapper: payload rc=%d\n", rc); return (rc >> 8) ? (rc >> 8) : 1; }
    {
        char back[9000];
        snprintf(back, sizeof(back),
            "for d in \"%s\"/usr/lib/*/ort; do "
            "[ -d \"$d\" ] && for s in /tmp/ldwrap_trt_prov_*.so; do "
            "[ -f \"$s\" ] && cp \"$s\" \"$d/libonnxruntime_providers_tensorrt.so\" && chmod 755 \"$d/libonnxruntime_providers_tensorrt.so\"; "
            "done; done; rm -f /tmp/ldwrap_trt_prov_*.so; true",
            appdir);
        if (system(back) != 0) fprintf(stderr, "wrapper: restore warning\n");
    }
    // Strip whatever input plugins still deployed of the CUDA stack and the
    // system duplicates of the bundled llama libs (runtime keeps its own set
    // in the resource dir; libcuda/cublas must come from the host driver).
    char clean[9000];
    snprintf(clean, sizeof(clean),
             "rm -f '%s/usr/lib/'libcublas* '%s/usr/lib/'libcudart* '%s/usr/lib/'libcuda.so.* "
             "'%s/usr/lib/'libnvidia* '%s/usr/lib/'libglxserver_nvidia* "
             "'%s/usr/lib/'libggml* '%s/usr/lib/'libllama* '%s/usr/lib/'libmtmd* "
             "2>/dev/null; true",
             appdir, appdir, appdir, appdir, appdir, appdir, appdir, appdir);
    if (system(clean) != 0) { fprintf(stderr, "wrapper: cleanup failed\n"); return 3; }

    // tauri copies the AppDir tree with restrictive modes (0770); appimagetool
    // then refuses (exit 2, output swallowed) — normalize perms first.
    char fix[5000];
    snprintf(fix, sizeof(fix), "chmod -R a+rX '%s' 2>/dev/null; true", appdir);
    if (system(fix) != 0) { fprintf(stderr, "wrapper: chmod failed\n"); return 4; }

    // Produce the AppImage ourselves.
    char plug[9000];
    snprintf(plug, sizeof(plug), "'%s/linuxdeploy-plugin-appimage.AppImage' --appdir '%s'", dir, appdir);
    rc = system(plug);
    return (rc >> 8) ? (rc >> 8) : (rc ? 1 : 0);
}
