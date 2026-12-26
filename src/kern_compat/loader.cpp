#include "src/kern_compat/ops.h"
#include <dlfcn.h>
#include <unistd.h>
#include <filesystem>
#include <mutex>
#include <unordered_map>

namespace fp4::compat {

static std::string exe_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = 0;
    return std::filesystem::path(buf).parent_path().string();
}

const KernOps* load_plugin(const char* so_path, std::string* err) {
    static std::mutex mu;
    static std::unordered_map<std::string, const KernOps*> cache;
    std::lock_guard<std::mutex> lk(mu);

    std::string path = so_path ? so_path : "";
    if (!std::filesystem::exists(path)) {
        std::string alt = exe_dir() + "/" + std::filesystem::path(path).filename().string();
        if (std::filesystem::exists(alt)) path = alt;
    }
    if (auto it = cache.find(path); it != cache.end()) return it->second;

    dlerror();
    void* h = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!h) {
        const char* e = dlerror();
        if (err) *err = e ? e : "dlopen failed";
        return nullptr;
    }
    dlerror();
    void* sym = dlsym(h, "nibbler_kern_ops");
    if (!sym) {
        const char* e = dlerror();
        if (err) *err = e ? e : "dlsym(nibbler_kern_ops) failed";
        return nullptr;
    }
    auto fn = reinterpret_cast<PluginInitFn>(sym);
    const KernOps* ops = fn();
    if (!ops) {
        if (err) *err = "nibbler_kern_ops returned nullptr";
        return nullptr;
    }
    cache[path] = ops;
    return ops;
}

}  // namespace fp4::compat
