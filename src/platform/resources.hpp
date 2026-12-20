#pragma once
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <limits>
#ifdef __linux__
#include <sched.h>
#endif
namespace pencil {
// Pure profile predicate: a missing quota falls back to affinity, a present quota is
// capped by affinity, and unknown memory stays conservative (no tournament profile).
inline bool tournament_profile(double quota, int affinity, unsigned long long memory) {
    const double cores = quota > 0 ? std::min(quota, double(affinity)) : double(affinity);
    return affinity >= 2 && cores >= 1.99 && memory >= 1700ull * 1024 * 1024;
}
struct ResourceLimits {
    double cpu = 0;
    unsigned long long memory = 0;
    int affinity = 0;
    bool tournament() const { return tournament_profile(cpu, affinity, memory); }
    void cpu_limit(double n) {
        if (n > 0)
            cpu = cpu > 0 ? std::min(cpu, n) : n;
    }
    void memory_limit(unsigned long long n) {
        if (n > 0 && n < (1ull << 60))
            memory = memory ? std::min(memory, n) : n;
    }
};
inline std::string resource_text(const std::string &path) {
    std::ifstream f(path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
inline void read_resource_directory(ResourceLimits &r, const std::string &p, bool v2) {
    try {
        if (v2) {
            std::istringstream s(resource_text(p + "/cpu.max"));
            std::string q;
            double period;
            if (s >> q >> period && q != "max" && period > 0)
                r.cpu_limit(std::stod(q) / period);
            auto m = resource_text(p + "/memory.max");
            if (!m.empty() && m.find("max") == std::string::npos)
                r.memory_limit(std::stoull(m));
        } else {
            auto q = resource_text(p + "/cpu.cfs_quota_us"), t = resource_text(p + "/cpu.cfs_period_us");
            if (!q.empty() && !t.empty() && std::stod(t) > 0)
                r.cpu_limit(std::stod(q) / std::stod(t));
            auto m = resource_text(p + "/memory.limit_in_bytes");
            if (!m.empty())
                r.memory_limit(std::stoull(m));
        }
    } catch (const std::exception &) {
    } // Unavailable/malformed probes retain the conservative profile.
}
inline ResourceLimits detect_resources() {
    ResourceLimits r;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        r.affinity = CPU_COUNT(&set);
    read_resource_directory(r, "/sys/fs/cgroup", true);
    std::istringstream groups(resource_text("/proc/self/cgroup"));
    std::string line;
    while (std::getline(groups, line)) {
        auto a = line.find(':');
        auto b = line.find(':', a == std::string::npos ? 0 : a + 1);
        if (a == std::string::npos || b == std::string::npos)
            continue;
        auto controllers = line.substr(a + 1, b - a - 1), rel = line.substr(b + 1);
        if (rel.empty() || rel[0] != '/' || rel.find("..") != std::string::npos)
            continue;
        bool v2 = controllers.empty();
        std::string root = v2                                                ? "/sys/fs/cgroup"
                           : controllers.find("memory") != std::string::npos ? "/sys/fs/cgroup/memory"
                                                                             : "/sys/fs/cgroup/cpu";
        if (!v2 && controllers.find("cpu") == std::string::npos &&
            controllers.find("memory") == std::string::npos)
            continue;
        for (;;) {
            read_resource_directory(r, root + rel, v2);
            if (rel == "/")
                break;
            auto slash = rel.find_last_of('/');
            rel = slash == 0 ? "/" : rel.substr(0, slash);
        }
    }
    if (r.affinity > 0)
        r.cpu = r.cpu > 0 ? std::min(r.cpu, double(r.affinity)) : double(r.affinity);
#endif
    return r;
}
} // namespace pencil
