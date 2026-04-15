/*
 * GrabXPU — memory grabber for Kunlun P800 XPU.
 *
 * Compile (inside the official P800 Docker image or with XRE SDK installed):
 *   g++ -O2 -std=c++17 gg.cpp -o gg -lxpurt -lpthread
 *
 * Usage:
 *   ./gg <mem_gb> <hours> <device_ids> <utilization> [script.sh]
 *
 * This file uses the Kunlun XRE runtime API (xpu/runtime.h).
 * If your SDK header paths differ, adjust -I flags accordingly.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <xpu/runtime.h>

#define sleep_ms(t) std::this_thread::sleep_for(std::chrono::milliseconds((long)(t)))

#define XPU_CHECK(call)                                                       \
    do {                                                                      \
        int err = (call);                                                     \
        if (err != 0) {                                                       \
            fprintf(stderr, "XPU error at %s:%d — code %d\n",                \
                    __FILE__, __LINE__, err);                                  \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

static const double BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0;
static const int MAX_DEV = 64;

/* -------------------------------------------------------------------------- */
/*  Simple device-side busy loop using XRE memory read/write.                 */
/*  Without XTDK we can't launch a custom kernel, so we repeatedly memcpy     */
/*  a buffer to itself through the host to create device traffic.             */
/* -------------------------------------------------------------------------- */

static void launch_workload(void* dev_buf, size_t occupy_size, int dev_id) {
    XPU_CHECK(xpu_set_device(dev_id));

    size_t chunk = occupy_size < (1 << 20) ? occupy_size : (1 << 20);
    std::vector<char> host(chunk);

    XPU_CHECK(xpu_memcpy(host.data(), dev_buf, chunk, XPU_DEVICE_TO_HOST));
    for (size_t i = 0; i < chunk; ++i)
        host[i]++;
    XPU_CHECK(xpu_memcpy(dev_buf, host.data(), chunk, XPU_HOST_TO_DEVICE));

    XPU_CHECK(xpu_wait());
}

/* -------------------------------------------------------------------------- */
/*  Argument parsing                                                          */
/* -------------------------------------------------------------------------- */

struct Config {
    float mem_gb;
    float total_hours;
    float utilization;
    std::vector<int> device_ids;
    std::string script_path;
};

static Config parse_args(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        printf("Usage: %s <mem_gb> <hours> <device_ids> <utilization> [script.sh]\n",
               argv[0]);
        exit(EXIT_FAILURE);
    }

    Config cfg{};
    sscanf(argv[1], "%f", &cfg.mem_gb);
    sscanf(argv[2], "%f", &cfg.total_hours);
    sscanf(argv[4], "%f", &cfg.utilization);

    int dev_count = 0;
    XPU_CHECK(xpu_device_count(&dev_count));

    std::string s(argv[3]);
    std::replace(s.begin(), s.end(), ',', ' ');
    std::istringstream ss(s);
    int id;
    while (ss >> id)
        cfg.device_ids.push_back(id);

    if (cfg.device_ids.size() == 1 && cfg.device_ids[0] == -1) {
        cfg.device_ids.clear();
        for (int i = 0; i < dev_count; ++i)
            cfg.device_ids.push_back(i);
    }

    for (int d : cfg.device_ids) {
        if (d < 0 || d >= dev_count) {
            fprintf(stderr, "Invalid device ID %d (%d devices available)\n",
                    d, dev_count);
            exit(EXIT_FAILURE);
        }
    }

    if (cfg.mem_gb <= 0) {
        fprintf(stderr, "Memory size must be positive: %.2f\n", cfg.mem_gb);
        exit(EXIT_FAILURE);
    }
    if (cfg.total_hours < 0) {
        fprintf(stderr, "Duration must be non-negative: %.2f\n", cfg.total_hours);
        exit(EXIT_FAILURE);
    }
    if (cfg.utilization <= 0.0f || cfg.utilization > 1.0f) {
        fprintf(stderr, "Utilization must be in (0.0, 1.0]: %.2f\n", cfg.utilization);
        exit(EXIT_FAILURE);
    }

    if (argc == 6)
        cfg.script_path = argv[5];

    printf("XPU memory (GB):       %.2f\n", cfg.mem_gb);
    printf("Occupied time (h):     %.2f\n", cfg.total_hours);
    printf("Target utilization:    %.0f%%\n", cfg.utilization * 100);
    if (cfg.script_path.empty()) {
        printf("Device IDs:            ");
        for (size_t i = 0; i < cfg.device_ids.size(); ++i)
            printf("%d%c", cfg.device_ids[i],
                   i + 1 == cfg.device_ids.size() ? '\n' : ',');
    } else {
        printf("Script path:           %s\n", cfg.script_path.c_str());
    }

    return cfg;
}

/* -------------------------------------------------------------------------- */
/*  Memory allocation with retry                                              */
/* -------------------------------------------------------------------------- */

static void allocate_mem(void* bufs[], size_t occupy_size,
                         const std::vector<int>& device_ids) {
    std::vector<bool> allocated(MAX_DEV, false);
    int attempt = 0;

    while (true) {
        printf("Try allocate XPU memory (attempt %d) >>>>>>>>>>>>>>>>>>>>\n",
               ++attempt);
        bool all_ok = true;
        for (int dev_id : device_ids) {
            if (allocated[dev_id])
                continue;
            XPU_CHECK(xpu_set_device(dev_id));
            int ret = xpu_malloc(&bufs[dev_id], occupy_size);
            if (ret != 0) {
                printf("  XPU-%d: Failed to allocate %.2f GB\n",
                       dev_id, occupy_size / BYTES_PER_GB);
                all_ok = false;
            } else {
                allocated[dev_id] = true;
                printf("  XPU-%d: Successfully allocated %.2f GB\n",
                       dev_id, occupy_size / BYTES_PER_GB);
            }
        }
        if (all_ok)
            break;
        sleep_ms(5000);
    }
    printf("Successfully allocated memory on all XPU devices!\n");
}

/* -------------------------------------------------------------------------- */
/*  Default workload — keep the device busy                                   */
/* -------------------------------------------------------------------------- */

static void run_default_workload(void* bufs[], size_t occupy_size,
                                 float total_hours, float utilization,
                                 const std::vector<int>& device_ids) {
    printf("Running default workload with target utilization: %.0f%% "
           ">>>>>>>>>>>>>>>>>>>>\n",
           utilization * 100);

    auto start = std::chrono::steady_clock::now();
    auto last_log = start;

    while (true) {
        auto t1 = std::chrono::high_resolution_clock::now();

        for (int dev_id : device_ids)
            launch_workload(bufs[dev_id], occupy_size, dev_id);

        auto t2 = std::chrono::high_resolution_clock::now();
        double on_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        if (utilization < 1.0f && on_ms > 0) {
            double off_ms = on_ms * (1.0 / utilization - 1.0);
            if (off_ms > 1.0)
                sleep_ms(off_ms);
        }

        auto now = std::chrono::steady_clock::now();
        double elapsed_h =
            std::chrono::duration<double, std::ratio<3600>>(now - start).count();
        if (elapsed_h >= total_hours)
            break;

        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_log)
                .count() > 10) {
            printf("Occupied time: %.2f hours (last iter: %.3f ms)\n",
                   elapsed_h, on_ms);
            last_log = now;
        }
    }

    for (int dev_id : device_ids) {
        XPU_CHECK(xpu_set_device(dev_id));
        xpu_free(bufs[dev_id]);
    }
}

/* -------------------------------------------------------------------------- */
/*  Custom script execution                                                   */
/* -------------------------------------------------------------------------- */

static void run_custom_script(void* bufs[],
                              const std::vector<int>& device_ids,
                              const std::string& script_path) {
    printf("Running custom script: %s >>>>>>>>>>>>>>>>>>>>\n",
           script_path.c_str());
    for (int dev_id : device_ids) {
        XPU_CHECK(xpu_set_device(dev_id));
        xpu_free(bufs[dev_id]);
    }

    std::string cmd = "sh " + script_path;
    std::system(cmd.c_str());
}

/* -------------------------------------------------------------------------- */

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);

    size_t occupy_size = (size_t)(cfg.mem_gb * BYTES_PER_GB);
    void* bufs[MAX_DEV];
    memset(bufs, 0, sizeof(bufs));

    allocate_mem(bufs, occupy_size, cfg.device_ids);

    if (cfg.script_path.empty()) {
        run_default_workload(bufs, occupy_size, cfg.total_hours,
                             cfg.utilization, cfg.device_ids);
    } else {
        run_custom_script(bufs, cfg.device_ids, cfg.script_path);
    }

    return 0;
}
