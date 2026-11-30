/*
 * pipemon: low-overhead pipeline monitor for Jetson (see ../README.md).
 *
 *   pipemon daemon --out DIR [options]   sample the system, receive pipeline events, write CSVs
 *   pipemon mark KIND [COMPONENT] [ITEM] [k=v ...]   send one event (for shell scripts)
 *   pipemon probe [--nvmap-path P]       show which data sources exist, with one sample each
 *
 * Events arrive as one text line per Unix datagram:
 *   v1 <t_mono_ns> <kind> <component|-> <item|-> [key=value ...]
 * The sender's pid/uid come from the kernel (SCM_CREDENTIALS), already translated
 * into this (host) pid namespace, so containerised senders need not know their pid.
 *
 * Single-threaded: poll() on the socket and three timerfds. Files are opened once
 * and re-read with pread(); nothing is allocated in the sampling path.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <glob.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/timerfd.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#define VERSION "0.1.0"
#define DEFAULT_SOCK "/run/pipemon/pipemon.sock"
#define DEFAULT_NVMAP "/sys/kernel/debug/nvmap/iovmm/clients"
#define MSG_MAX 512
#define MAX_PROCS 64
#define MAX_SPANS 512
#define MAX_NVMAP 512
#define NAME_LEN 64
#define EXTRA_LEN 400

typedef long long ll;

static ll now_ns(clockid_t clk) {
    struct timespec ts;
    clock_gettime(clk, &ts);
    return (ll)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void die(const char *what) {
    fprintf(stderr, "pipemon: %s: %s\n", what, strerror(errno));
    exit(1);
}

/* ---------- small file helpers ---------- */

static int open_ro(const char *path) {
    return (path && *path) ? open(path, O_RDONLY | O_CLOEXEC) : -1;
}

/* Read a whole (proc/sys/debugfs) file from offset 0 into buf; returns length or -1. */
static ssize_t read_all_fd(int fd, char *buf, size_t cap) {
    size_t off = 0;
    if (fd < 0 || cap == 0) return -1;
    while (off < cap - 1) {
        ssize_t n = pread(fd, buf + off, cap - 1 - off, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        off += (size_t)n;
    }
    buf[off] = '\0';
    return (ssize_t)off;
}

static ssize_t read_path(const char *path, char *buf, size_t cap) {
    int fd = open_ro(path);
    ssize_t n = read_all_fd(fd, buf, cap);
    if (fd >= 0) close(fd);
    return n;
}

static int read_ll_fd(int fd, ll *out) {
    char b[64];
    char *end;
    if (read_all_fd(fd, b, sizeof b) <= 0) return -1;
    errno = 0;
    ll v = strtoll(b, &end, 10);
    if (end == b || errno) return -1;
    *out = v;
    return 0;
}

static int glob_first(const char *pattern, char *out, size_t n) {
    glob_t g;
    int rc = glob(pattern, 0, NULL, &g);
    if (rc != 0 || g.gl_pathc == 0) {
        if (rc == 0) globfree(&g);
        return -1;
    }
    snprintf(out, n, "%s", g.gl_pathv[0]);
    globfree(&g);
    return 0;
}

static void chomp(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ')) s[--n] = '\0';
}

/* ---------- data sources (same as random-input-profile/bench/sysfs_sampler.py) ---------- */

static const char *GPU_LOAD_PATTERNS[] = {
    "/sys/devices/platform/bus@0/17000000.gpu/load",
    "/sys/devices/platform/17000000.g*/load",
    "/sys/devices/gpu.0/load",
};
static const char *RAIL_LABELS[2] = {"VDD_IN", "VDD_CPU_GPU_CV"};

struct sources {
    int gpu_load, gpu_freq, gpu_temp, meminfo, stat, nvmap;
    int rail_v[2], rail_i[2];
    char gpu_load_path[PATH_MAX], gpu_freq_path[PATH_MAX], gpu_temp_path[PATH_MAX];
    char nvmap_path[PATH_MAX], rail_path[2][PATH_MAX];
};

static void discover(struct sources *s, const char *nvmap_path) {
    char p[PATH_MAX - 64], label[64]; /* smaller than the PATH_MAX targets it is copied into */
    memset(s, 0, sizeof *s);
    s->gpu_load = s->gpu_freq = s->gpu_temp = s->nvmap = -1;
    for (int i = 0; i < 2; i++) s->rail_v[i] = s->rail_i[i] = -1;

    for (size_t i = 0; i < sizeof GPU_LOAD_PATTERNS / sizeof *GPU_LOAD_PATTERNS; i++)
        if (glob_first(GPU_LOAD_PATTERNS[i], s->gpu_load_path, sizeof s->gpu_load_path) == 0) break;
    s->gpu_load = open_ro(s->gpu_load_path);

    if (glob_first("/sys/class/devfreq/17000000.g*", p, sizeof p) == 0) {
        snprintf(s->gpu_freq_path, sizeof s->gpu_freq_path, "%s/cur_freq", p);
        s->gpu_freq = open_ro(s->gpu_freq_path);
    }

    glob_t g;
    if (glob("/sys/class/thermal/thermal_zone*", 0, NULL, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc && s->gpu_temp < 0; i++) {
            snprintf(p, sizeof p, "%s/type", g.gl_pathv[i]);
            if (read_path(p, label, sizeof label) > 0) {
                chomp(label);
                if (strcmp(label, "gpu-thermal") == 0) {
                    snprintf(s->gpu_temp_path, sizeof s->gpu_temp_path, "%s/temp", g.gl_pathv[i]);
                    s->gpu_temp = open_ro(s->gpu_temp_path);
                }
            }
        }
        globfree(&g);
    }

    if (glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*/in*_label", 0, NULL, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; i++) {
            if (read_path(g.gl_pathv[i], label, sizeof label) <= 0) continue;
            chomp(label);
            for (int r = 0; r < 2; r++) {
                if (strcmp(label, RAIL_LABELS[r]) != 0 || s->rail_v[r] >= 0) continue;
                const char *base = strrchr(g.gl_pathv[i], '/');
                int ch;
                if (!base || sscanf(base, "/in%d_label", &ch) != 1) continue;
                int dirlen = (int)(base - g.gl_pathv[i]);
                snprintf(s->rail_path[r], sizeof s->rail_path[r], "%.*s/in%d_input", dirlen, g.gl_pathv[i], ch);
                s->rail_v[r] = open_ro(s->rail_path[r]);
                snprintf(p, sizeof p, "%.*s/curr%d_input", dirlen, g.gl_pathv[i], ch);
                s->rail_i[r] = open_ro(p);
            }
        }
        globfree(&g);
    }

    s->meminfo = open_ro("/proc/meminfo");
    s->stat = open_ro("/proc/stat");
    snprintf(s->nvmap_path, sizeof s->nvmap_path, "%s", nvmap_path);
    s->nvmap = open_ro(s->nvmap_path);
}

static int ram_used_kb(int fd, ll *out) {
    char b[8192];
    ll total = -1, avail = -1;
    if (read_all_fd(fd, b, sizeof b) <= 0) return -1;
    char *m = strstr(b, "MemTotal:"), *a = strstr(b, "MemAvailable:");
    if (m) total = strtoll(m + 9, NULL, 10);
    if (a) avail = strtoll(a + 13, NULL, 10);
    if (total < 0 || avail < 0) return -1;
    *out = total - avail;
    return 0;
}

/* busy and total jiffies from the aggregate "cpu " line */
static int cpu_times(int fd, ll *busy, ll *total) {
    char b[4096];
    ll v[10] = {0};
    if (read_all_fd(fd, b, sizeof b) <= 0 || strncmp(b, "cpu ", 4) != 0) return -1;
    int n = sscanf(b + 4, "%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld",
                   &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]);
    if (n < 4) return -1;
    ll t = 0;
    for (int i = 0; i < n && i < 8; i++) t += v[i]; /* guest fields are already in user/nice */
    *total = t;
    *busy = t - v[3] - (n > 4 ? v[4] : 0);
    return 0;
}

/* ---------- per-process state ---------- */

struct proc {
    int pid, alive, statm_fd;
    ll rss_kb, nvmap_kb;
    char comm[NAME_LEN];
};

struct span {
    int used, pid;
    char comp[NAME_LEN], item[NAME_LEN];
    ll t_start, start_rss, peak_rss, start_nvmap, peak_nvmap;
};

struct nvmap_entry {
    int pid;
    ll kb;
};

static struct proc procs[MAX_PROCS];
static int nprocs;
static struct span spans[MAX_SPANS];
static struct nvmap_entry nvmap_tab[MAX_NVMAP];
static int nvmap_n, nvmap_ok;
static ll page_kb, clk_tck;

static struct {
    ll received, malformed, events, sys_samples, proc_samples, span_overflow, proc_overflow;
} counts;

static FILE *f_events, *f_sys, *f_proc;
static int hwm_reset;
static volatile sig_atomic_t stop_flag;

static ll read_rss_kb(struct proc *p) {
    char b[256];
    ll size, resident;
    if (read_all_fd(p->statm_fd, b, sizeof b) <= 0) return -1;
    if (sscanf(b, "%lld %lld", &size, &resident) != 2) return -1;
    return resident * page_kb;
}

static ll read_hwm_kb(int pid) {
    char path[64], b[4096];
    snprintf(path, sizeof path, "/proc/%d/status", pid);
    if (read_path(path, b, sizeof b) <= 0) return -1;
    char *h = strstr(b, "VmHWM:");
    return h ? strtoll(h + 6, NULL, 10) : -1;
}

/* Process start as CLOCK_MONOTONIC ns: /proc/<pid>/stat field 22 is ticks since boot. */
static ll proc_start_mono_ns(int pid) {
    char path[64], b[2048];
    snprintf(path, sizeof path, "/proc/%d/stat", pid);
    if (read_path(path, b, sizeof b) <= 0) return -1;
    char *s = strrchr(b, ')'); /* comm may contain spaces and parentheses */
    if (!s) return -1;
    s++;
    ll start = -1;
    char *save = NULL;
    int field = 3;
    for (char *t = strtok_r(s, " ", &save); t; t = strtok_r(NULL, " ", &save), field++) {
        if (field == 22) {
            start = strtoll(t, NULL, 10);
            break;
        }
    }
    if (start < 0) return -1;
    ll boot_minus_mono = now_ns(CLOCK_BOOTTIME) - now_ns(CLOCK_MONOTONIC);
    return start * (1000000000LL / clk_tck) - boot_minus_mono;
}

/* Parse nvmap clients ("CLIENT PROCESS PID SIZE" lines, e.g. "user python3 1234 102400K"). */
static void parse_nvmap(struct sources *s) {
    static char b[1 << 17];
    if (s->nvmap < 0) return;
    if (read_all_fd(s->nvmap, b, sizeof b) < 0) {
        nvmap_ok = 0;
        return;
    }
    nvmap_n = 0;
    char *save_line = NULL;
    for (char *line = strtok_r(b, "\n", &save_line); line; line = strtok_r(NULL, "\n", &save_line)) {
        char *tok[16];
        int nt = 0;
        char *save = NULL;
        for (char *t = strtok_r(line, " \t", &save); t && nt < 16; t = strtok_r(NULL, " \t", &save)) tok[nt++] = t;
        if (nt < 3 || strcmp(tok[0], "CLIENT") == 0 || strcmp(tok[0], "total") == 0) continue;
        char *end;
        ll size = strtoll(tok[nt - 1], &end, 10);
        if (end == tok[nt - 1]) continue;
        if (*end == 'M') size *= 1024;
        else if (*end == 'G') size *= 1024 * 1024;
        else if (*end == 'B' || *end == '\0') size /= 1024;
        char *pend;
        long pid = strtol(tok[nt - 2], &pend, 10);
        if (*pend != '\0' || pid <= 0) continue;
        int k;
        for (k = 0; k < nvmap_n && nvmap_tab[k].pid != pid; k++) {}
        if (k == nvmap_n) {
            if (nvmap_n == MAX_NVMAP) continue;
            nvmap_tab[nvmap_n].pid = (int)pid;
            nvmap_tab[nvmap_n].kb = 0;
            nvmap_n++;
        }
        nvmap_tab[k].kb += size;
    }
    nvmap_ok = 1;
    for (int i = 0; i < nprocs; i++) {
        procs[i].nvmap_kb = 0; /* a tracked process absent from the table has no GPU allocations */
        for (int k = 0; k < nvmap_n; k++)
            if (nvmap_tab[k].pid == procs[i].pid) procs[i].nvmap_kb = nvmap_tab[k].kb;
    }
}

static void fmt_ll(char *buf, size_t n, ll v, int valid) {
    if (valid) snprintf(buf, n, "%lld", v);
    else buf[0] = '\0';
}

static void write_event(ll t_ns, ll recv_ns, int pid, long uid, const char *kind, const char *comp, const char *item,
                        const char *rss, const char *hwm, const char *nvm, const char *peak_rss,
                        const char *peak_nvm, const char *span_ns, const char *extra) {
    fprintf(f_events, "%lld,%lld,%d,%ld,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", t_ns, recv_ns, pid, uid, kind, comp, item,
            rss, hwm, nvm, peak_rss, peak_nvm, span_ns, extra);
    counts.events++;
}

static struct proc *find_proc(int pid) {
    for (int i = 0; i < nprocs; i++)
        if (procs[i].pid == pid && procs[i].alive) return &procs[i];
    return NULL;
}

static struct proc *track_proc(int pid, long uid, const char *comp) {
    struct proc *p = find_proc(pid);
    if (p || pid <= 0) return p;
    if (nprocs == MAX_PROCS) {
        /* reuse the slot of an exited process */
        for (int i = 0; i < nprocs && !p; i++)
            if (!procs[i].alive) p = &procs[i];
        if (!p) {
            counts.proc_overflow++;
            return NULL;
        }
    } else {
        p = &procs[nprocs++];
    }
    char path[64];
    memset(p, 0, sizeof *p);
    p->pid = pid;
    p->alive = 1;
    snprintf(path, sizeof path, "/proc/%d/statm", pid);
    p->statm_fd = open_ro(path);
    snprintf(path, sizeof path, "/proc/%d/comm", pid);
    if (read_path(path, p->comm, sizeof p->comm) > 0) chomp(p->comm);
    for (char *c = p->comm; *c; c++)
        if (*c == ',' || *c == ' ' || *c == '"') *c = '_';
    if (!p->comm[0]) snprintf(p->comm, sizeof p->comm, "-");
    p->rss_kb = read_rss_kb(p);
    for (int k = 0; k < nvmap_n; k++)
        if (nvmap_tab[k].pid == pid) p->nvmap_kb = nvmap_tab[k].kb;

    char extra[64];
    snprintf(extra, sizeof extra, "proc_start_ns=%lld", proc_start_mono_ns(pid));
    ll t = now_ns(CLOCK_MONOTONIC);
    write_event(t, t, pid, uid, "proc_seen", comp, p->comm, "", "", "", "", "", "", extra);
    return p;
}

/* ---------- disk footprint ---------- */

static ll du_bytes, du_apparent, du_files;

static int du_cb(const char *path, const struct stat *st, int flag, struct FTW *ftw) {
    (void)path;
    (void)ftw;
    if (flag == FTW_NS) return 0;
    du_bytes += (ll)st->st_blocks * 512;
    if (S_ISREG(st->st_mode)) {
        du_apparent += st->st_size;
        du_files++;
    }
    return 0;
}

static void record_disk(int pid, long uid, const char *comp, const char *path) {
    char full[PATH_MAX + 64], extra[EXTRA_LEN];
    if (pid > 0 && path[0] == '/') snprintf(full, sizeof full, "/proc/%d/root%s", pid, path);
    else if (pid > 0) snprintf(full, sizeof full, "/proc/%d/cwd/%s", pid, path);
    else snprintf(full, sizeof full, "%s", path);
    du_bytes = du_apparent = du_files = 0;
    if (nftw(full, du_cb, 32, FTW_PHYS) != 0)
        snprintf(extra, sizeof extra, "error=%s", strerror(errno));
    else
        snprintf(extra, sizeof extra, "disk_kb=%lld;apparent_kb=%lld;files=%lld", du_bytes / 1024, du_apparent / 1024,
                 du_files);
    for (char *c = extra; *c; c++)
        if (*c == ',' || *c == ' ') *c = '_';
    ll t = now_ns(CLOCK_MONOTONIC);
    write_event(t, t, pid, uid, "disk", comp, path, "", "", "", "", "", "", extra);
}

/* ---------- message handling ---------- */

static const char *KINDS[] = {"register", "load_start", "ready", "span_start", "span_end", "mark", "shutdown"};

static int valid_kind(const char *k) {
    for (size_t i = 0; i < sizeof KINDS / sizeof *KINDS; i++)
        if (strcmp(k, KINDS[i]) == 0) return 1;
    return 0;
}

static void sanitize(char *s) {
    for (; *s; s++)
        if (*s == ',' || *s == '"' || *s == '\r' || *s == '\t') *s = '_';
}

static void handle_msg(char *msg, int pid, long uid, ll recv_ns, struct sources *src, uid_t allowed_uid) {
    char *tok[64];
    int nt = 0;
    char *save = NULL;
    counts.received++;
    for (char *t = strtok_r(msg, " \n", &save); t && nt < 64; t = strtok_r(NULL, " \n", &save)) tok[nt++] = t;
    char *end;
    if (nt < 5 || strcmp(tok[0], "v1") != 0 || !valid_kind(tok[2])) {
        counts.malformed++;
        return;
    }
    ll t_ns = strtoll(tok[1], &end, 10);
    if (*end != '\0' || t_ns <= 0) {
        counts.malformed++;
        return;
    }
    const char *kind = tok[2];
    char comp[NAME_LEN], item[NAME_LEN], extra[EXTRA_LEN] = "";
    snprintf(comp, sizeof comp, "%s", tok[3]);
    snprintf(item, sizeof item, "%s", tok[4]);
    sanitize(comp);
    sanitize(item);
    size_t used = 0;
    for (int i = 5; i < nt && used + 2 < sizeof extra; i++) {
        int w = snprintf(extra + used, sizeof extra - used, "%s%s", used ? ";" : "", tok[i]);
        if (w < 0) break;
        used += (size_t)w;
        if (used >= sizeof extra) used = sizeof extra - 1;
    }
    sanitize(extra);

    if (strcmp(kind, "shutdown") == 0) {
        if (uid == 0 || (uid_t)uid == allowed_uid || (uid_t)uid == getuid()) stop_flag = 1;
        else snprintf(extra, sizeof extra, "refused=uid");
        write_event(t_ns, recv_ns, pid, uid, kind, comp, item, "", "", "", "", "", "", extra);
        return;
    }
    if (strcmp(kind, "mark") == 0) { /* marks (eval script, runner) do not start process tracking */
        write_event(t_ns, recv_ns, pid, uid, kind, comp, item, "", "", "", "", "", "", extra);
        return;
    }

    struct proc *p = track_proc(pid, uid, comp);
    char rss[32] = "", hwm[32] = "", nvm[32] = "", peak_rss[32] = "", peak_nvm[32] = "", span_ns[32] = "";
    if (p) {
        ll r = read_rss_kb(p);
        if (r >= 0) p->rss_kb = r;
        parse_nvmap(src);
        fmt_ll(rss, sizeof rss, p->rss_kb, r >= 0);
        fmt_ll(hwm, sizeof hwm, read_hwm_kb(pid), 1);
        fmt_ll(nvm, sizeof nvm, p->nvmap_kb, nvmap_ok);
        if (strcmp(hwm, "-1") == 0) hwm[0] = '\0';
    }

    if (strcmp(kind, "span_start") == 0 && p) {
        int k;
        for (k = 0; k < MAX_SPANS && spans[k].used; k++) {}
        if (k == MAX_SPANS) {
            counts.span_overflow++;
        } else {
            struct span *s = &spans[k];
            s->used = 1;
            s->pid = pid;
            snprintf(s->comp, sizeof s->comp, "%s", comp);
            snprintf(s->item, sizeof s->item, "%s", item);
            s->t_start = t_ns;
            s->start_rss = s->peak_rss = p->rss_kb;
            s->start_nvmap = s->peak_nvmap = p->nvmap_kb;
        }
        if (hwm_reset) {
            char path[64];
            snprintf(path, sizeof path, "/proc/%d/clear_refs", pid);
            int fd = open(path, O_WRONLY | O_CLOEXEC);
            if (fd >= 0) {
                if (write(fd, "5", 1) != 1) {}
                close(fd);
            }
        }
    } else if (strcmp(kind, "span_end") == 0 && p) {
        int k;
        for (k = 0; k < MAX_SPANS; k++)
            if (spans[k].used && spans[k].pid == pid && strcmp(spans[k].comp, comp) == 0 &&
                strcmp(spans[k].item, item) == 0)
                break;
        if (k < MAX_SPANS) {
            struct span *s = &spans[k];
            if (p->rss_kb > s->peak_rss) s->peak_rss = p->rss_kb;
            if (p->nvmap_kb > s->peak_nvmap) s->peak_nvmap = p->nvmap_kb;
            fmt_ll(peak_rss, sizeof peak_rss, s->peak_rss, 1);
            fmt_ll(peak_nvm, sizeof peak_nvm, s->peak_nvmap, nvmap_ok);
            fmt_ll(span_ns, sizeof span_ns, t_ns - s->t_start, 1);
            s->used = 0;
        } else if (used + 12 < sizeof extra) {
            snprintf(extra + used, sizeof extra - used, "%sunmatched=1", used ? ";" : "");
        }
    }

    write_event(t_ns, recv_ns, pid, uid, kind, comp, item, rss, hwm, nvm, peak_rss, peak_nvm, span_ns, extra);

    if (strcmp(kind, "register") == 0) {
        for (int i = 5; i < nt; i++)
            if (strncmp(tok[i], "path=", 5) == 0 && tok[i][5]) record_disk(pid, uid, comp, tok[i] + 5);
    }
}

/* ---------- sampling ---------- */

static ll cpu_prev_busy = -1, cpu_prev_total = -1;

static void sample(struct sources *s) {
    ll t = now_ns(CLOCK_MONOTONIC), v, busy, total;
    char gl[32] = "", gf[32] = "", ram[32] = "", cpu[32] = "", pw[2][32] = {"", ""}, temp[32] = "";
    if (read_ll_fd(s->gpu_load, &v) == 0) snprintf(gl, sizeof gl, "%.1f", v / 10.0);
    if (read_ll_fd(s->gpu_freq, &v) == 0) snprintf(gf, sizeof gf, "%.0f", v / 1e6);
    if (ram_used_kb(s->meminfo, &v) == 0) snprintf(ram, sizeof ram, "%.1f", v / 1024.0);
    if (cpu_times(s->stat, &busy, &total) == 0) {
        if (cpu_prev_total >= 0 && total > cpu_prev_total)
            snprintf(cpu, sizeof cpu, "%.1f", 100.0 * (double)(busy - cpu_prev_busy) / (double)(total - cpu_prev_total));
        cpu_prev_busy = busy;
        cpu_prev_total = total;
    }
    for (int r = 0; r < 2; r++) {
        ll mv, ma;
        if (read_ll_fd(s->rail_v[r], &mv) == 0 && read_ll_fd(s->rail_i[r], &ma) == 0)
            snprintf(pw[r], sizeof pw[r], "%.0f", (double)mv * (double)ma / 1000.0);
    }
    if (read_ll_fd(s->gpu_temp, &v) == 0) snprintf(temp, sizeof temp, "%.1f", v / 1000.0);
    fprintf(f_sys, "%lld,%s,%s,%s,%s,%s,%s,%s\n", t, gl, gf, ram, cpu, pw[0], pw[1], temp);
    counts.sys_samples++;

    for (int i = 0; i < nprocs; i++) {
        struct proc *p = &procs[i];
        if (!p->alive) continue;
        ll r = read_rss_kb(p);
        if (r < 0) continue;
        p->rss_kb = r;
        char nvm[32];
        fmt_ll(nvm, sizeof nvm, p->nvmap_kb, nvmap_ok);
        fprintf(f_proc, "%lld,%d,%lld,%s\n", t, p->pid, r, nvm);
        counts.proc_samples++;
    }
    for (int k = 0; k < MAX_SPANS; k++) {
        struct span *sp = &spans[k];
        if (!sp->used) continue;
        struct proc *p = find_proc(sp->pid);
        if (!p) continue;
        if (p->rss_kb > sp->peak_rss) sp->peak_rss = p->rss_kb;
        if (p->nvmap_kb > sp->peak_nvmap) sp->peak_nvmap = p->nvmap_kb;
    }
}

static void check_exits(void) {
    char path[64];
    struct stat st;
    for (int i = 0; i < nprocs; i++) {
        struct proc *p = &procs[i];
        if (!p->alive) continue;
        snprintf(path, sizeof path, "/proc/%d", p->pid);
        if (stat(path, &st) == 0) continue;
        p->alive = 0;
        if (p->statm_fd >= 0) close(p->statm_fd);
        p->statm_fd = -1;
        char rss[32];
        fmt_ll(rss, sizeof rss, p->rss_kb, 1);
        ll t = now_ns(CLOCK_MONOTONIC);
        write_event(t, t, p->pid, -1, "proc_exit", "-", p->comm, rss, "", "", "", "", "", "");
        for (int k = 0; k < MAX_SPANS; k++)
            if (spans[k].used && spans[k].pid == p->pid) spans[k].used = 0;
    }
}

/* ---------- daemon ---------- */

static void on_signal(int sig) {
    (void)sig;
    stop_flag = 1;
}

static int make_timer(int ms) {
    int fd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
    if (fd < 0) die("timerfd_create");
    struct itimerspec its;
    its.it_interval.tv_sec = ms / 1000;
    its.it_interval.tv_nsec = (long)(ms % 1000) * 1000000L;
    its.it_value = its.it_interval;
    if (timerfd_settime(fd, 0, &its, NULL) < 0) die("timerfd_settime");
    return fd;
}

static void drain_timer(int fd) {
    uint64_t exp;
    if (read(fd, &exp, sizeof exp) < 0) {}
}

static FILE *open_csv(const char *dir, const char *name, const char *header) {
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) die(path);
    setvbuf(f, NULL, _IOFBF, 1 << 16);
    fprintf(f, "%s\n", header);
    return f;
}

static void mkdir_p(const char *dir, mode_t mode) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *c = tmp + 1; *c; c++) {
        if (*c != '/') continue;
        *c = '\0';
        if (mkdir(tmp, mode) < 0 && errno != EEXIST) die(tmp);
        *c = '/';
    }
    if (mkdir(tmp, mode) < 0 && errno != EEXIST) die(tmp);
}

static void chown_outputs(const char *dir) {
    const char *su = getenv("SUDO_UID"), *sg = getenv("SUDO_GID");
    if (geteuid() != 0 || !su || !sg) return;
    uid_t u = (uid_t)strtoul(su, NULL, 10);
    gid_t g = (gid_t)strtoul(sg, NULL, 10);
    const char *names[] = {"events.csv", "samples_sys.csv", "samples_proc.csv", "meta.txt", "daemon.log"};
    char path[PATH_MAX];
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        if (chown(path, u, g) < 0 && errno != ENOENT) {}
    }
}

static void usage(void) {
    fputs("usage:\n"
          "  pipemon daemon --out DIR [--sock PATH] [--interval-ms 20] [--nvmap-interval-ms 100]\n"
          "                 [--nvmap-path PATH] [--hwm-reset] [--detach] [--pidfile PATH]\n"
          "  pipemon mark [--sock PATH] KIND [COMPONENT] [ITEM] [key=value ...]\n"
          "  pipemon probe [--nvmap-path PATH]\n"
          "  pipemon --version\n"
          "PIPEMON_SOCK overrides the default socket " DEFAULT_SOCK "\n",
          stderr);
}

static const char *default_sock(void) {
    const char *e = getenv("PIPEMON_SOCK");
    return (e && *e) ? e : DEFAULT_SOCK;
}

static void print_source(const char *name, int fd, const char *path) {
    printf("  %-18s %-7s %s\n", name, fd >= 0 ? "ok" : "MISSING", path[0] ? path : "-");
}

static int cmd_daemon(int argc, char **argv) {
    const char *out = NULL, *sock_path = default_sock(), *nvmap_path = DEFAULT_NVMAP, *pidfile = NULL;
    int interval_ms = 20, nvmap_ms = 100, detach = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--out") && v) out = argv[++i];
        else if (!strcmp(a, "--sock") && v) sock_path = argv[++i];
        else if (!strcmp(a, "--interval-ms") && v) interval_ms = atoi(argv[++i]);
        else if (!strcmp(a, "--nvmap-interval-ms") && v) nvmap_ms = atoi(argv[++i]);
        else if (!strcmp(a, "--nvmap-path") && v) nvmap_path = argv[++i];
        else if (!strcmp(a, "--pidfile") && v) pidfile = argv[++i];
        else if (!strcmp(a, "--hwm-reset")) hwm_reset = 1;
        else if (!strcmp(a, "--detach")) detach = 1;
        else {
            usage();
            return 2;
        }
    }
    if (!out || interval_ms < 1 || nvmap_ms < 1) {
        usage();
        return 2;
    }
    if (strlen(sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
        fprintf(stderr, "pipemon: socket path too long: %s\n", sock_path);
        return 2;
    }
    mkdir_p(out, 0755);

    int ready_pipe[2] = {-1, -1};
    if (detach) {
        if (pipe(ready_pipe) < 0) die("pipe");
        pid_t c = fork();
        if (c < 0) die("fork");
        if (c > 0) { /* parent: wait until the child has bound the socket */
            char r = 0;
            close(ready_pipe[1]);
            if (read(ready_pipe[0], &r, 1) != 1 || r != '1') {
                fprintf(stderr, "pipemon: daemon failed to start; see %s/daemon.log\n", out);
                return 1;
            }
            printf("%d\n", (int)c);
            return 0;
        }
        close(ready_pipe[0]);
        setsid();
        char log[PATH_MAX];
        snprintf(log, sizeof log, "%s/daemon.log", out);
        int fd = open(log, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) dup2(dn, 0);
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
        }
    }
    if (pidfile) {
        FILE *pf = fopen(pidfile, "w");
        if (pf) {
            fprintf(pf, "%d\n", (int)getpid());
            fclose(pf);
        }
    }

    page_kb = sysconf(_SC_PAGESIZE) / 1024;
    clk_tck = sysconf(_SC_CLK_TCK);
    struct sources src;
    discover(&src, nvmap_path);

    /* socket */
    char sock_dir[PATH_MAX];
    snprintf(sock_dir, sizeof sock_dir, "%s", sock_path);
    char *slash = strrchr(sock_dir, '/');
    if (slash && slash != sock_dir) {
        *slash = '\0';
        mkdir_p(sock_dir, 0755);
    }
    int sock = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (sock < 0) die("socket");
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    unlink(sock_path);
    if (bind(sock, (struct sockaddr *)&addr, sizeof addr) < 0) die(sock_path);
    chmod(sock_path, 0666);
    int one = 1, rcvbuf = 4 << 20;
    if (setsockopt(sock, SOL_SOCKET, SO_PASSCRED, &one, sizeof one) < 0) die("SO_PASSCRED");
    if (setsockopt(sock, SOL_SOCKET, SO_RCVBUFFORCE, &rcvbuf, sizeof rcvbuf) < 0)
        setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);

    f_events = open_csv(out, "events.csv",
                        "t_ns,recv_ns,pid,uid,kind,component,item,rss_kb,hwm_kb,nvmap_kb,peak_rss_kb,peak_nvmap_kb,"
                        "span_ns,extra");
    f_sys = open_csv(out, "samples_sys.csv",
                     "t_ns,gpu_load_pct,gpu_freq_mhz,ram_used_mb,cpu_util_pct,power_in_mw,power_cpu_gpu_cv_mw,gpu_temp_c");
    f_proc = open_csv(out, "samples_proc.csv", "t_ns,pid,rss_kb,nvmap_kb");

    char meta_path[PATH_MAX];
    snprintf(meta_path, sizeof meta_path, "%s/meta.txt", out);
    FILE *meta = fopen(meta_path, "w");
    if (!meta) die(meta_path);
    struct utsname un;
    uname(&un);
    char host[256] = "";
    gethostname(host, sizeof host - 1);
    fprintf(meta,
            "version=%s\nhostname=%s\nkernel=%s\nmachine=%s\neuid=%d\nsocket=%s\ninterval_ms=%d\n"
            "nvmap_interval_ms=%d\nhwm_reset=%d\npage_kb=%lld\nclk_tck=%lld\nstart_mono_ns=%lld\n"
            "start_realtime_ns=%lld\nboottime_minus_mono_ns=%lld\n",
            VERSION, host, un.release, un.machine, (int)geteuid(), sock_path, interval_ms, nvmap_ms, hwm_reset,
            page_kb, clk_tck, now_ns(CLOCK_MONOTONIC), now_ns(CLOCK_REALTIME),
            now_ns(CLOCK_BOOTTIME) - now_ns(CLOCK_MONOTONIC));
    fprintf(meta, "src_gpu_load=%s\nsrc_gpu_freq=%s\nsrc_gpu_temp=%s\nsrc_power_in=%s\nsrc_power_cpu_gpu_cv=%s\nsrc_nvmap=%s\n",
            src.gpu_load >= 0 ? src.gpu_load_path : "missing", src.gpu_freq >= 0 ? src.gpu_freq_path : "missing",
            src.gpu_temp >= 0 ? src.gpu_temp_path : "missing", src.rail_v[0] >= 0 ? src.rail_path[0] : "missing",
            src.rail_v[1] >= 0 ? src.rail_path[1] : "missing", src.nvmap >= 0 ? src.nvmap_path : "missing");
    fflush(meta);

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal; /* no SA_RESTART: poll() returns EINTR */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGHUP, SIG_IGN);

    const char *su = getenv("SUDO_UID");
    uid_t allowed_uid = su ? (uid_t)strtoul(su, NULL, 10) : getuid();
    int t_sample = make_timer(interval_ms);
    int t_nvmap = src.nvmap >= 0 ? make_timer(nvmap_ms) : -1;
    int t_flush = make_timer(1000);
    parse_nvmap(&src);

    fprintf(stderr, "pipemon %s: listening on %s, writing to %s\n", VERSION, sock_path, out);
    if (ready_pipe[1] >= 0) {
        if (write(ready_pipe[1], "1", 1) != 1) {}
        close(ready_pipe[1]);
    }

    struct pollfd pf[4] = {{sock, POLLIN, 0}, {t_sample, POLLIN, 0}, {t_nvmap, POLLIN, 0}, {t_flush, POLLIN, 0}};
    char buf[MSG_MAX + 1];
    char cbuf[CMSG_SPACE(sizeof(struct ucred))];
    while (!stop_flag) {
        int r = poll(pf, 4, -1);
        if (r < 0) {
            if (errno == EINTR) continue;
            die("poll");
        }
        if (pf[0].revents & POLLIN) {
            for (;;) {
                struct iovec iov = {buf, MSG_MAX};
                struct msghdr mh;
                memset(&mh, 0, sizeof mh);
                mh.msg_iov = &iov;
                mh.msg_iovlen = 1;
                mh.msg_control = cbuf;
                mh.msg_controllen = sizeof cbuf;
                ssize_t n = recvmsg(sock, &mh, MSG_DONTWAIT);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    break; /* EAGAIN: drained */
                }
                ll recv_ns = now_ns(CLOCK_MONOTONIC);
                if (mh.msg_flags & MSG_TRUNC) {
                    counts.received++;
                    counts.malformed++;
                    continue;
                }
                buf[n] = '\0';
                struct ucred cred = {0, (uid_t)-1, (gid_t)-1};
                for (struct cmsghdr *c = CMSG_FIRSTHDR(&mh); c; c = CMSG_NXTHDR(&mh, c))
                    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_CREDENTIALS)
                        memcpy(&cred, CMSG_DATA(c), sizeof cred);
                handle_msg(buf, (int)cred.pid, cred.uid == (uid_t)-1 ? -1L : (long)cred.uid, recv_ns, &src,
                           allowed_uid);
                if (stop_flag) break;
            }
        }
        if (pf[1].revents & POLLIN) {
            drain_timer(t_sample);
            sample(&src);
        }
        if (t_nvmap >= 0 && (pf[2].revents & POLLIN)) {
            drain_timer(t_nvmap);
            parse_nvmap(&src);
        }
        if (pf[3].revents & POLLIN) {
            drain_timer(t_flush);
            check_exits();
            fflush(f_events);
            fflush(f_sys);
            fflush(f_proc);
        }
    }

    fclose(f_events);
    fclose(f_sys);
    fclose(f_proc);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    fprintf(meta,
            "end_mono_ns=%lld\nmsgs_received=%lld\nmsgs_malformed=%lld\nevents_written=%lld\nsys_samples=%lld\n"
            "proc_samples=%lld\nspan_table_overflow=%lld\nproc_table_overflow=%lld\n"
            "daemon_cpu_user_s=%.3f\ndaemon_cpu_sys_s=%.3f\ndaemon_maxrss_kb=%ld\n",
            now_ns(CLOCK_MONOTONIC), counts.received, counts.malformed, counts.events, counts.sys_samples,
            counts.proc_samples, counts.span_overflow, counts.proc_overflow,
            (double)ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6, (double)ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6,
            ru.ru_maxrss);
    fclose(meta);
    close(sock);
    unlink(sock_path);
    if (pidfile) unlink(pidfile);
    chown_outputs(out);
    fprintf(stderr, "pipemon: stopped; %lld events, %lld system samples\n", counts.events, counts.sys_samples);
    return 0;
}

static int cmd_mark(int argc, char **argv) {
    const char *sock_path = default_sock();
    int i = 0;
    if (argc >= 2 && !strcmp(argv[0], "--sock")) {
        sock_path = argv[1];
        i = 2;
    }
    if (i >= argc) {
        usage();
        return 2;
    }
    char msg[MSG_MAX + 1];
    int n = snprintf(msg, sizeof msg, "v1 %lld %s %s %s", now_ns(CLOCK_MONOTONIC), argv[i],
                     i + 1 < argc ? argv[i + 1] : "-", i + 2 < argc ? argv[i + 2] : "-");
    for (int k = i + 3; k < argc && n > 0 && n < (int)sizeof msg; k++)
        n += snprintf(msg + n, sizeof msg - (size_t)n, " %s", argv[k]);
    if (n < 0 || n >= (int)sizeof msg) {
        fprintf(stderr, "pipemon: message longer than %d bytes\n", MSG_MAX);
        return 2;
    }
    int s = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (s < 0) die("socket");
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (sendto(s, msg, (size_t)n, 0, (struct sockaddr *)&addr, sizeof addr) < 0) {
        fprintf(stderr, "pipemon: send to %s failed: %s (is the daemon running?)\n", sock_path, strerror(errno));
        close(s);
        return 1;
    }
    close(s);
    return 0;
}

static int cmd_probe(int argc, char **argv) {
    const char *nvmap_path = DEFAULT_NVMAP;
    if (argc >= 2 && !strcmp(argv[0], "--nvmap-path")) nvmap_path = argv[1];
    page_kb = sysconf(_SC_PAGESIZE) / 1024;
    clk_tck = sysconf(_SC_CLK_TCK);
    struct sources s;
    discover(&s, nvmap_path);
    struct utsname un;
    uname(&un);
    printf("pipemon %s on %s %s, euid %d%s\n", VERSION, un.machine, un.release, (int)geteuid(),
           geteuid() == 0 ? "" : "  (not root: nvmap and other users' processes are unavailable)");
    printf("sources:\n");
    print_source("gpu_load", s.gpu_load, s.gpu_load_path);
    print_source("gpu_freq", s.gpu_freq, s.gpu_freq_path);
    print_source("gpu_temp", s.gpu_temp, s.gpu_temp_path);
    print_source("power VDD_IN", s.rail_v[0], s.rail_path[0]);
    print_source("power CPU_GPU_CV", s.rail_v[1], s.rail_path[1]);
    print_source("meminfo", s.meminfo, "/proc/meminfo");
    print_source("cpu stat", s.stat, "/proc/stat");
    print_source("nvmap clients", s.nvmap, s.nvmap_path);

    if (cpu_times(s.stat, &(ll){0}, &(ll){0}) == 0) usleep(100000);
    char tmpdir[] = "/tmp/pipemon-probe-XXXXXX";
    if (!mkdtemp(tmpdir)) die("mkdtemp");
    f_sys = open_csv(tmpdir, "s.csv", "t_ns,gpu_load_pct,gpu_freq_mhz,ram_used_mb,cpu_util_pct,power_in_mw,power_cpu_gpu_cv_mw,gpu_temp_c");
    f_proc = open_csv(tmpdir, "p.csv", "t_ns,pid,rss_kb,nvmap_kb");
    sample(&s);
    usleep(200000);
    sample(&s);
    fclose(f_sys);
    fclose(f_proc);
    char path[PATH_MAX], b[1024];
    snprintf(path, sizeof path, "%s/s.csv", tmpdir);
    if (read_path(path, b, sizeof b) > 0) {
        char *last = strrchr(b, '\n');
        if (last) *last = '\0';
        last = strrchr(b, '\n');
        printf("one system sample (header, values):\n  t_ns,gpu_load_pct,gpu_freq_mhz,ram_used_mb,cpu_util_pct,"
               "power_in_mw,power_cpu_gpu_cv_mw,gpu_temp_c\n  %s\n",
               last ? last + 1 : b);
    }
    unlink(path);
    snprintf(path, sizeof path, "%s/p.csv", tmpdir);
    unlink(path);
    rmdir(tmpdir);

    if (s.nvmap >= 0) {
        static char nb[1 << 17];
        ssize_t n = read_all_fd(s.nvmap, nb, sizeof nb);
        printf("nvmap clients file (first lines):\n");
        int lines = 0;
        for (ssize_t i = 0; i < n && lines < 8; i++) {
            putchar(nb[i]);
            if (nb[i] == '\n') lines++;
        }
        parse_nvmap(&s);
        printf("parsed %d nvmap client pid(s)%s\n", nvmap_n, nvmap_ok ? "" : " (read failed)");
        for (int k = 0; k < nvmap_n && k < 10; k++) printf("  pid %d: %lld kB\n", nvmap_tab[k].pid, nvmap_tab[k].kb);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    if (!strcmp(argv[1], "daemon")) return cmd_daemon(argc - 2, argv + 2);
    if (!strcmp(argv[1], "mark")) return cmd_mark(argc - 2, argv + 2);
    if (!strcmp(argv[1], "probe")) return cmd_probe(argc - 2, argv + 2);
    if (!strcmp(argv[1], "--version")) {
        printf("pipemon %s\n", VERSION);
        return 0;
    }
    usage();
    return 2;
}
