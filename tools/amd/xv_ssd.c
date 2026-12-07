// Lookup-table reads from an NVMe SSD, for comparison with xv_lookup.cu: random reads of S bytes (rounded up to the
// 4 KiB the SSD reads anyway, O_DIRECT, no page cache) from a file, by T threads at once (queue depth T), and the
// time of one read alone (T = 1). The data lands in host memory; a GPU would still need it copied over.
//
// Build: gcc -O2 -pthread xv_ssd.c -o xv_ssd
// usage: xv_ssd <file> <file GiB> <threads> <seconds>   (creates the file if it is missing or short)
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const char* path;
static uint64_t fbytes;
static double secs;
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct { int id; uint64_t reads; double lat_sum; } Arg;

static void* worker(void* p) {
  Arg* a = p;
  int fd = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open O_DIRECT"); exit(2); }
  void* buf;
  if (posix_memalign(&buf, 4096, 4096)) exit(2);
  uint64_t x = 0x9E3779B97F4A7C15ull * (a->id + 1), blocks = fbytes / 4096;
  double end = now() + secs;
  while (now() < end) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    double t0 = now();
    if (pread(fd, buf, 4096, (off_t)((x % blocks) * 4096)) != 4096) { perror("pread"); exit(2); }
    a->lat_sum += now() - t0;
    a->reads++;
  }
  close(fd);
  free(buf);
  return NULL;
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: %s <file> <GiB> <threads> <seconds>\n", argv[0]); return 2; }
  path = argv[1];
  fbytes = (uint64_t)atoll(argv[2]) << 30;
  int threads = atoi(argv[3]);
  secs = atof(argv[4]);
  struct stat st;
  if (stat(path, &st) != 0 || (uint64_t)st.st_size < fbytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    char* blk = malloc(1 << 20);
    for (int i = 0; i < (1 << 20); i++) blk[i] = (char)(i * 131 + 7);
    for (uint64_t off = 0; off < fbytes; off += 1 << 20)
      if (write(fd, blk, 1 << 20) != (1 << 20)) { perror("write"); return 2; }
    fsync(fd);
    close(fd);
    free(blk);
  }
  pthread_t th[256];
  Arg args[256];
  memset(args, 0, sizeof args);
  double t0 = now();
  for (int i = 0; i < threads; i++) { args[i].id = i; pthread_create(&th[i], NULL, worker, &args[i]); }
  uint64_t reads = 0;
  double lat = 0;
  for (int i = 0; i < threads; i++) { pthread_join(th[i], NULL); reads += args[i].reads; lat += args[i].lat_sum; }
  double s = now() - t0;
  printf("SSD %s, %d threads: %.0f reads/s of 4 KiB = %.2f GB/s (rows of 64 B-4 KiB: %.2f M rows/s); "
         "%.1f us per read\n", path, threads, reads / s, reads * 4096.0 / s / 1e9, reads / s / 1e6, lat / reads * 1e6);
  return 0;
}
