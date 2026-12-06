CC ?= gcc
AR ?= ar
CFLAGS := -O3 -Wall -Wextra -Iinclude

all: build/libneurofec.a build/parity_check build/neurofec_udp_proxy build/video_metrics_eval

build:
	mkdir -p build

build/gf256_streaming.o: src/gf256_streaming.c src/gf256_streaming.h | build
	$(CC) $(CFLAGS) -c src/gf256_streaming.c -o $@

build/libneurofec.a: build/gf256_streaming.o | build
	$(AR) rcs $@ build/gf256_streaming.o

build/parity_check: src/parity_check.c build/libneurofec.a include/neurofec_common.h include/neurofec_infer.h | build
	$(CC) $(CFLAGS) src/parity_check.c build/libneurofec.a -o $@ -lm

build/neurofec_udp_proxy: src/neurofec_udp_proxy.c build/libneurofec.a src/gf256_streaming.h include/neurofec_common.h include/neurofec_infer.h | build
	$(CC) $(CFLAGS) src/neurofec_udp_proxy.c build/libneurofec.a -o $@

build/video_metrics_eval: src/video_metrics_eval.c | build
	$(CC) $(CFLAGS) src/video_metrics_eval.c -o $@ -lm

clean:
	rm -rf build

.PHONY: all clean
