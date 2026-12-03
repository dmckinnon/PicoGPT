# Makefile for GPT Model Implementation
# Builds the complete C implementation from TensorFlow Lite weights

CC = gcc
PYTHON ?= python3
CFLAGS = -Wall -Wextra -O2 -std=c99
LDFLAGS = -lm
DEBUG_FLAGS = -g -O0 -DDEBUG
TARGET = gpt_model
SOURCE = main.c

# Header dependencies
HEADERS = arena_allocator.h \
          gpt_math_lut.h \
          gpt_weight_dma.h \
          gpt_ffn_layout.h \
          gpt_weight_staging.h \
          gpt_attention_kernels.h \
          gpt_weights_select.h \
          gpt_multicore.h \
          gpt_profile.h \
          gpt_utils.h \
          gpt_embeddings_ops.h \
          gpt_layer_norm.h \
          gpt_attention.h \
          gpt_ffn.h \
          gpt_model.h \
          gpt_weights/gpt_weights.h \
          gpt_weights/gpt_constants.h \
          gpt_weights/gpt_embeddings.h \
          gpt_weights/gpt_layer1.h \
          gpt_weights/gpt_layer2.h

# Default target
all: $(TARGET) simple_test

# Main target
$(TARGET): $(SOURCE) $(HEADERS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE) $(LDFLAGS)

# Simple test target
simple_test: simple_test.c $(HEADERS)
	$(CC) $(CFLAGS) -o simple_test simple_test.c $(LDFLAGS)

# Debug build
debug: $(SOURCE) $(HEADERS)
	$(CC) $(DEBUG_FLAGS) -o $(TARGET)_debug $(SOURCE) $(LDFLAGS)

# Test with different optimization levels
test-O0: $(SOURCE) $(HEADERS)
	$(CC) -Wall -Wextra -O0 -std=c99 -lm -o $(TARGET)_O0 $(SOURCE)

test-O1: $(SOURCE) $(HEADERS)
	$(CC) -Wall -Wextra -O1 -std=c99 -lm -o $(TARGET)_O1 $(SOURCE)

test-O2: $(SOURCE) $(HEADERS)
	$(CC) -Wall -Wextra -O2 -std=c99 -lm -o $(TARGET)_O2 $(SOURCE)

test-O3: $(SOURCE) $(HEADERS)
	$(CC) -Wall -Wextra -O3 -std=c99 -lm -o $(TARGET)_O3 $(SOURCE)

# Run the program
run: $(TARGET)
	./$(TARGET)

# Run debug version
run-debug: debug
	./$(TARGET)_debug

# Profile with gprof
profile: $(SOURCE) $(HEADERS)
	$(CC) -Wall -Wextra -O2 -pg -std=c99 -lm -o $(TARGET)_profile $(SOURCE)
	./$(TARGET)_profile
	gprof $(TARGET)_profile gmon.out > profile_report.txt

# Memory check with valgrind (if available)
memcheck: debug
	valgrind --leak-check=full --show-leak-kinds=all ./$(TARGET)_debug

# Static analysis with cppcheck (if available)
static-check:
	cppcheck --enable=all --std=c99 $(SOURCE)

# Clean build artifacts
clean:
	rm -f $(TARGET) $(TARGET)_debug $(TARGET)_O* $(TARGET)_profile simple_test
	rm -f gmon.out profile_report.txt

# Test targets
test: simple_test
	./simple_test

quick-test: simple_test
	./simple_test

parity-test:
	CC="$(CC)" CFLAGS="$(CFLAGS)" $(PYTHON) -B -m unittest discover -s tests -v

extract-weights:
	$(PYTHON) -B extract_weights_enhanced.py

V2_SOURCE ?= /home/davemckinnon/nanoGPT/out-tiny-sweep-david-forward
V2_HEADERS = $(wildcard gpt_weights_v2/*.h) model_v2/reference.h
V2_SMALL_HEADERS = $(wildcard gpt_weights_v2_small/*.h) model_v2_small/reference.h

extract-v2:
	$(PYTHON) -B export_v2_assets.py "$(V2_SOURCE)"

extract-v2-small:
	$(PYTHON) -B export_v2_assets.py /home/davemckinnon/nanoGPT/david-forward-84k --small

build/v2_profile: v2_main.c $(HEADERS) gpt_weights_select.h $(V2_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -o $@ $< $(LDFLAGS)

profile-v2: build/v2_profile
	./build/v2_profile

test-v2: build/v2_profile
	$(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v

build/v2_profile_optimized: v2_main.c gpt_multicore.c $(HEADERS) $(V2_HEADERS) tests/multicore_sdk.c
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
	    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 -pthread -Itests/multicore_sdk \
	    -o $@ v2_main.c gpt_multicore.c tests/multicore_sdk.c $(LDFLAGS)

test-v2-optimized: build/v2_profile_optimized
	V2_EXECUTABLE="$(CURDIR)/build/v2_profile_optimized" V2_EXPECTED_PEAK=360448 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v

build/v2_weight_experiment: v2_main.c gpt_multicore.c $(HEADERS) $(V2_HEADERS) tests/multicore_sdk.c
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
	    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 -DGPT_FFN_LAYOUT_EXPERIMENT=1 \
	    -pthread -Itests/multicore_sdk -o $@ v2_main.c gpt_multicore.c tests/multicore_sdk.c $(LDFLAGS)

test-v2-weights: build/v2_weight_experiment
	@set -e; for mode in row_flash packed_flash row_sram packed_sram row_sram_attn; do \
	    V2_EXECUTABLE="$(CURDIR)/build/v2_weight_experiment" V2_EXPECTED_PEAK=360448 \
	    V2_WEIGHT_MODE="$$mode" V2_WEIGHT_EXPERIMENT=1 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v; \
	done

build/v2_profile_staged: STAGED_ATTENTION=1
build/v2_profile_ffn_staged: STAGED_ATTENTION=0
build/v2_profile_staged build/v2_profile_ffn_staged: v2_main.c gpt_multicore.c $(HEADERS) $(V2_HEADERS) tests/multicore_sdk.c
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
	    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 \
	    -DGPT_FFN_STAGE_WEIGHTS=1 -DGPT_ATTENTION_STAGE_WEIGHTS=$(STAGED_ATTENTION) \
	    -pthread -Itests/multicore_sdk -o $@ v2_main.c gpt_multicore.c tests/multicore_sdk.c $(LDFLAGS)

test-v2-staged: build/v2_profile_staged build/v2_profile_ffn_staged
	V2_EXECUTABLE="$(CURDIR)/build/v2_profile_ffn_staged" V2_EXPECTED_PEAK=360448 V2_COPY_CALLS=2 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v
	V2_EXECUTABLE="$(CURDIR)/build/v2_profile_staged" V2_EXPECTED_PEAK=360448 V2_COPY_CALLS=4 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v

build/v2_attention_experiment: v2_main.c gpt_multicore.c $(HEADERS) $(V2_HEADERS) tests/multicore_sdk.c
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
	    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 \
	    -DGPT_FFN_STAGE_WEIGHTS=1 -DGPT_ATTENTION_STAGE_WEIGHTS=1 \
	    -DGPT_ATTENTION_ROW_EXPERIMENT=1 -pthread -Itests/multicore_sdk \
	    -o $@ v2_main.c gpt_multicore.c tests/multicore_sdk.c $(LDFLAGS)

test-v2-attention: build/v2_attention_experiment
	@set -e; for mode in attention_baseline attention_causal_single attention_causal_dual attention_causal_dual_unroll4; do \
	    V2_EXECUTABLE="$(CURDIR)/build/v2_attention_experiment" V2_EXPECTED_PEAK=360448 \
	    V2_WEIGHT_MODE="$$mode" V2_ATTENTION_EXPERIMENT=1 V2_COPY_CALLS=4 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v; \
	done

build/v2_profile_attention: v2_main.c gpt_multicore.c $(HEADERS) $(V2_HEADERS) tests/multicore_sdk.c
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
	    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 \
	    -DGPT_FFN_STAGE_WEIGHTS=1 -DGPT_ATTENTION_STAGE_WEIGHTS=1 \
	    -DGPT_ATTENTION_ROW_OPTIMIZED=1 -DGPT_SOFTMAX_UNROLL4=1 -pthread -Itests/multicore_sdk \
	    -o $@ v2_main.c gpt_multicore.c tests/multicore_sdk.c $(LDFLAGS)

test-v2-attention-optimized: build/v2_profile_attention
	V2_EXECUTABLE="$(CURDIR)/build/v2_profile_attention" V2_EXPECTED_PEAK=360448 V2_COPY_CALLS=4 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v

DMA_FLAGS = -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
    -DGPT_PROFILE_ENABLED=1 -DGPT_FFN_FUSE_GELU=0 -DGPT_MATMUL_UNROLL4=1 \
    -DGPT_ATTENTION_UNROLL4=1 -DGPT_MULTICORE=1 \
    -DGPT_FFN_STAGE_WEIGHTS=1 -DGPT_ATTENTION_STAGE_WEIGHTS=1 \
    -DGPT_ATTENTION_ROW_OPTIMIZED=1 -DGPT_SOFTMAX_UNROLL4=1 -DGPT_WEIGHT_DMA=1 \
    -pthread -Itests/dma_sdk -Itests/multicore_sdk
DMA_SOURCES = gpt_weight_dma.c tests/dma_sdk.c gpt_multicore.c tests/multicore_sdk.c
DMA_HEADERS = $(wildcard tests/dma_sdk/hardware/*.h)

build/v2_dma_experiment: DMA_EXPERIMENT=1
build/v2_profile_dma: DMA_EXPERIMENT=0
build/v2_dma_experiment build/v2_profile_dma: v2_main.c $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_WEIGHT_DMA_EXPERIMENT=$(DMA_EXPERIMENT) \
	    -o $@ v2_main.c $(DMA_SOURCES) $(LDFLAGS)

build/dma_test: tests/dma_test.c $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_WEIGHT_DMA_EXPERIMENT=1 -I. \
	    -o $@ tests/dma_test.c $(DMA_SOURCES) $(LDFLAGS)

test-v2-dma: build/dma_test build/v2_dma_experiment build/v2_profile_dma
	./build/dma_test
	@set -e; for mode in copy_sync copy_dma_blocking copy_dma_pingpong copy_dma_pingpong_uncached copy_dma_pingpong_paced; do \
	    V2_EXECUTABLE="$(CURDIR)/build/v2_dma_experiment" V2_EXPECTED_PEAK=360448 \
	    V2_WEIGHT_MODE="$$mode" V2_DMA_EXPERIMENT=1 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v; \
	done
	V2_EXECUTABLE="$(CURDIR)/build/v2_profile_dma" V2_EXPECTED_PEAK=360448 \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v

build/v2_lut_experiment: LUT_EXPERIMENT=1
build/v2_profile_lut: LUT_EXPERIMENT=0
build/v2_lut_experiment build/v2_profile_lut: v2_main.c gpt_math_lut.c gpt_math_lut_data.h $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_MATH_LUT=1 -DGPT_MATH_LUT_EXPERIMENT=$(LUT_EXPERIMENT) \
	    -o $@ v2_main.c gpt_math_lut.c $(DMA_SOURCES) $(LDFLAGS)

build/math_lut_test: LUT_EXPERIMENT=1
build/math_lut_gelu_test: LUT_EXPERIMENT=0
build/math_lut_test build/math_lut_gelu_test: tests/math_lut_test.c gpt_math_lut.c gpt_math_lut_data.h $(HEADERS) $(V2_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) -std=c11 -ffp-contract=off -DGPT_MODEL_V2=1 \
	    -DGPT_MATH_LUT=1 -DGPT_MATH_LUT_EXPERIMENT=$(LUT_EXPERIMENT) -I. \
	    -o $@ tests/math_lut_test.c gpt_math_lut.c $(LDFLAGS)

test-v2-lut: build/math_lut_test build/math_lut_gelu_test build/v2_lut_experiment build/v2_profile_lut
	./build/math_lut_test
	./build/math_lut_gelu_test
	V2_EXECUTABLE="$(CURDIR)/build/v2_lut_experiment" V2_EXPECTED_PEAK=360448 V2_WEIGHT_MODE=lut_exact \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2.py -v
	V2_LUT_EXECUTABLE="$(CURDIR)/build/v2_lut_experiment" V2_GELU_EXECUTABLE="$(CURDIR)/build/v2_profile_lut" \
	    $(PYTHON) -B -m unittest discover -s tests -p test_lut.py -v

build/v2_small_exact: SMALL_LUT=0
build/v2_small_gelu: SMALL_LUT=1
build/v2_small_exact build/v2_small_gelu: v2_main.c gpt_math_lut.c gpt_math_lut_data.h $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_SMALL_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_MODEL_V2_SMALL=1 -DGPT_MATH_LUT=$(SMALL_LUT) \
	    -o $@ v2_main.c $(if $(filter 1,$(SMALL_LUT)),gpt_math_lut.c) $(DMA_SOURCES) $(LDFLAGS)

test-v2-small: build/v2_small_exact build/v2_small_gelu
	V2_SMALL_EXACT="$(CURDIR)/build/v2_small_exact" V2_SMALL_GELU="$(CURDIR)/build/v2_small_gelu" \
	    $(PYTHON) -B -m unittest discover -s tests -p test_v2_small.py -v

build/v2_small_resident: v2_main.c $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_SMALL_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_MODEL_V2_SMALL=1 -DGPT_WEIGHT_RESIDENT_EXPERIMENT=1 \
	    -o $@ v2_main.c $(DMA_SOURCES) $(LDFLAGS)

build/resident_dma_test: tests/dma_test.c $(DMA_SOURCES) $(DMA_HEADERS) $(HEADERS) $(V2_SMALL_HEADERS)
	mkdir -p build
	$(CC) $(CFLAGS) $(DMA_FLAGS) -DGPT_MODEL_V2_SMALL=1 -DGPT_WEIGHT_RESIDENT_EXPERIMENT=1 -I. \
	    -o $@ tests/dma_test.c $(DMA_SOURCES) $(LDFLAGS)

test-v2-resident: build/resident_dma_test build/v2_small_resident build/v2_small_exact
	./build/resident_dma_test
	V2_RESIDENT_EXECUTABLE="$(CURDIR)/build/v2_small_resident" V2_SMALL_EXACT="$(CURDIR)/build/v2_small_exact" \
	    $(PYTHON) -B -m unittest discover -s tests -p test_resident.py -v

# Create a minimal version (single header file)
single-header: $(HEADERS) $(SOURCE)
	@echo "Creating single header file..."
	@echo "/* GPT Model - Single Header Implementation */" > gpt_single.h
	@echo "/* Generated from TensorFlow Lite weights */" >> gpt_single.h
	@echo "#ifndef GPT_SINGLE_H" >> gpt_single.h
	@echo "#define GPT_SINGLE_H" >> gpt_single.h
	@echo "" >> gpt_single.h
	@cat arena_allocator.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_utils.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_weights/gpt_constants.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_weights/gpt_embeddings.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_weights/gpt_layer1.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_weights/gpt_layer2.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_embeddings_ops.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_layer_norm.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_attention.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_ffn.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@cat gpt_model.h | grep -v "#ifndef\|#define\|#endif" >> gpt_single.h
	@echo "" >> gpt_single.h
	@echo "#endif // GPT_SINGLE_H" >> gpt_single.h
	@echo "Single header file created: gpt_single.h"

# Build with single header
single: single-header
	$(CC) $(CFLAGS) -include gpt_single.h -o $(TARGET)_single $(SOURCE)

# Check header dependencies
check-headers:
	@echo "Checking header file dependencies..."
	@for header in $(HEADERS); do \
		if [ -f $$header ]; then \
			echo "✓ $$header"; \
		else \
			echo "✗ Missing: $$header"; \
		fi; \
	done

# Show file sizes
sizes:
	@echo "File sizes:"
	@ls -lh $(HEADERS) $(SOURCE) | awk '{print $$5 "\t" $$9}'
	@if [ -f $(TARGET) ]; then \
		echo ""; \
		echo "Executable size:"; \
		ls -lh $(TARGET) | awk '{print $$5 "\t" $$9}'; \
	fi

# # Generate documentation (requires doxygen)
# docs:
# 	@echo "Generating documentation..."
# 	@echo "PROJECT_NAME = \"GPT Model Implementation\"" > Doxyfile.tmp
# 	@echo "INPUT = ." >> Doxyfile.tmp
# 	@echo "FILE_PATTERNS = *.h *.c" >> Doxyfile.tmp
# 	@echo "GENERATE_HTML = YES" >> Doxyfile.tmp
# 	@echo "OUTPUT_DIRECTORY = docs" >> Doxyfile.tmp
# 	@doxygen Doxyfile.tmp
# 	@rm Doxyfile.tmp
# 	@echo "Documentation generated in docs/ directory"

# Performance test with different sequence lengths
perf-test: $(TARGET)
	@echo "Performance testing with different sequence lengths..."
	@echo "This will run multiple tests and may take a moment..."
	@time -p ./$(TARGET) 2>/dev/null || echo "Performance test completed"

# Install (copy to system location)
install: $(TARGET)
	@echo "Installing $(TARGET) to /usr/local/bin/"
	@sudo cp $(TARGET) /usr/local/bin/
	@echo "Installation complete"

# Help
help:
	@echo "Available targets:"
	@echo "  all          - Build the main program (default)"
	@echo "  debug        - Build debug version"
	@echo "  run          - Build and run the program"
	@echo "  run-debug    - Build and run debug version"
	@echo "  test-O*      - Build with different optimization levels"
	@echo "  parity-test  - Compare C logits/intermediates with TFLite (requires Python dependencies)"
	@echo "  extract-weights - Regenerate C headers from the TFLite graph"
	@echo "  extract-v2   - Extract nanoGPT v2 weights and validation assets"
	@echo "  test-v2      - Check v2 logits, context handling and operation profiles"
	@echo "  test-v2-optimized - Check prior unrolled, dual-core runtime on v2"
	@echo "  profile-v2   - Run native per-block operation profiling"
	@echo "  profile      - Build with profiling and generate report"
	@echo "  memcheck     - Run with valgrind memory checking"
	@echo "  static-check - Run static analysis with cppcheck"
	@echo "  single-header- Create single header file version"
	@echo "  single       - Build using single header"
	@echo "  check-headers- Verify all headers are present"
	@echo "  sizes        - Show file sizes"
	@echo "  docs         - Generate documentation (requires doxygen)"
	@echo "  perf-test    - Run performance tests"
	@echo "  clean        - Remove build artifacts"
	@echo "  install      - Install to system (requires sudo)"
	@echo "  help         - Show this help message"

.PHONY: all debug run run-debug clean single-header single check-headers sizes docs perf-test install help memcheck static-check profile test-O0 test-O1 test-O2 test-O3 test quick-test parity-test extract-weights extract-v2 profile-v2 test-v2 test-v2-optimized test-v2-weights test-v2-staged test-v2-attention test-v2-attention-optimized