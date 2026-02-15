#===============================================================================
# Makefile per Denoiser Toolkit
# Supporta: CPU (OpenMP), CUDA GPU
#===============================================================================

# Compilatori
CXX = g++
NVCC = nvcc

# Flags comuni
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
NVCCFLAGS = -O3 -std=c++14 -Xcompiler -Wall -Xcompiler -Wextra

# Architetture CUDA da supportare
# sm_60: Pascal (GTX 1060/1070/1080)
# sm_70: Volta (V100) / Turing (RTX 2060/2070/2080)
# sm_80: Ampere (RTX 3060/3070/3080/3090)
# sm_90: Ada Lovelace (RTX 4090)
CUDA_ARCH = -gencode arch=compute_60,code=sm_60 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_80,code=sm_80

# Librerie
LDFLAGS = -lm
CUDALDFLAGS = -lcudart

# OpenMP (solo CPU)
OPENMP_FLAGS = -fopenmp -march=native

# Target
.PHONY: all cpu cuda clean help

all: cpu

#-------------------------------------------------------------------------------
# Target CPU
#-------------------------------------------------------------------------------
cpu: denoiser denoiser_fast

denoiser: denoiser.cpp stb_image.h stb_image_write.h
	$(CXX) $(CXXFLAGS) denoiser.cpp -o denoiser $(LDFLAGS)

denoiser_fast: denoiser_fast.cpp stb_image.h stb_image_write.h
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) denoiser_fast.cpp -o denoiser_fast $(LDFLAGS)
	@echo "Build completata: denoiser_fast (CPU OpenMP)"

denoiser_omp: denoiser.cpp stb_image.h stb_image_write.h
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) denoiser.cpp -o denoiser_omp $(LDFLAGS)

#-------------------------------------------------------------------------------
# Target CUDA
#-------------------------------------------------------------------------------
cuda: denoiser_cuda

denoiser_cuda: denoiser_cuda.cu stb_image.h stb_image_write.h
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) denoiser_cuda.cu -o denoiser_cuda $(CUDALDFLAGS)
	@echo "Build completata: denoiser_cuda (GPU CUDA)"

# Stub CUDA (CPU fallback)
denoiser_cuda_stub: denoiser_cuda_stub.cpp stb_image.h stb_image_write.h
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) denoiser_cuda_stub.cpp -o denoiser_cuda $(LDFLAGS)
	@echo "Build completata: denoiser_cuda (stub CPU)"

#-------------------------------------------------------------------------------
# Utility
#-------------------------------------------------------------------------------
clean:
	rm -f denoiser denoiser_fast denoiser_omp denoiser_cuda
	rm -f *.o *.png.tmp
	@echo "Pulizia completata"

help:
	@echo "Denoiser Toolkit - Makefile"
	@echo ""
	@echo "Target disponibili:"
	@echo "  make cpu         - Compila versioni CPU (denoiser, denoiser_fast)"
	@echo "  make cuda        - Compila versione CUDA (richiede GPU NVIDIA)"
	@echo "  make all         - Compila tutto (equivalente a 'make cpu')"
	@echo "  make clean       - Rimuove file compilati"
	@echo "  make help        - Mostra questo help"
	@echo ""
	@echo "Versioni:"
	@echo "  denoiser         - Versione originale (riferimento)"
	@echo "  denoiser_fast    - Versione ottimizzata CPU (OpenMP)"
	@echo "  denoiser_cuda    - Versione GPU (CUDA) - richiede nvcc"
	@echo ""
	@echo "Requisiti:"
	@echo "  CPU:  g++ con supporto C++17 e OpenMP"
	@echo "  GPU:  NVIDIA CUDA Toolkit (nvcc)"

#-------------------------------------------------------------------------------
# Test (non eseguire se non hai GPU per i test CUDA)
#-------------------------------------------------------------------------------
test-cpu: denoiser_fast
	@echo "Test CPU version..."
	./denoiser_fast test_face_static_medium_frame0.png test_face_static_medium_noisy.png test_out.png --amount 0.95
	@echo "Test completato. Check test_out.png"

# NOTA: test-cuda richiede GPU NVIDIA
# test-cuda: denoiser_cuda
# 	@echo "Test CUDA version..."
# 	./denoiser_cuda test_face_static_medium_frame0.png test_face_static_medium_noisy.png test_out_cuda.png --amount 0.95
# 	@echo "Test completato. Check test_out_cuda.png"
