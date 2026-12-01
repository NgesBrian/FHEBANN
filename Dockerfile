# Multi-stage Dockerfile: builds OpenFHE and FHEB from the sources in this directory

# ==============================================================================
# Builder stage
# ==============================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libomp-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# OpenFHE (unit tests, examples and benchmarks disabled to shorten the build)
ARG OPENFHE_VERSION=v1.5.1
WORKDIR /usr/src
RUN git clone --depth 1 --branch ${OPENFHE_VERSION} https://github.com/openfheorg/openfhe-development.git && \
    cd openfhe-development && mkdir build && cd build && \
    cmake -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF .. && \
    make -j$(nproc) && make install && \
    cd /usr/src && rm -rf openfhe-development

# FHEB, from the build context (this repository)
WORKDIR /app
COPY CMakeLists.txt LICENSE.txt ./
COPY include ./include
COPY src ./src
COPY HETrainingModels ./HETrainingModels

ARG MODE=ALL
RUN mkdir -p build && cd build && \
    cmake -DMODE=${MODE} .. && \
    make -j$(nproc)

# ==============================================================================
# Runtime stage
# ==============================================================================
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libomp5 \
    libgomp1 \
    python3 \
    python3-numpy \
    time \
    && rm -rf /var/lib/apt/lists/*

# OpenFHE libraries
COPY --from=builder /usr/local /usr/local
RUN ldconfig

# Binaries and the data they read through ./../<folder>
WORKDIR /app
COPY --from=builder /app/build ./build
COPY weights ./weights
COPY exported_samples ./exported_samples
COPY python ./python
RUN mkdir -p results/Training AllHEKeys encrypted_training_data

# The programs resolve their data folders relative to build/
WORKDIR /app/build
CMD ["/bin/bash"]
