cmake_minimum_required (VERSION 3.5.1)

# link-time optimization through INTERPROCEDURAL_OPTIMIZATION (FHEB_LTO) needs the CMake 3.9 behaviour
if(POLICY CMP0069)
    cmake_policy(SET CMP0069 NEW)
endif()

project(FHEB CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

################################################################################
# Build options
################################################################################
#   MODE           : ALL      -> trainModules and tuneResNet20
#                    MODULES  -> trainModules only (per-module forward/backward validation)
#                    FINETUNE -> tuneResNet20 only (end-to-end encrypted ResNet-20 fine-tuning)
#   SECURITY_LEVEL : PERFORMANCE -> the ring dimension of the paper (2^15), sparse ternary secret, HEStd_NotSet
#                    128|192|256 -> HEStd_<n>_classic, OpenFHE picks the ring dimension for the modulus chain
#   BUILD_STATIC   : link the OpenFHE static libraries
#   FHEB_NATIVE    : -march=native (binaries then only run on CPUs with the build machine's instruction sets)
#   FHEB_LTO       : link-time optimization
#   FHEB_WERROR    : keep the -Werror carried by OpenFHE_CXX_FLAGS
set(MODE "ALL" CACHE STRING "Targets to build: ALL, MODULES or FINETUNE")
set_property(CACHE MODE PROPERTY STRINGS "ALL" "MODULES" "FINETUNE")
if(NOT MODE MATCHES "^(ALL|MODULES|FINETUNE)$")
    message(FATAL_ERROR "MODE must be ALL, MODULES or FINETUNE (got '${MODE}')")
endif()

set(SECURITY_LEVEL "PERFORMANCE" CACHE STRING "Security level: PERFORMANCE (not standard), 128, 192 or 256 bits")
set_property(CACHE SECURITY_LEVEL PROPERTY STRINGS "PERFORMANCE" "128" "192" "256")

option(BUILD_STATIC "Link the OpenFHE static libraries" OFF)
option(FHEB_NATIVE "Compile for the CPU of the build machine (-march=native)" OFF)
option(FHEB_LTO "Link-time optimization" OFF)
option(FHEB_WERROR "Treat compiler warnings as errors (the -Werror of OpenFHE_CXX_FLAGS)" OFF)

string(TOUPPER "${SECURITY_LEVEL}" _fheb_sec)
if(_fheb_sec MATCHES "^(PERFORMANCE|NOTSET|0)$")
    set(FHEB_SECURITY_BITS 0)
elseif(_fheb_sec MATCHES "^(128|192|256)$")
    set(FHEB_SECURITY_BITS ${_fheb_sec})
else()
    message(FATAL_ERROR "SECURITY_LEVEL must be PERFORMANCE, 128, 192 or 256 (got '${SECURITY_LEVEL}')")
endif()
# the controllers read FHEON_SECURITY_LEVEL (include/FHEONHEController.h)
add_compile_definitions(FHEON_SECURITY_LEVEL=${FHEB_SECURITY_BITS})

################################################################################
# OpenFHE (and HEXL if available)
################################################################################
find_package(HEXL CONFIG QUIET)
find_package(OpenFHE CONFIG REQUIRED)

message(STATUS "OpenFHE ${BASE_OPENFHE_VERSION}: ${OpenFHE_LIBDIR} (shared: ${OpenFHE_SHARED})")
message(STATUS "OpenFHE built with WITH_NATIVEOPT=${OpenFHE_NATIVEOPT}, OpenMP=${OpenFHE_OPENMP}")
message(STATUS "FHEB mode: ${MODE}, security level: ${SECURITY_LEVEL}")

################################################################################
# Compiler flags
################################################################################
# OpenFHE's own flags (-O3, -fopenmp, MATHBACKEND, ...) come first, then the command-line flags.
set(FHEB_OPENFHE_CXX_FLAGS "${OpenFHE_CXX_FLAGS}")
if(NOT FHEB_WERROR)
    string(REGEX REPLACE "(^| )-Werror( |$)" " " FHEB_OPENFHE_CXX_FLAGS "${FHEB_OPENFHE_CXX_FLAGS}")
endif()
set(CMAKE_CXX_FLAGS "${FHEB_OPENFHE_CXX_FLAGS} ${CMAKE_CXX_FLAGS}")

if(FHEB_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" FHEB_HAS_MARCH_NATIVE)
    if(FHEB_HAS_MARCH_NATIVE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
    endif()
endif()

if(FHEB_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT FHEB_HAS_IPO LANGUAGES CXX)
    if(FHEB_HAS_IPO)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
endif()

include_directories(
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/third-party/include
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
link_directories(${OpenFHE_LIBDIR})

# std::filesystem needs libstdc++fs only with GCC older than 9
set(FHEB_FS_LIBRARY "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.1)
    set(FHEB_FS_LIBRARY stdc++fs)
endif()

if(BUILD_STATIC)
    set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS} -static")
    link_libraries(${OpenFHE_STATIC_LIBRARIES} ${FHEB_FS_LIBRARY})
else()
    set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS}")
    link_libraries(${OpenFHE_SHARED_LIBRARIES} ${FHEB_FS_LIBRARY})
    # load the OpenFHE the programs were built against
    list(APPEND CMAKE_BUILD_RPATH "${OpenFHE_LIBDIR}")
    list(APPEND CMAKE_INSTALL_RPATH "${OpenFHE_LIBDIR}")
endif()

if(TARGET HEXL::hexl)
    link_libraries(HEXL::hexl)
endif()

################################################################################
# Training controllers, compiled once
################################################################################
#   FHEONHEController / FHEONANNController       : CKKS context, keys, encoding, forward primitives (from FHEON)
#   FHEONTrainSupportController                  : rotation-key sets, approximations, encrypted constants
#   FHEONTrain{Forward,Backward}PassController   : encrypted forward and backward operators, encrypted SGD update
#   FHEONTrainStandard{Forward,Backward}Pass...  : multithreaded versions used by tuneResNet20
add_library(fheb_training STATIC
    src/FHEONHEController.cpp
    src/FHEONANNController.cpp
    src/FHEONTrainSupportController.cpp
    src/FHEONTrainForwardPassController.cpp
    src/FHEONTrainBackwardPassController.cpp
)

if(MODE STREQUAL "ALL" OR MODE STREQUAL "FINETUNE")
    add_library(fheb_training_threaded STATIC
        src/FHEONTrainStandardForwardPassController.cpp
        src/FHEONTrainStandardBackwardPassController.cpp
    )
    target_link_libraries(fheb_training_threaded PUBLIC fheb_training)
endif()

################################################################################
# Executables
################################################################################
# trainModules : each forward/backward module run once in isolation on deterministic inputs
#                (compare with python/training/validate_modules.py)
if(MODE STREQUAL "ALL" OR MODE STREQUAL "MODULES")
    add_executable(trainModules HETrainingModels/TrainingModules.cpp)
    target_link_libraries(trainModules fheb_training)
    target_compile_definitions(trainModules PRIVATE DEFAULT_TEST_SIZE=16)
endif()

# tuneResNet20 : one encrypted fine-tuning step of ResNet-20 (forward, cross-entropy loss, backward, SGD) on a batch
#                of 16 encrypted CIFAR-10 images from exported_samples/, starting from weights/tuneresnet20/
if(MODE STREQUAL "ALL" OR MODE STREQUAL "FINETUNE")
    add_executable(tuneResNet20 HETrainingModels/tuneResNet20.cpp)
    target_link_libraries(tuneResNet20 fheb_training_threaded)
    target_compile_definitions(tuneResNet20 PRIVATE DEFAULT_TEST_SIZE=16)
endif()
