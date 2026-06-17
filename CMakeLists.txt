cmake_minimum_required(VERSION 3.24)

project(stf_camera_detect LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

include(cmake/CPM.cmake)

set(
  CCCL_REPOSITORY
  "https://github.com/NVIDIA/cccl"
  CACHE STRING
  "Git repository to fetch CCCL from"
)

set(CCCL_TAG "main" CACHE STRING "Git tag/branch to fetch from CCCL repository")

CPMAddPackage(
  NAME CCCL
  GIT_REPOSITORY "${CCCL_REPOSITORY}"
  GIT_TAG "${CCCL_TAG}"
  OPTIONS "CCCL_ENABLE_UNSTABLE ON"
)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_executable(stf_camera_detect main.cu)

target_compile_options(
  stf_camera_detect
  PUBLIC
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>
)

target_link_libraries(stf_camera_detect PRIVATE CCCL::CCCL CCCL::cudax CUDA::cuda_driver CUDA::cudart)
