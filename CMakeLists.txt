cmake_minimum_required(VERSION 3.16)
project(AetherMC VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AETHERMC_BUILD_TESTS "Build AetherMC C++ unit tests" ON)
option(AETHERMC_ENABLE_NATIVE "Optimize with -march=native for local CPU SIMD (AVX-512/AVX2)" ON)
option(AETHERMC_ENABLE_OPENMP "Enable OpenMP multi-threading" ON)
option(AETHERMC_ENABLE_HDF5 "Enable native C++ HDF5 .h5m loader (zero MOAB)" ON)

add_library(aethermc SHARED
  src/aethermc.cpp
  src/aethermc_asd.cpp
  src/aethermc_c.cpp
  src/aethermc_io.cpp
  src/aethermc_tetmesh.cpp
  src/aethermc_tetmesh_c.cpp
)
add_library(AetherMC::aethermc ALIAS aethermc)

target_include_directories(aethermc
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(NOT MSVC)
  target_compile_options(aethermc PRIVATE -O3 -Wall -Wextra -fPIC)
  if(AETHERMC_ENABLE_NATIVE)
    target_compile_options(aethermc PRIVATE -march=native)
  endif()
else()
  target_compile_options(aethermc PRIVATE /O2)
endif()

if(AETHERMC_ENABLE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(aethermc PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

if(AETHERMC_ENABLE_HDF5)
  find_package(HDF5 COMPONENTS C QUIET)
  if(HDF5_FOUND)
    message(STATUS "AetherMC: enabling pure-HDF5 C++ .h5m reader (zero MOAB)")
    target_compile_definitions(aethermc PUBLIC AETHERMC_HAS_HDF5)
    target_include_directories(aethermc PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(aethermc PRIVATE ${HDF5_LIBRARIES})
  else()
    message(STATUS "AetherMC: HDF5 not found; C++ .h5m loader disabled (.amc still enabled)")
  endif()
endif()

if(AETHERMC_BUILD_TESTS)
  enable_testing()
  add_executable(test_aethermc_core tests/test_core.cpp)
  target_link_libraries(test_aethermc_core PRIVATE aethermc)
  add_test(NAME test_aethermc_core COMMAND test_aethermc_core)

  add_executable(test_aethermc_tetmesh tests/test_tetmesh.cpp)
  target_link_libraries(test_aethermc_tetmesh PRIVATE aethermc)
  if(AETHERMC_ENABLE_HDF5 AND HDF5_FOUND)
    target_include_directories(test_aethermc_tetmesh PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(test_aethermc_tetmesh PRIVATE ${HDF5_LIBRARIES})
  endif()
  add_test(NAME test_aethermc_tetmesh COMMAND test_aethermc_tetmesh)
endif()

include(GNUInstallDirs)
install(TARGETS aethermc
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
