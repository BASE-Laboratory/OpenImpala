# ==============================================================================
# OpenImpala Python Bindings — CMakeLists.txt
# ==============================================================================
#
# Builds the _core pybind11 extension module, linking against the existing
# openimpala_io and openimpala_props OBJECT libraries.  AMReX types are
# managed natively — no pyamrex dependency.
#
# Usage (from the top-level build directory):
#   cmake .. -DOPENIMPALA_PYTHON=ON
#   make -j$(nproc)
#
# Or via pip / scikit-build-core:
#   pip install .
# ==============================================================================

cmake_minimum_required(VERSION 3.18)

# --- Find Python and pybind11 ---
find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 2.11 CONFIG REQUIRED)

# --- Build the extension module ---
set(BINDING_SOURCES
    bindings/module.cpp
    bindings/enums.cpp
    bindings/io.cpp
    bindings/props.cpp
    bindings/solvers.cpp
    bindings/config.cpp
)
pybind11_add_module(_core ${BINDING_SOURCES})

# When CUDA is enabled, AMReX headers contain __host__/__device__ attributes
# that require compilation by nvcc.
if(GPU_BACKEND STREQUAL "CUDA")
    set_source_files_properties(${BINDING_SOURCES} PROPERTIES LANGUAGE CUDA)
    if(AMReX_GPU_RDC)
        # When AMReX is built with relocatable device code (RDC), _core must
        # run CUDA's device linker to resolve __cudaRegister* device symbols.
        set_target_properties(_core PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
        )
    endif()
endif()

target_link_libraries(_core PRIVATE
    openimpala_io
    openimpala_props
    AMReX::amrex
    HYPRE::HYPRE
    ${HDF5_CXX_LIBRARIES}
    ${HDF5_C_LIBRARIES}
    TIFF::TIFF
    MPI::MPI_CXX
    nlohmann_json::nlohmann_json
)

target_include_directories(_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/bindings
    ${CMAKE_SOURCE_DIR}/src/io
    ${CMAKE_SOURCE_DIR}/src/props
    ${HDF5_INCLUDE_DIRS}
)

# Compile with C++17 to match the rest of the project
target_compile_features(_core PRIVATE cxx_std_17)

# Drop unused DT_NEEDED libraries (e.g. deprecated libmpi_cxx.so.40 injected by OpenMPI 4's
# FindMPI / mpicxx wrapper) and emit ELF DT_RUNPATH (--enable-new-dtags) so pip/conda OpenMPI
# in <env>/lib ($ORIGIN/../../..) is discovered automatically while LD_LIBRARY_PATH takes precedence.
# Note: when GPU_BACKEND=CUDA and AMReX_GPU_RDC=OFF, CMake sets LINK_LANGUAGE=CUDA yet invokes
# the host C++ linker (g++) directly, which expects -Wl,... rather than nvcc's -Xlinker=...
if(UNIX AND NOT APPLE)
    set_target_properties(_core PROPERTIES
        INSTALL_RPATH "$ORIGIN/../../..;$ORIGIN/../../../openmpi"
    )
    if(GPU_BACKEND STREQUAL "CUDA" AND AMReX_GPU_RDC)
        target_link_options(_core PRIVATE
            -Xlinker=--as-needed
            -Xlinker=--enable-new-dtags
        )
    else()
        target_link_options(_core PRIVATE
            -Wl,--as-needed
            -Wl,--enable-new-dtags
        )
    endif()
endif()

# --- Place the compiled extension directly into the Python package ---
# This ensures Python's relative imports (from . import _core) work 
# natively during local testing. We skip this during wheel builds 
# (when SKBUILD is defined) so scikit-build-core can track the artifact.
if(NOT SKBUILD)
    set_target_properties(_core PROPERTIES 
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/openimpala"
    )
endif()

# --- Install into the Python package layout ---
install(TARGETS _core LIBRARY DESTINATION openimpala COMPONENT python)
install(FILES
    openimpala/__init__.py
    openimpala/py.typed
    openimpala/session.py
    openimpala/exceptions.py
    openimpala/protocol.py
    openimpala/facade.py
    openimpala/autograd.py
    openimpala/cli.py
    openimpala/_solver.py
    openimpala/_certify.py
    openimpala/_io.py
    openimpala/datasets.py
    openimpala/synthetic.py
    DESTINATION openimpala
    COMPONENT python
)

# ==============================================================================
# Python Tests (pytest via CTest)
# ==============================================================================
# Register pytest as a CTest target.  The PYTHONPATH must include both the
# build directory (for _core.so) and the source directory (for the pure-Python
# package).  Tests are only registered when BUILD_TESTING is ON.
if(BUILD_TESTING)
    # Discover pytest executable
    execute_process(
        COMMAND ${Python_EXECUTABLE} -m pytest --version
        RESULT_VARIABLE PYTEST_FOUND
        OUTPUT_QUIET ERROR_QUIET
    )

    if(PYTEST_FOUND EQUAL 0)
        set(PYTHON_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        set(PYTHON_PKG_DIR  "${CMAKE_CURRENT_SOURCE_DIR}")

        # Helper: register one pytest file as a CTest test
        function(openimpala_add_pytest TEST_NAME TEST_FILE)
            add_test(
                NAME ${TEST_NAME}
                COMMAND ${Python_EXECUTABLE} -m pytest
                        ${TEST_FILE}
                        -v --tb=short
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            )
            set_tests_properties(${TEST_NAME} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${PYTHON_PKG_DIR}:$ENV{PYTHONPATH}"
                TIMEOUT 240
                LABELS "python"
            )
        endfunction()
        
        # --- Dual-backend tests (run with either pure-Python or _core) ---
        openimpala_add_pytest(pytest_cli
            "${PYTHON_TEST_DIR}/test_cli.py")
        openimpala_add_pytest(pytest_datasets_and_io
            "${PYTHON_TEST_DIR}/test_datasets_and_io.py")
        openimpala_add_pytest(pytest_v470_ecosystem
            "${PYTHON_TEST_DIR}/test_v470_ecosystem.py")
        openimpala_add_pytest(pytest_v500_ux
            "${PYTHON_TEST_DIR}/test_v500_ux.py")
        openimpala_add_pytest(pytest_v510_volume_protocol
            "${PYTHON_TEST_DIR}/test_v510_volume_protocol.py")
        openimpala_add_pytest(pytest_m1_halfcell_and_twins
            "${PYTHON_TEST_DIR}/test_m1_halfcell_and_twins.py")
        openimpala_add_pytest(pytest_certified_bounds
            "${PYTHON_TEST_DIR}/test_certified_bounds.py")
        openimpala_add_pytest(pytest_v540_features
            "${PYTHON_TEST_DIR}/test_v540_features.py")
        openimpala_add_pytest(pytest_v550_features
            "${PYTHON_TEST_DIR}/test_v550_features.py")

        # --- Tests requiring _core module ---
        openimpala_add_pytest(pytest_enums
            "${PYTHON_TEST_DIR}/test_enums.py")
        openimpala_add_pytest(pytest_facade_helpers
            "${PYTHON_TEST_DIR}/test_facade_helpers.py")
        openimpala_add_pytest(pytest_config
            "${PYTHON_TEST_DIR}/test_config.py")
        openimpala_add_pytest(pytest_volume_fraction
            "${PYTHON_TEST_DIR}/test_volume_fraction.py")
        openimpala_add_pytest(pytest_percolation
            "${PYTHON_TEST_DIR}/test_percolation.py")
        openimpala_add_pytest(pytest_tortuosity
            "${PYTHON_TEST_DIR}/test_tortuosity.py")
        openimpala_add_pytest(pytest_plane_flux_diagnostic
            "${PYTHON_TEST_DIR}/test_plane_flux_diagnostic.py")
        openimpala_add_pytest(pytest_v460_features
            "${PYTHON_TEST_DIR}/test_v460_features.py")

        message(STATUS "Python tests registered with CTest (label: python)")
    else()
        message(STATUS "pytest not found — Python tests will not be registered with CTest")
    endif()
endif()
