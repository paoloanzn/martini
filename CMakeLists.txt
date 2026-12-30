cmake_minimum_required(VERSION 3.28)
set(CMAKE_OSX_DEPLOYMENT_TARGET 15.0 CACHE STRING "Minimum macOS version")
project(Martini LANGUAGES C CXX OBJC OBJCXX)
if(NOT APPLE)
    message(FATAL_ERROR "Martini requires macOS and Metal")
endif()
if(CMAKE_BINARY_DIR MATCHES "^${PROJECT_SOURCE_DIR}(/|$)")
    message(FATAL_ERROR "Choose a build directory outside the checkout")
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
foreach(lang C CXX OBJC OBJCXX)
    set(CMAKE_${lang}_EXTENSIONS OFF)
    set(CMAKE_${lang}_STANDARD_REQUIRED ON)
endforeach()
set(CMAKE_C_STANDARD 17)
set(CMAKE_OBJC_STANDARD 17)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD 23)
add_compile_options(-Wall -Wextra -Werror -Wshadow -fblocks
    "$<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>")
include_directories(${PROJECT_SOURCE_DIR})
find_program(TIDY clang-tidy REQUIRED)
find_program(FORMAT clang-format REQUIRED)
get_filename_component(LLVM_BIN "${TIDY}" DIRECTORY)
find_path(LIBCLANG_INCLUDE clang-c/Index.h HINTS "${LLVM_BIN}/../include" REQUIRED)
find_library(LIBCLANG clang HINTS "${LLVM_BIN}/../lib" REQUIRED)
option(MARTINI_LINT "Check every changed translation unit on build" ON)
if(MARTINI_LINT)
    foreach(lang C CXX OBJC OBJCXX)
        set(CMAKE_${lang}_CLANG_TIDY "${TIDY};--quiet;--config-file=${PROJECT_SOURCE_DIR}/.clang-tidy")
    endforeach()
endif()
add_executable(objc-method-complexity linting/objc_method_complexity.cpp)
target_include_directories(objc-method-complexity SYSTEM PRIVATE ${LIBCLANG_INCLUDE})
target_link_libraries(objc-method-complexity PRIVATE ${LIBCLANG})
add_custom_target(lint
    COMMAND ${PROJECT_SOURCE_DIR}/linting/check_sources.sh ${PROJECT_BINARY_DIR}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} DEPENDS objc-method-complexity USES_TERMINAL)
if(MARTINI_LINT)
    add_custom_target(check-style ALL
        COMMAND ${PROJECT_SOURCE_DIR}/linting/check_sources.sh ${PROJECT_BINARY_DIR} --style
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} DEPENDS objc-method-complexity)
endif()
find_package(ZLIB REQUIRED)
add_library(dxbc STATIC shader_translation/dxbc.cpp shader_translation/gfx10.cpp
    shader_translation/opcode_names.cpp shader_translation/instruction_operands.cpp
    shader_translation/control_flow.cpp shader_translation/register_values.cpp
    shader_translation/metal_program.cpp shader_translation/graphics_records.cpp shader_translation/decoder_bridge.cpp)
target_link_libraries(dxbc PUBLIC ZLIB::ZLIB)
add_library(frame-events STATIC telemetry/frame_events.cpp telemetry/process_memory.c
    telemetry/metal_completion.mm presentation/metal_window.m presentation/present_planes.mm presentation/render_frame.mm)
target_link_libraries(frame-events PUBLIC "-framework Metal" "-framework MetalFX" "-framework Foundation"
    "-framework QuartzCore" "-framework AppKit")
add_executable(martini launch/Sources/MartiniLauncher/command_line.mm)
target_link_libraries(martini PRIVATE frame-events dxbc xbox-host)
add_executable(reconstruction-quality telemetry/reconstruction_quality.mm)
target_link_libraries(reconstruction-quality PRIVATE "-framework Foundation" "-framework ImageIO" "-framework CoreGraphics")
add_executable(summarize telemetry/summarize.cpp)
set_source_files_properties(telemetry/summarize.cpp PROPERTIES LANGUAGE OBJCXX)
target_link_libraries(summarize PRIVATE "-framework Foundation")
set_source_files_properties(shader_translation/native_sweep.cpp PROPERTIES LANGUAGE OBJCXX)
add_executable(native-sweep shader_translation/native_sweep.cpp)
target_link_libraries(native-sweep PRIVATE dxbc "-framework Metal" "-framework Foundation")
add_executable(compare-sweeps shader_translation/compare_sweeps.cpp)
find_package(zydis 4 CONFIG REQUIRED)
# Homebrew Zydis 4.1 exports the older unqualified name for its transitive dependency.
if(TARGET Zycore::Zycore AND NOT TARGET Zycore)
    add_library(Zycore ALIAS Zycore::Zycore)
endif()
find_library(FFI ffi REQUIRED)
find_library(OPUS opus REQUIRED)
find_path(OPUS_INCLUDE opus/opus.h REQUIRED)
add_library(xbox-host STATIC xbox_host/pe_image.cpp xbox_host/import_dispatch.cpp xbox_host/thread_environment.cpp
    xbox_host/game_saves.cpp xbox_host/game_runtime.cpp xbox_host/task_queues.cpp xbox_host/c_runtime.cpp xbox_host/wait_handles.cpp xbox_host/process_startup.cpp
    xbox_host/process_arguments.cpp xbox_host/module_lookup.cpp xbox_host/unwind_frames.cpp xbox_host/windows_text.cpp xbox_host/guest_heap.cpp xbox_host/standard_streams.cpp
    xbox_host/event_providers.cpp
    xbox_host/virtual_memory.cpp
    xbox_host/title_drives.cpp xbox_host/format_arguments.cpp
    xbox_host/winsock.cpp
    xbox_host/game_input.mm
    xbox_host/direct_storage.cpp
    xbox_host/window_messages.cpp
    metal_graphics/render_targets.mm metal_graphics/render_pipeline.mm metal_graphics/queue_dependencies.mm metal_graphics/texture_computer.cpp metal_graphics/texture_address.cpp metal_graphics/pipeline_shaders.cpp metal_graphics/shader_pack.cpp metal_graphics/root_signature.cpp metal_graphics/resource_footprints.cpp metal_graphics/device.mm
    xbox_host/threadpool_callbacks.cpp
    xbox_host/spatial_audio.cpp
    xbox_host/audio_processor.cpp
    xbox_host/opus_streams.cpp
    xbox_host/dsp_convolution.cpp
    xbox_host/offline_http.cpp)
# Embed only the fixed BCPack format tables. The decoder and runtime are native C++.
set(BCPACK_PATH "crates/baremetal-formats/src/bcpack-tables.bin")
set(BCPACK_SHA256 1f1d4760419202bb5672f0c428ce51e456b5d08fbaec8f371d043fd94e01c36b)
set(BCPACK_TABLES "$ENV{MARTINI_REFERENCE}/${BCPACK_PATH}" CACHE FILEPATH "BareMetalVI BCPack format tables")
if(NOT EXISTS "${BCPACK_TABLES}")
    set(BCPACK_TABLES "${CMAKE_BINARY_DIR}/bcpack-tables.bin")
    file(DOWNLOAD "https://raw.githubusercontent.com/BareMetalVI/BareMetalVI/9e50e77bb61caeeb1cfd2932701cab27431e6e4f/${BCPACK_PATH}"
        "${BCPACK_TABLES}" EXPECTED_HASH SHA256=${BCPACK_SHA256} TLS_VERIFY ON)
endif()
file(SHA256 "${BCPACK_TABLES}" BCPACK_ACTUAL)
if(NOT BCPACK_ACTUAL STREQUAL BCPACK_SHA256)
    message(FATAL_ERROR "Wrong BCPack table revision")
endif()
target_link_options(xbox-host INTERFACE "LINKER:-sectcreate,__TEXT,__bcpack,${BCPACK_TABLES}")
set_property(TARGET xbox-host APPEND PROPERTY INTERFACE_LINK_DEPENDS "${BCPACK_TABLES}")
# Retained shader containers use the same short BLAKE3 names as the native loader.
find_library(LLVM_SUPPORT LLVMSupport HINTS "${LLVM_BIN}/../lib" REQUIRED)
find_library(LLVM_DEMANGLE LLVMDemangle HINTS "${LLVM_BIN}/../lib" REQUIRED)
find_path(LLVM_C_INCLUDE llvm-c/blake3.h HINTS "${LLVM_BIN}/../include" REQUIRED)
set_property(SOURCE metal_graphics/pipeline_shaders.cpp metal_graphics/shader_pack.cpp APPEND PROPERTY COMPILE_OPTIONS "-isystem${LLVM_C_INCLUDE}")
# Keep captured pipeline descriptions across translator revisions, but never
# reuse a translation (including a cached refusal) from an older emitter.
get_target_property(msl_sources dxbc SOURCES)
set(msl_key "${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_FLAGS};${CMAKE_BUILD_TYPE}")
foreach(input IN ITEMS ${msl_sources} shader_translation/control_flow.hpp shader_translation/dxbc.hpp
        shader_translation/gfx10.hpp shader_translation/instruction_operands.hpp
        shader_translation/metal_program.hpp shader_translation/register_values.hpp
        metal_graphics/pipeline_shaders.cpp metal_graphics/pipeline_shaders.hpp)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/${input}")
    file(SHA256 "${PROJECT_SOURCE_DIR}/${input}" input_key)
    string(APPEND msl_key "${input_key}")
endforeach()
string(SHA256 msl_key "${msl_key}")
set_property(SOURCE metal_graphics/pipeline_shaders.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    MARTINI_MSL_ID="${msl_key}")
target_link_libraries(xbox-host PRIVATE ${LLVM_SUPPORT} ${LLVM_DEMANGLE})
target_include_directories(xbox-host SYSTEM PUBLIC ${OPUS_INCLUDE})
target_link_libraries(xbox-host PUBLIC ${OPUS} dxbc "-framework GameController" "-framework CoreHaptics" "-framework Accelerate" "-framework AudioToolbox" ${FFI} ZLIB::ZLIB frame-events)
add_library(cpu-translation STATIC cpu_translation/discover_functions.cpp cpu_translation/lift_to_c.cpp)
target_link_libraries(cpu-translation PUBLIC xbox-host Zydis::Zydis)
add_executable(translate-image cpu_translation/translate_image.cpp)
target_link_libraries(translate-image PRIVATE cpu-translation)
# Key translated libraries to the code that generates and executes them, not
# to unrelated renderer changes. Reconfigure when a translation input changes.
set(lift_key "${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_FLAGS};${CMAKE_BUILD_TYPE};${zydis_VERSION}")
foreach(input IN ITEMS cpu_translation/discover_functions.cpp cpu_translation/discover_functions.hpp
        cpu_translation/lift_to_c.cpp cpu_translation/lift_to_c.hpp cpu_translation/translate_image.cpp
        cpu_translation/guest_registers.h cpu_translation/vector_lanes.h cpu_translation/translated_unit.h
        xbox_host/pe_image.cpp xbox_host/pe_image.hpp xbox_host/import_dispatch.cpp xbox_host/import_dispatch.hpp
        benchmarking/compile_image.sh)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/${input}")
    file(SHA256 "${PROJECT_SOURCE_DIR}/${input}" input_key)
    string(APPEND lift_key "${input_key}")
endforeach()
execute_process(COMMAND /usr/bin/clang --version OUTPUT_VARIABLE lift_compiler COMMAND_ERROR_IS_FATAL ANY)
string(SHA256 lift_key "${lift_key}${lift_compiler}")
foreach(target IN ITEMS translate-image martini)
    target_compile_definitions(${target} PRIVATE MARTINI_TRANSLATOR_ID="${lift_key}")
endforeach()
add_dependencies(martini translate-image)
include(CTest)
if(BUILD_TESTING)
    add_executable(compile-fixtures cpu_translation/compile_fixtures.cpp)
    target_link_libraries(compile-fixtures PRIVATE cpu-translation)
    add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/translated_fixtures.c
        COMMAND compile-fixtures ${CMAKE_BINARY_DIR}/translated_fixtures.c
        DEPENDS compile-fixtures VERBATIM)
    add_executable(guest-tests xbox_host/guest_tests.cpp ${CMAKE_BINARY_DIR}/translated_fixtures.c)
    target_link_libraries(guest-tests PRIVATE cpu-translation)
    add_test(NAME guest-abi COMMAND guest-tests)
    add_test(NAME guest-cpu COMMAND guest-tests --cpu-translation)
    add_test(NAME guest-launch COMMAND ${PROJECT_SOURCE_DIR}/benchmarking/check_launch.sh ${CMAKE_BINARY_DIR})
    add_executable(game-save-tests xbox_host/game_save_tests.cpp ${CMAKE_BINARY_DIR}/translated_fixtures.c)
    target_link_libraries(game-save-tests PRIVATE xbox-host)
    add_test(NAME game-saves COMMAND game-save-tests)
    add_executable(shader-pack-tests metal_graphics/shader_pack_tests.cpp)
    target_link_libraries(shader-pack-tests PRIVATE xbox-host)
    add_test(NAME shader-pack COMMAND shader-pack-tests ${PROJECT_SOURCE_DIR}/shader_packs/leonida)
    add_executable(leonida-tests metal_graphics/leonida_tests.mm)
    target_link_libraries(leonida-tests PRIVATE "-framework Metal" "-framework Foundation")
    add_test(NAME leonida COMMAND leonida-tests ${PROJECT_SOURCE_DIR}/shader_packs/leonida)
    set_tests_properties(leonida PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    add_test(NAME inspect-shader-pack COMMAND python3 ${PROJECT_SOURCE_DIR}/shader_packs/test_inspect.py)
    add_executable(metalfx-tests metal_graphics/metalfx_tests.mm)
    target_link_libraries(metalfx-tests PRIVATE xbox-host)
    add_test(NAME metalfx COMMAND metalfx-tests)
    set_tests_properties(metalfx PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    add_executable(dxbc-tests shader_translation/dxbc_tests.cpp)
    target_link_libraries(dxbc-tests PRIVATE dxbc)
    add_executable(output-equivalence telemetry/output_equivalence.mm metal_graphics/queue_dependencies.mm)
    target_link_libraries(output-equivalence PRIVATE frame-events dxbc)
    add_test(NAME dxbc COMMAND dxbc-tests)
    add_test(NAME telemetry COMMAND output-equivalence)
    set_tests_properties(telemetry PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    add_test(NAME reconstruction-quality COMMAND reconstruction-quality --self-test)
    add_test(NAME statistics COMMAND summarize --self-test)
    add_test(NAME comparison COMMAND compare-sweeps --self-test)
    add_test(NAME objc-limit COMMAND objc-method-complexity --self-test)
endif()
