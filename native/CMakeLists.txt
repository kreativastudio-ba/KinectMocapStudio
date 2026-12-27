cmake_minimum_required(VERSION 3.20)
project(kinect_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(KINECT_SDK_DIR "C:/Program Files/Microsoft SDKs/Kinect/v2.0_1409" CACHE PATH "Path to Kinect SDK 2.0")

add_library(kinect_bridge SHARED kinect_bridge.cpp)

target_include_directories(kinect_bridge PRIVATE "${KINECT_SDK_DIR}/inc")
target_link_libraries(kinect_bridge PRIVATE "${KINECT_SDK_DIR}/Lib/x64/Kinect20.lib" ole32)

target_compile_definitions(kinect_bridge PRIVATE
    KINECT_BRIDGE_EXPORTS
    NOMINMAX
    WIN32_LEAN_AND_MEAN
)

set_target_properties(kinect_bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}/bin"
)

# Native Windows GUI Launcher (KinectMocapStudio.exe — zero console window flash)
add_executable(KinectMocapStudio WIN32 launcher.cpp launcher.rc)
target_link_libraries(KinectMocapStudio PRIVATE shlwapi user32)
if (MSVC)
    set_property(TARGET KinectMocapStudio PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_target_properties(KinectMocapStudio PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}/bin"
)
