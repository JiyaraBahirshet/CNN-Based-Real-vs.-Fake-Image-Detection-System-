
cmake_minimum_required(VERSION 3.10)

project(RealFakeDetector)

set(CMAKE_CXX_STANDARD 17)

set(OpenCV_DIR "D:/opencv/build/x64/vc16/lib")

find_package(OpenCV REQUIRED)

include_directories(include)

add_executable(RealFakeDetector
    src/main.cpp
    src/RealFakeDetector.cpp
    src/DatasetLoader.cpp
    src/CNN.cpp
)

target_link_libraries(RealFakeDetector ${OpenCV_LIBS})

