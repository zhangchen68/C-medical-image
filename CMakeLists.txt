cmake_minimum_required(VERSION 3.24)
project(CppMedicalImageSegmentation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Torch REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(MedicalImageSegmentation src/main.cpp)
target_include_directories(MedicalImageSegmentation PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(MedicalImageSegmentation PRIVATE ${OpenCV_LIBS})

add_executable(TrainTumorUNet src/train_unet.cpp)
target_include_directories(TrainTumorUNet PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(TrainTumorUNet PRIVATE "${TORCH_LIBRARIES}" ${OpenCV_LIBS})

add_executable(PredictTumorUNet src/predict_unet.cpp)
target_include_directories(PredictTumorUNet PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(PredictTumorUNet PRIVATE "${TORCH_LIBRARIES}" ${OpenCV_LIBS})

add_executable(EvaluateTumorUNet src/evaluate_unet.cpp)
target_include_directories(EvaluateTumorUNet PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(EvaluateTumorUNet PRIVATE "${TORCH_LIBRARIES}" ${OpenCV_LIBS})

if(MSVC)
    target_compile_options(MedicalImageSegmentation PRIVATE /W4 /utf-8)
    target_compile_options(TrainTumorUNet PRIVATE /W4 /utf-8)
    target_compile_options(PredictTumorUNet PRIVATE /W4 /utf-8)
    target_compile_options(EvaluateTumorUNet PRIVATE /W4 /utf-8 /bigobj)
    target_compile_options(TrainTumorUNet PRIVATE /bigobj)
    target_compile_options(PredictTumorUNet PRIVATE /bigobj)

    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    foreach(target MedicalImageSegmentation TrainTumorUNet PredictTumorUNet EvaluateTumorUNet)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${TORCH_DLLS} $<TARGET_FILE_DIR:${target}>
            COMMAND_EXPAND_LISTS)
    endforeach()
endif()
