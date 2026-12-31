#pragma once

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

inline constexpr int kLggImageSize = 256;

struct ImageMaskPair {
    fs::path image;
    fs::path mask;
    std::string patientId;
};

struct LggDataSplits {
    std::vector<ImageMaskPair> train;
    std::vector<ImageMaskPair> val;
    std::vector<ImageMaskPair> test;
    std::size_t patientCount = 0;
};

inline std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

inline std::vector<ImageMaskPair> collectLggPairs(const fs::path& datasetRoot) {
    if (!fs::is_directory(datasetRoot)) {
        throw std::runtime_error("Dataset folder does not exist: " + datasetRoot.string());
    }

    std::vector<ImageMaskPair> pairs;
    for (const auto& patientEntry : fs::directory_iterator(datasetRoot)) {
        if (!patientEntry.is_directory()) {
            continue;
        }
        const std::string patientId = patientEntry.path().filename().string();
        for (const auto& imageEntry : fs::directory_iterator(patientEntry.path())) {
            if (!imageEntry.is_regular_file() || lowercase(imageEntry.path().extension().string()) != ".tif") {
                continue;
            }
            const std::string stem = imageEntry.path().stem().string();
            const std::string lowerStem = lowercase(stem);
            constexpr const char* suffix = "_mask";
            if (lowerStem.size() >= 5 && lowerStem.compare(lowerStem.size() - 5, 5, suffix) == 0) {
                continue;
            }

            fs::path maskPath = imageEntry.path().parent_path() / (stem + "_mask.tif");
            if (!fs::is_regular_file(maskPath)) {
                // Be tolerant of an uppercase extension in a locally re-packed copy.
                maskPath = imageEntry.path().parent_path() / (stem + "_mask.TIF");
            }
            if (fs::is_regular_file(maskPath)) {
                pairs.push_back({imageEntry.path(), maskPath, patientId});
            }
        }
    }

    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        if (a.patientId != b.patientId) return a.patientId < b.patientId;
        return a.image.filename().string() < b.image.filename().string();
    });
    return pairs;
}

inline LggDataSplits splitLggByPatient(
    const std::vector<ImageMaskPair>& pairs, std::uint32_t seed = 42) {
    std::set<std::string> uniquePatients;
    for (const auto& pair : pairs) uniquePatients.insert(pair.patientId);
    if (uniquePatients.size() < 3) {
        throw std::runtime_error("At least three patient folders with paired TIFF files are required");
    }

    std::vector<std::string> patients(uniquePatients.begin(), uniquePatients.end());
    std::mt19937 generator(seed);
    std::shuffle(patients.begin(), patients.end(), generator);

    const std::size_t trainCount = patients.size() * 70 / 100;
    const std::size_t valCount = patients.size() * 15 / 100;
    std::set<std::string> trainPatients(patients.begin(), patients.begin() + trainCount);
    std::set<std::string> valPatients(
        patients.begin() + trainCount, patients.begin() + trainCount + valCount);

    LggDataSplits splits;
    splits.patientCount = patients.size();
    for (const auto& pair : pairs) {
        if (trainPatients.count(pair.patientId)) splits.train.push_back(pair);
        else if (valPatients.count(pair.patientId)) splits.val.push_back(pair);
        else splits.test.push_back(pair);
    }
    return splits;
}

inline torch::Tensor lggImageToTensor(const cv::Mat& input) {
    if (input.empty()) throw std::runtime_error("Cannot convert an empty MRI image");
    cv::Mat color;
    if (input.channels() == 3) color = input.clone();
    else if (input.channels() == 1) cv::cvtColor(input, color, cv::COLOR_GRAY2BGR);
    else throw std::runtime_error("Expected a grayscale or three-channel MRI TIFF");

    cv::resize(color, color, cv::Size(kLggImageSize, kLggImageSize), 0.0, 0.0, cv::INTER_LINEAR);
    cv::Mat floatImage;
    color.convertTo(floatImage, CV_32FC3, 1.0 / 255.0);
    std::vector<cv::Mat> channels;
    cv::split(floatImage, channels);
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    std::vector<torch::Tensor> channelTensors;
    channelTensors.reserve(3);
    for (const auto& channel : channels) {
        channelTensors.push_back(torch::from_blob(
            channel.data, {kLggImageSize, kLggImageSize}, options).clone());
    }
    return torch::stack(channelTensors);
}

inline std::pair<torch::Tensor, torch::Tensor> loadLggPairTensor(
    const ImageMaskPair& pair, bool augment = false, std::mt19937* generator = nullptr) {
    cv::Mat image = cv::imread(pair.image.string(), cv::IMREAD_COLOR);
    cv::Mat mask = cv::imread(pair.mask.string(), cv::IMREAD_GRAYSCALE);
    if (image.empty() || mask.empty()) {
        throw std::runtime_error("Could not read TIFF pair: " + pair.image.string());
    }
    if (image.size() != mask.size()) {
        throw std::runtime_error("Image/mask size mismatch: " + pair.image.filename().string());
    }

    cv::resize(image, image, cv::Size(kLggImageSize, kLggImageSize), 0.0, 0.0, cv::INTER_LINEAR);
    cv::resize(mask, mask, cv::Size(kLggImageSize, kLggImageSize), 0.0, 0.0, cv::INTER_NEAREST);
    cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY);
    if (augment && generator != nullptr) {
        std::uniform_int_distribution<int> flip(0, 1);
        if (flip(*generator) != 0) {
            cv::flip(image, image, 1);
            cv::flip(mask, mask, 1);
        }
    }

    auto imageTensor = lggImageToTensor(image);
    cv::Mat maskFloat;
    mask.convertTo(maskFloat, CV_32F, 1.0 / 255.0);
    auto maskTensor = torch::from_blob(
        maskFloat.data, {1, kLggImageSize, kLggImageSize},
        torch::TensorOptions().dtype(torch::kFloat32)).clone();
    return {imageTensor, maskTensor};
}
