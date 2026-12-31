#include "lgg_dataset.h"
#include "unet2d.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage:\n"
                  << "  PredictTumorUNet.exe <model.pt> <mri_slice.tif> [ground_truth_mask.tif]\n\n"
                  << "Example:\n"
                  << "  PredictTumorUNet.exe D:\\schoolwork\\dataset\\kaggle_3m\\checkpoints\\best_unet2d_lgg.pt "
                  << "D:\\schoolwork\\dataset\\kaggle_3m\\TCGA_CS_4941_19960909\\TCGA_CS_4941_19960909_1.tif "
                  << "D:\\schoolwork\\dataset\\kaggle_3m\\TCGA_CS_4941_19960909\\TCGA_CS_4941_19960909_1_mask.tif\n";
        return 0;
    }

    try {
        const fs::path modelPath = argv[1];
        const fs::path imagePath = argv[2];
        const bool hasGroundTruth = argc >= 4;
        const fs::path groundTruthPath = hasGroundTruth ? argv[3] : fs::path();
        cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("Cannot read MRI TIFF: " + imagePath.string());
        }

        const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        UNet2D model;
        torch::load(model, modelPath.string());
        model->to(device);
        model->eval();

        torch::NoGradGuard noGradient;
        const auto input = lggImageToTensor(image).unsqueeze(0).to(device);
        const auto probabilities = torch::sigmoid(model->forward(input))
            .squeeze().to(torch::kCPU).contiguous();
        cv::Mat probabilityMap(kLggImageSize, kLggImageSize, CV_32F,
                               probabilities.data_ptr<float>());
        cv::Mat predictionSmall;
        cv::threshold(probabilityMap, predictionSmall, 0.5, 255.0, cv::THRESH_BINARY);
        predictionSmall.convertTo(predictionSmall, CV_8U);
        cv::Mat prediction;
        cv::resize(predictionSmall, prediction, image.size(), 0.0, 0.0, cv::INTER_NEAREST);

        cv::Mat redLayer = image.clone();
        redLayer.setTo(cv::Scalar(0, 0, 255), prediction);
        cv::Mat overlay;
        cv::addWeighted(image, 0.70, redLayer, 0.30, 0.0, overlay);
        if (!cv::imwrite("unet_prediction.png", prediction) ||
            !cv::imwrite("unet_overlay.png", overlay)) {
            throw std::runtime_error("Could not save prediction images in the current folder");
        }

        std::cout << "Device: " << (device.is_cuda() ? "CUDA" : "CPU") << '\n'
                  << "Prediction mask: unet_prediction.png\n"
                  << "Overlay: unet_overlay.png\n";

        if (hasGroundTruth) {
            cv::Mat groundTruth = cv::imread(groundTruthPath.string(), cv::IMREAD_GRAYSCALE);
            if (groundTruth.empty()) {
                throw std::runtime_error("Cannot read ground-truth mask: " + groundTruthPath.string());
            }
            if (groundTruth.size() != prediction.size()) {
                cv::resize(groundTruth, groundTruth, prediction.size(), 0.0, 0.0, cv::INTER_NEAREST);
            }
            cv::threshold(groundTruth, groundTruth, 0, 255, cv::THRESH_BINARY);
            cv::Mat intersection;
            cv::bitwise_and(prediction, groundTruth, intersection);
            const double denominator = cv::countNonZero(prediction) + cv::countNonZero(groundTruth);
            const double dice = denominator == 0.0 ? 1.0 :
                2.0 * cv::countNonZero(intersection) / denominator;
            std::cout << "Dice: " << dice << " (" << dice * 100.0 << "%)\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Prediction error: " << error.what() << '\n';
        return 1;
    }
}
