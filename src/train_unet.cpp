#include "lgg_dataset.h"
#include "unet2d.h"

#include <torch/torch.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

std::pair<torch::Tensor, torch::Tensor> loadBatch(
    const std::vector<ImageMaskPair>& pairs,
    const std::vector<std::size_t>& indices,
    std::size_t begin,
    std::size_t batchSize,
    bool augment,
    std::mt19937& randomGenerator,
    const torch::Device& device) {
    std::vector<torch::Tensor> images;
    std::vector<torch::Tensor> masks;
    const std::size_t end = std::min(begin + batchSize, indices.size());
    images.reserve(end - begin);
    masks.reserve(end - begin);
    for (std::size_t i = begin; i < end; ++i) {
        auto sample = loadLggPairTensor(pairs[indices[i]], augment, &randomGenerator);
        images.push_back(std::move(sample.first));
        masks.push_back(std::move(sample.second));
    }
    return {torch::stack(images).to(device), torch::stack(masks).to(device)};
}

torch::Tensor segmentationLoss(const torch::Tensor& logits, const torch::Tensor& labels) {
    const auto bce = torch::nn::functional::binary_cross_entropy_with_logits(logits, labels);
    const auto probabilities = torch::sigmoid(logits);
    const auto dimensions = std::vector<int64_t>{1, 2, 3};
    const auto intersection = (probabilities * labels).sum(dimensions);
    const auto denominator = probabilities.sum(dimensions) + labels.sum(dimensions);
    const auto diceLoss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean();
    return bce + diceLoss;
}

double evaluateDice(
    UNet2D& model,
    const std::vector<ImageMaskPair>& pairs,
    std::size_t batchSize,
    const torch::Device& device,
    std::mt19937& randomGenerator) {
    model->eval();
    torch::NoGradGuard noGradient;
    std::vector<std::size_t> indices(pairs.size());
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;

    double intersectionPixels = 0.0;
    double predictedPixels = 0.0;
    double labelPixels = 0.0;
    for (std::size_t begin = 0; begin < indices.size(); begin += batchSize) {
        auto batch = loadBatch(pairs, indices, begin, batchSize, false, randomGenerator, device);
        const auto prediction = (torch::sigmoid(model->forward(batch.first)) >= 0.5).to(torch::kFloat32);
        intersectionPixels += (prediction * batch.second).sum().item<double>();
        predictedPixels += prediction.sum().item<double>();
        labelPixels += batch.second.sum().item<double>();
    }
    const double denominator = predictedPixels + labelPixels;
    return denominator == 0.0 ? 1.0 : (2.0 * intersectionPixels / denominator);
}

std::vector<std::size_t> makeBalancedTrainIndices(
    const std::vector<ImageMaskPair>& pairs,
    std::size_t& positivePairCount) {
    std::vector<std::size_t> indices;
    indices.reserve(pairs.size() * 2);
    positivePairCount = 0;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cv::Mat mask = cv::imread(pairs[i].mask.string(), cv::IMREAD_GRAYSCALE);
        if (mask.empty()) {
            throw std::runtime_error("Could not read mask: " + pairs[i].mask.string());
        }
        cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY);

        indices.push_back(i);
        if (cv::countNonZero(mask) > 0) {
            // Include tumor-positive slices twice per epoch to reduce background bias.
            indices.push_back(i);
            ++positivePairCount;
        }
    }
    return indices;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage:\n"
                  << "  TrainTumorUNet.exe <kaggle_3m_folder> [epochs] [batch_size]\n\n"
                  << "  TrainTumorUNet.exe <kaggle_3m_folder> --check-data\n\n"
                  << "The folder must contain one subfolder per patient, with paired .tif and _mask.tif files.\n"
                  << "Example:\n"
                  << "  TrainTumorUNet.exe D:\\schoolwork\\dataset\\kaggle_3m 30 4\n";
        return 0;
    }

    try {
        const fs::path datasetRoot = argv[1];
        const bool checkDataOnly = argc >= 3 && std::string(argv[2]) == "--check-data";
        const int epochs = !checkDataOnly && argc >= 3 ? std::stoi(argv[2]) : 30;
        const std::size_t batchSize = !checkDataOnly && argc >= 4
            ? static_cast<std::size_t>(std::stoul(argv[3])) : 4;
        if ((!checkDataOnly && epochs <= 0) || batchSize == 0) {
            throw std::runtime_error("epochs and batch_size must be positive");
        }

        const auto allPairs = collectLggPairs(datasetRoot);
        const auto splits = splitLggByPatient(allPairs, 42);
        if (splits.train.empty() || splits.val.empty() || splits.test.empty()) {
            throw std::runtime_error("Patient-level train/validation/test split is empty");
        }

        if (checkDataOnly) {
            const auto sample = loadLggPairTensor(splits.train.front());
            std::cout << "Dataset check passed.\n"
                      << "Patients: " << splits.patientCount << '\n'
                      << "Image-mask pairs: " << allPairs.size() << '\n'
                      << "Train / validation / test pairs: " << splits.train.size() << " / "
                      << splits.val.size() << " / " << splits.test.size() << '\n'
                      << "First sample: " << splits.train.front().image.string() << '\n'
                      << "Image tensor: " << sample.first.sizes() << '\n'
                      << "Mask tensor: " << sample.second.sizes() << '\n'
                      << "Mask foreground pixels: " << sample.second.sum().item<double>() << '\n';
            return 0;
        }

        torch::manual_seed(42);
        std::mt19937 randomGenerator(42);
        const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        std::cout << "Device: " << (device.is_cuda() ? "CUDA" : "CPU") << '\n'
                  << "Patients: " << splits.patientCount << " (split 70% / 15% / 15% by patient)\n"
                  << "Training pairs: " << splits.train.size() << '\n'
                  << "Validation pairs: " << splits.val.size() << '\n'
                  << "Held-out test pairs: " << splits.test.size() << '\n'
                  << "Input: 3-channel TIFF, " << kLggImageSize << " x " << kLggImageSize << '\n';

        UNet2D model;
        model->to(device);
        constexpr double learningRate = 3e-4;
        constexpr int earlyStoppingPatience = 40;
        constexpr double minDiceImprovement = 1e-4;
        torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(learningRate));

        std::size_t positiveTrainPairs = 0;
        std::vector<std::size_t> trainIndices = makeBalancedTrainIndices(
            splits.train, positiveTrainPairs);
        std::cout << "Tumor-positive training pairs: " << positiveTrainPairs << '\n'
                  << "Effective training samples per epoch (2x positive sampling): "
                  << trainIndices.size() << '\n'
                  << "Learning rate: " << learningRate << '\n'
                  << "Early stopping patience: " << earlyStoppingPatience << " epochs\n";

        const fs::path checkpointDirectory = datasetRoot / "checkpoints";
        fs::create_directories(checkpointDirectory);
        // Keep the previous checkpoint intact so the adjusted run can be compared safely.
        const fs::path bestCheckpoint = checkpointDirectory / "best_unet2d_lgg_balanced.pt";
        double bestValidationDice = -1.0;
        int bestEpoch = 0;
        int epochsWithoutImprovement = 0;
        int completedEpochs = 0;

        for (int epoch = 1; epoch <= epochs; ++epoch) {
            model->train();
            std::shuffle(trainIndices.begin(), trainIndices.end(), randomGenerator);
            double totalLoss = 0.0;
            std::size_t batchCount = 0;
            for (std::size_t begin = 0; begin < trainIndices.size(); begin += batchSize) {
                auto batch = loadBatch(splits.train, trainIndices, begin, batchSize,
                                       true, randomGenerator, device);
                optimizer.zero_grad();
                const auto loss = segmentationLoss(model->forward(batch.first), batch.second);
                loss.backward();
                optimizer.step();
                totalLoss += loss.item<double>();
                ++batchCount;
            }

            const double validationDice = evaluateDice(
                model, splits.val, batchSize, device, randomGenerator);
            const double averageLoss = batchCount == 0 ? 0.0 : totalLoss / batchCount;
            std::cout << "Epoch " << epoch << '/' << epochs
                      << "  loss=" << averageLoss
                      << "  val_dice=" << validationDice << '\n';
            completedEpochs = epoch;
            if (validationDice > bestValidationDice + minDiceImprovement) {
                bestValidationDice = validationDice;
                bestEpoch = epoch;
                epochsWithoutImprovement = 0;
                torch::save(model, bestCheckpoint.string());
                std::cout << "  Saved best model: " << bestCheckpoint.string() << '\n';
            } else {
                ++epochsWithoutImprovement;
                if (epochsWithoutImprovement >= earlyStoppingPatience) {
                    std::cout << "Early stopping: validation Dice did not improve for "
                              << earlyStoppingPatience << " epochs.\n";
                    break;
                }
            }
        }

        std::cout << "Training finished after " << completedEpochs << " epoch(s).\n"
                  << "Best validation Dice: " << bestValidationDice
                  << " at epoch " << bestEpoch << '\n'
                  << "Best model: " << bestCheckpoint.string() << '\n'
                  << "Run EvaluateTumorUNet with this same dataset folder to score the held-out patients.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Training error: " << error.what() << '\n';
        return 1;
    }
}
