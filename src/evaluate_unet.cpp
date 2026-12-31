#include "lgg_dataset.h"
#include "unet2d.h"

#include <torch/torch.h>

#include <iostream>
#include <stdexcept>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: EvaluateTumorUNet.exe <kaggle_3m_folder> <model.pt>\n"
                  << "Example: EvaluateTumorUNet.exe D:\\schoolwork\\dataset\\kaggle_3m "
                  << "D:\\schoolwork\\dataset\\kaggle_3m\\checkpoints\\best_unet2d_lgg.pt\n";
        return 0;
    }

    try {
        const fs::path datasetRoot = argv[1];
        const fs::path modelPath = argv[2];
        const auto pairs = collectLggPairs(datasetRoot);
        const auto splits = splitLggByPatient(pairs, 42);
        if (splits.test.empty()) {
            throw std::runtime_error("No held-out test pairs were found");
        }

        const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        UNet2D model;
        torch::load(model, modelPath.string());
        model->to(device);
        model->eval();

        torch::NoGradGuard noGradient;
        double intersection = 0.0;
        double predicted = 0.0;
        double groundTruth = 0.0;
        for (std::size_t index = 0; index < splits.test.size(); ++index) {
            auto sample = loadLggPairTensor(splits.test[index]);
            const auto input = sample.first.unsqueeze(0).to(device);
            const auto label = sample.second.unsqueeze(0).to(device);
            const auto binary = (torch::sigmoid(model->forward(input)) >= 0.5).to(torch::kFloat32);
            intersection += (binary * label).sum().item<double>();
            predicted += binary.sum().item<double>();
            groundTruth += label.sum().item<double>();
            if ((index + 1) % 500 == 0 || index + 1 == splits.test.size()) {
                std::cout << "Evaluated " << (index + 1) << "/" << splits.test.size() << " test slices\n";
            }
        }

        const double denominator = predicted + groundTruth;
        const double dice = denominator == 0.0 ? 1.0 : 2.0 * intersection / denominator;
        std::cout << "Device: " << (device.is_cuda() ? "CUDA" : "CPU") << '\n'
                  << "Patient-level split: 70% train / 15% validation / 15% test\n"
                  << "Patients total: " << splits.patientCount
                  << "; held-out test slices: " << splits.test.size() << '\n'
                  << "Test Dice: " << dice << " (" << dice * 100.0 << "%)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Evaluation error: " << error.what() << '\n';
        return 1;
    }
}
