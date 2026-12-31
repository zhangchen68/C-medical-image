#pragma once

#include <torch/torch.h>

struct ConvBlockImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::BatchNorm2d norm1{nullptr};
    torch::nn::BatchNorm2d norm2{nullptr};

    ConvBlockImpl(int inputChannels, int outputChannels) {
        conv1 = register_module("conv1", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(inputChannels, outputChannels, 3).padding(1).bias(false)));
        norm1 = register_module("norm1", torch::nn::BatchNorm2d(outputChannels));
        conv2 = register_module("conv2", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(outputChannels, outputChannels, 3).padding(1).bias(false)));
        norm2 = register_module("norm2", torch::nn::BatchNorm2d(outputChannels));
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(norm1(conv1(x)));
        x = torch::relu(norm2(conv2(x)));
        return x;
    }
};
TORCH_MODULE(ConvBlock);

struct UNet2DImpl : torch::nn::Module {
    ConvBlock enc1{nullptr}, enc2{nullptr}, enc3{nullptr}, enc4{nullptr};
    ConvBlock bottleneck{nullptr};
    ConvBlock dec4{nullptr}, dec3{nullptr}, dec2{nullptr}, dec1{nullptr};
    torch::nn::MaxPool2d pool{nullptr};
    torch::nn::ConvTranspose2d up4{nullptr}, up3{nullptr}, up2{nullptr}, up1{nullptr};
    torch::nn::Conv2d output{nullptr};

    UNet2DImpl() {
        // LGG MRI images are supplied as three-channel TIFFs.
        enc1 = register_module("enc1", ConvBlock(3, 16));
        enc2 = register_module("enc2", ConvBlock(16, 32));
        enc3 = register_module("enc3", ConvBlock(32, 64));
        enc4 = register_module("enc4", ConvBlock(64, 128));
        bottleneck = register_module("bottleneck", ConvBlock(128, 256));

        pool = register_module("pool", torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2)));
        up4 = register_module("up4", torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(256, 128, 2).stride(2)));
        dec4 = register_module("dec4", ConvBlock(256, 128));
        up3 = register_module("up3", torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(128, 64, 2).stride(2)));
        dec3 = register_module("dec3", ConvBlock(128, 64));
        up2 = register_module("up2", torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(64, 32, 2).stride(2)));
        dec2 = register_module("dec2", ConvBlock(64, 32));
        up1 = register_module("up1", torch::nn::ConvTranspose2d(
            torch::nn::ConvTranspose2dOptions(32, 16, 2).stride(2)));
        dec1 = register_module("dec1", ConvBlock(32, 16));
        output = register_module("output", torch::nn::Conv2d(
            torch::nn::Conv2dOptions(16, 1, 1)));
    }

    torch::Tensor forward(torch::Tensor x) {
        const auto e1 = enc1->forward(x);
        const auto e2 = enc2->forward(pool->forward(e1));
        const auto e3 = enc3->forward(pool->forward(e2));
        const auto e4 = enc4->forward(pool->forward(e3));
        const auto center = bottleneck->forward(pool->forward(e4));

        auto d4 = up4->forward(center);
        d4 = dec4->forward(torch::cat({d4, e4}, 1));
        auto d3 = up3->forward(d4);
        d3 = dec3->forward(torch::cat({d3, e3}, 1));
        auto d2 = up2->forward(d3);
        d2 = dec2->forward(torch::cat({d2, e2}, 1));
        auto d1 = up1->forward(d2);
        d1 = dec1->forward(torch::cat({d1, e1}, 1));
        return output(d1); // logits; apply sigmoid for probabilities
    }
};
TORCH_MODULE(UNet2D);
