#include <opencv2/opencv.hpp>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char* argv[])
{
    if (argc < 3) {
        std::cout << "Usage:\n"
                  << "  MedicalImageSegmentation.exe <mri_image_path> <ground_truth_mask_path>\n\n"
                  << "Example (run from the project folder):\n"
                  << "  build\\Release\\MedicalImageSegmentation.exe data\\mri_slice.png data\\mask.png\n";
        return 0;
    }

    const std::string imagePath = argv[1];
    const std::string groundTruthPath = argv[2];

    // Read the MRI slice and the manually labeled ground-truth mask.
    const cv::Mat gray = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);
    const cv::Mat groundTruthGray = cv::imread(groundTruthPath, cv::IMREAD_GRAYSCALE);

    if (gray.empty()) {
        std::cerr << "Error: cannot read MRI image: " << imagePath << '\n';
        return 1;
    }
    if (groundTruthGray.empty()) {
        std::cerr << "Error: cannot read ground-truth mask: " << groundTruthPath << '\n';
        return 1;
    }
    if (gray.size() != groundTruthGray.size()) {
        std::cerr << "Error: MRI and mask dimensions do not match.\n"
                  << "  MRI:  " << gray.cols << " x " << gray.rows << '\n'
                  << "  Mask: " << groundTruthGray.cols << " x " << groundTruthGray.rows << '\n';
        return 1;
    }

    // Any nonzero mask pixel is foreground (labeled tumor).
    cv::Mat groundTruthMask;
    cv::threshold(groundTruthGray, groundTruthMask, 0, 255, cv::THRESH_BINARY);

    // Otsu segmentation is the prediction being evaluated against the manual mask.
    cv::Mat predictedMask;
    const double thresholdValue = cv::threshold(
        gray, predictedMask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    // Keep the original project's light cleanup of the Otsu prediction.
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(predictedMask, predictedMask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(predictedMask, predictedMask, cv::MORPH_CLOSE, kernel);

    // Dice = 2 * |prediction intersect ground truth| / (|prediction| + |ground truth|).
    cv::Mat intersection;
    cv::bitwise_and(predictedMask, groundTruthMask, intersection);

    const int predictedPixels = cv::countNonZero(predictedMask);
    const int groundTruthPixels = cv::countNonZero(groundTruthMask);
    const int intersectionPixels = cv::countNonZero(intersection);
    const int denominator = predictedPixels + groundTruthPixels;
    const double dice = (denominator == 0)
        ? 1.0
        : (2.0 * static_cast<double>(intersectionPixels) / denominator);

    // Create separate overlays so the Otsu prediction and manual label are easy to compare.
    cv::Mat colorImage;
    cv::cvtColor(gray, colorImage, cv::COLOR_GRAY2BGR);

    cv::Mat predictionOverlay = colorImage.clone();
    predictionOverlay.setTo(cv::Scalar(0, 0, 255), predictedMask); // red: Otsu prediction

    cv::Mat groundTruthOverlay = colorImage.clone();
    groundTruthOverlay.setTo(cv::Scalar(0, 255, 0), groundTruthMask); // green: manual label

    cv::Mat predictionBlended;
    cv::addWeighted(colorImage, 0.70, predictionOverlay, 0.30, 0.0, predictionBlended);

    cv::Mat groundTruthBlended;
    cv::addWeighted(colorImage, 0.70, groundTruthOverlay, 0.30, 0.0, groundTruthBlended);

    std::cout << "MRI image: " << imagePath << '\n'
              << "Ground-truth mask: " << groundTruthPath << '\n'
              << "Image size: " << gray.cols << " x " << gray.rows << '\n'
              << "Otsu threshold: " << thresholdValue << '\n'
              << "Prediction foreground pixels: " << predictedPixels << '\n'
              << "Ground-truth foreground pixels: " << groundTruthPixels << '\n'
              << "Intersection pixels: " << intersectionPixels << '\n'
              << std::fixed << std::setprecision(4)
              << "Dice coefficient: " << dice
              << " (" << std::setprecision(2) << dice * 100.0 << "%)\n";

    if (!cv::imwrite("segmentation_mask.png", predictedMask)) {
        std::cerr << "Warning: could not save segmentation_mask.png\n";
    }
    if (!cv::imwrite("ground_truth_mask.png", groundTruthMask)) {
        std::cerr << "Warning: could not save ground_truth_mask.png\n";
    }
    if (!cv::imwrite("segmentation_overlay.png", predictionBlended)) {
        std::cerr << "Warning: could not save segmentation_overlay.png\n";
    }
    if (!cv::imwrite("ground_truth_overlay.png", groundTruthBlended)) {
        std::cerr << "Warning: could not save ground_truth_overlay.png\n";
    }

    cv::imshow("MRI slice", gray);
    cv::imshow("Otsu prediction mask", predictedMask);
    cv::imshow("Manual ground-truth mask", groundTruthMask);
    cv::imshow("Otsu prediction overlay (red)", predictionBlended);
    cv::imshow("Ground-truth overlay (green)", groundTruthBlended);

    std::cout << "\nSaved output images in the current working directory.\n"
              << "Press any key in an image window to exit.\n";
    cv::waitKey(0);
    return 0;
}
