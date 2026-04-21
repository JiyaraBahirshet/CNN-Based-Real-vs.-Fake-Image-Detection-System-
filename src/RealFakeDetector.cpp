#include "RealFakeDetector.h"
#include <iostream>

RealFakeDetector::RealFakeDetector()
{
}

cv::Mat RealFakeDetector::preprocess(const cv::Mat& image)
{
    cv::Mat gray, resized;

    // convert to grayscale
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    // resize for uniform processing
    cv::resize(gray, resized, cv::Size(128, 128));

    return resized;
}

bool RealFakeDetector::detect(const std::string& imagePath)
{
    cv::Mat image = cv::imread(imagePath);

    if (image.empty())
    {
        std::cout << "Image not found\n";
        return false;
    }

    // Show original image
    cv::namedWindow("Input Image", cv::WINDOW_NORMAL);
    cv::resizeWindow("Input Image", 800, 600);
    cv::imshow("Input Image", image);

    cv::Mat processed = preprocess(image);

    // -------- Brightness --------
    double brightness = cv::mean(processed)[0];
    std::cout << "Brightness: " << brightness << std::endl;

    // -------- Edge Detection --------
    cv::Mat edges;
    cv::GaussianBlur(processed, processed, cv::Size(3, 3), 0);
    cv::Canny(processed, edges, 80, 150);

    cv::namedWindow("Edges", cv::WINDOW_NORMAL);
    cv::resizeWindow("Edges", 800, 600);
    cv::imshow("Edges", edges);

    // -------- Noise Detection --------
    cv::Mat laplacian;
    cv::Laplacian(processed, laplacian, CV_64F);

    cv::Scalar meanVal, stdDev;
    cv::meanStdDev(laplacian, meanVal, stdDev);

    double noiseLevel = stdDev[0];
    std::cout << "Noise Level: " << noiseLevel << std::endl;

    // IMPORTANT: refresh windows
    cv::waitKey(0);

    // -------- Decision --------
    if (brightness > 100 && noiseLevel > 5)
    {
        std::cout << "Result: Image is REAL\n";
        return true;
    }
    else
    {
        std::cout << "Result: Image is FAKE\n";
        return false;
    }
}
