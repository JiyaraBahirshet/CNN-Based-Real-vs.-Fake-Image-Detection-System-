#ifndef REALFAKEDETECTOR_H
#define REALFAKEDETECTOR_H

#include <opencv2/opencv.hpp>
#include <string>

class RealFakeDetector
{
public:
    RealFakeDetector();
    bool detect(const std::string& imagePath);

private:
    cv::Mat preprocess(const cv::Mat& image);
};

#endif