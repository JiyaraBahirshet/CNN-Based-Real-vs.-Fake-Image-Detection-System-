#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

class DatasetLoader
{
public:

    void loadDataset(
        const std::string& path,
        std::vector<cv::Mat>& images,
        std::vector<int>& labels
    );

};