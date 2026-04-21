#include "DatasetLoader.h"
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

void DatasetLoader::loadDataset(
    const std::string& path,
    std::vector<cv::Mat>& images,
    std::vector<int>& labels)
{
    for (const auto& entry : fs::directory_iterator(path))
    {
        std::string folder = entry.path().filename().string();

        int label;

        if (folder == "REAL")
            label = 1;
        else if (folder == "FAKE")
            label = 0;
        else
            continue;

        for (const auto& file : fs::directory_iterator(entry.path()))
        {
            std::string imgPath = file.path().string();

            cv::Mat img = cv::imread(imgPath);

            if (img.empty())
            {
                std::cout << "Failed to load: " << imgPath << std::endl;
                continue;
            }

            cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
            cv::resize(img, img, cv::Size(64, 64));

            images.push_back(img);
            labels.push_back(label);
        }
    }
}