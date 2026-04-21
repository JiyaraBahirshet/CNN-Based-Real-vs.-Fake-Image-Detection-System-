#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

class CNN
{
public:
    CNN();

    double forward(const cv::Mat& image);

   
    int predict(const cv::Mat& image);

    double trainOneEpoch(std::vector<cv::Mat>& images,
        std::vector<int>& labels);
    void saveModel(const std::string& filename, int epoch, double bestAcc);
    void loadModel(const std::string& filename, int& epoch, double& bestAcc);
    void loadModel(const std::string& filename);

    

private:

    cv::Mat W1;   // input → hidden
    cv::Mat W2;   // hidden → output

    cv::Mat b1;
    double b2;

    double sigmoid(double x);

};
