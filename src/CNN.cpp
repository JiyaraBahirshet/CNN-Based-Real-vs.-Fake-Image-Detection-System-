#include "CNN.h"
#include <iostream>
#include <fstream>
#include <cmath>

// ================= FFT =================
cv::Mat computeFFT(const cv::Mat& img)
{
    cv::Mat floatImg;
    img.convertTo(floatImg, CV_32F);

    cv::Mat planes[] = { floatImg, cv::Mat::zeros(img.size(), CV_32F) };
    cv::Mat complexImg;

    cv::merge(planes, 2, complexImg);
    cv::dft(complexImg, complexImg);
    cv::split(complexImg, planes);

    cv::magnitude(planes[0], planes[1], planes[0]);

    cv::Mat mag = planes[0];

    mag += cv::Scalar::all(1);
    cv::log(mag, mag);

    cv::normalize(mag, mag, 0, 1, cv::NORM_MINMAX);

    return mag;
}

// ================= LBP =================
cv::Mat computeLBP(const cv::Mat& img)
{
    cv::Mat lbp = cv::Mat::zeros(img.rows - 2, img.cols - 2, CV_8UC1);

    for (int i = 1; i < img.rows - 1; i++)
    {
        for (int j = 1; j < img.cols - 1; j++)
        {
            uchar center = img.at<uchar>(i, j);

            unsigned char code = 0;

            code |= (img.at<uchar>(i - 1, j - 1) > center) << 7;
            code |= (img.at<uchar>(i - 1, j) > center) << 6;
            code |= (img.at<uchar>(i - 1, j + 1) > center) << 5;
            code |= (img.at<uchar>(i, j + 1) > center) << 4;
            code |= (img.at<uchar>(i + 1, j + 1) > center) << 3;
            code |= (img.at<uchar>(i + 1, j) > center) << 2;
            code |= (img.at<uchar>(i + 1, j - 1) > center) << 1;
            code |= (img.at<uchar>(i, j - 1) > center) << 0;

            lbp.at<uchar>(i - 1, j - 1) = code;
        }
    }

    return lbp;
}

// ================= CONSTRUCTOR =================
CNN::CNN()
{
    int inputSize = 64 * 64 * 4;
    int hiddenSize = 128;

    W1 = cv::Mat(hiddenSize, inputSize, CV_32F);
    cv::randn(W1, 0, 0.01);

    W2 = cv::Mat(1, hiddenSize, CV_32F);
    cv::randn(W2, 0, 0.01);

    b1 = cv::Mat(hiddenSize, 1, CV_32F, cv::Scalar(0));
    b2 = 0.0;
}

double CNN::sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

// ================= FORWARD =================
double CNN::forward(const cv::Mat& image)
{
    cv::Mat img;

    if (image.channels() == 3)
        cv::cvtColor(image, img, cv::COLOR_BGR2GRAY);
    else
        img = image.clone();

    cv::equalizeHist(img, img);
    cv::resize(img, img, cv::Size(64, 64));
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0);

    // Edges
    cv::Mat edges, edgesY;
    cv::Sobel(img, edges, CV_32F, 1, 0);
    cv::Sobel(img, edgesY, CV_32F, 0, 1);
    edges = edges + edgesY;

    img.convertTo(img, CV_32F, 1.0 / 255);
    edges.convertTo(edges, CV_32F);
    cv::normalize(edges, edges, 0, 1, cv::NORM_MINMAX);

    // LBP
    cv::Mat img8;
    img.convertTo(img8, CV_8U, 255);

    cv::Mat lbp = computeLBP(img8);
    cv::resize(lbp, lbp, cv::Size(64, 64));
    lbp.convertTo(lbp, CV_32F, 1.0 / 255);

    // FFT
    cv::Mat fft = computeFFT(img);
    cv::resize(fft, fft, cv::Size(64, 64));

    // Feature weighting
    img *= 0.5;
    edges *= 0.2;
    lbp *= 0.1;
    fft *= 0.2;

    // Flatten & concat
    cv::Mat f1 = img.reshape(1, 1);
    cv::Mat f2 = edges.reshape(1, 1);
    cv::Mat f3 = lbp.reshape(1, 1);
    cv::Mat f4 = fft.reshape(1, 1);

    cv::Mat features;
    cv::hconcat(std::vector<cv::Mat>{f1, f2, f3, f4}, features);

    cv::normalize(features, features, 0, 1, cv::NORM_MINMAX);

    features = features.t();

    // Hidden
    cv::Mat hidden = W1 * features + b1;

    for (int i = 0; i < hidden.rows; i++)
        hidden.at<float>(i, 0) = std::max(0.0f, hidden.at<float>(i, 0));

    // Output
    cv::Mat result = W2 * hidden;
    double z = result.at<float>(0, 0) + b2;

    return sigmoid(z);
}

// ================= TRAIN =================
double CNN::trainOneEpoch(std::vector<cv::Mat>& images,
    std::vector<int>& labels)
{
    double lr = 0.0005;
    double loss = 0;
    int correct = 0;

    for (size_t i = 0; i < images.size(); i++)
    {
        cv::Mat img;

        if (images[i].channels() == 3)
            cv::cvtColor(images[i], img, cv::COLOR_BGR2GRAY);
        else
            img = images[i].clone();

        cv::equalizeHist(img, img);
        cv::resize(img, img, cv::Size(64, 64));
        cv::GaussianBlur(img, img, cv::Size(3, 3), 0);

        // Edges
        cv::Mat edges, edgesY;
        cv::Sobel(img, edges, CV_32F, 1, 0);
        cv::Sobel(img, edgesY, CV_32F, 0, 1);
        edges = edges + edgesY;

        img.convertTo(img, CV_32F, 1.0 / 255);
        edges.convertTo(edges, CV_32F);
        cv::normalize(edges, edges, 0, 1, cv::NORM_MINMAX);

        // LBP
        cv::Mat img8;
        img.convertTo(img8, CV_8U, 255);

        cv::Mat lbp = computeLBP(img8);
        cv::resize(lbp, lbp, cv::Size(64, 64));
        lbp.convertTo(lbp, CV_32F, 1.0 / 255);

        // FFT
        cv::Mat fft = computeFFT(img);
        cv::resize(fft, fft, cv::Size(64, 64));

        // Weighting
        img *= 0.5;
        edges *= 0.2;
        lbp *= 0.1;
        fft *= 0.2;

        cv::Mat f1 = img.reshape(1, 1);
        cv::Mat f2 = edges.reshape(1, 1);
        cv::Mat f3 = lbp.reshape(1, 1);
        cv::Mat f4 = fft.reshape(1, 1);

        cv::Mat features;
        cv::hconcat(std::vector<cv::Mat>{f1, f2, f3, f4}, features);

        cv::normalize(features, features, 0, 1, cv::NORM_MINMAX);
        features = features.t();

        // Forward
        cv::Mat hidden = W1 * features + b1;

        for (int j = 0; j < hidden.rows; j++)
            hidden.at<float>(j, 0) = std::max(0.0f, hidden.at<float>(j, 0));

        cv::Mat result = W2 * hidden;
        double pred = sigmoid(result.at<float>(0, 0) + b2);

        // Accuracy tracking
        if ((pred > 0.5 && labels[i] == 1) ||
            (pred <= 0.5 && labels[i] == 0))
            correct++;

        // Loss
        loss += (pred - labels[i]) * (pred - labels[i]);

        // Backprop
        double dOutput = (pred - labels[i]) * pred * (1 - pred);

        cv::Mat gradHidden = W2.t() * dOutput;

        for (int k = 0; k < hidden.rows; k++)
            if (hidden.at<float>(k, 0) <= 0)
                gradHidden.at<float>(k, 0) = 0;

        W2 -= lr * dOutput * hidden.t();
        b2 -= lr * dOutput;

        W1 -= lr * gradHidden * features.t();
        b1 -= lr * gradHidden;
    }

    double acc = (double)correct / images.size() * 100.0;

    std::cout << "Loss: " << loss / images.size()
        << " | Accuracy: " << acc << "%" << std::endl;

    return acc;
}

void CNN::saveModel(const std::string& filename, int epoch, double bestAcc)
{
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);

    fs << "W1" << W1;
    fs << "W2" << W2;
    fs << "b1" << b1;
    fs << "b2" << b2;

    fs << "epoch" << epoch;
    fs << "bestAcc" << bestAcc;

    fs.release();
}

void CNN::loadModel(const std::string& filename, int& epoch, double& bestAcc)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);

    if (!fs.isOpened())
    {
        std::cout << "No checkpoint found. Starting fresh...\n";
        epoch = 0;
        bestAcc = 0;
        return;
    }

    fs["W1"] >> W1;
    fs["W2"] >> W2;
    fs["b1"] >> b1;
    fs["b2"] >> b2;

    if (!fs["epoch"].empty()) fs["epoch"] >> epoch;
    else epoch = 0;

    if (!fs["bestAcc"].empty()) fs["bestAcc"] >> bestAcc;
    else bestAcc = 0;

    fs.release();

}
void CNN::loadModel(const std::string& filename)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);

    if (!fs.isOpened())
    {
        std::cout << "Error: Cannot open model file!\n";
        return;
    }


    fs["W1"] >> W1;
    fs["W2"] >> W2;
    fs["b1"] >> b1;
    fs["b2"] >> b2;

    fs.release();
}
int CNN::predict(const cv::Mat& image)
{
    double prob = forward(image);
    return (prob > 0.5) ? 1 : 0;
}

