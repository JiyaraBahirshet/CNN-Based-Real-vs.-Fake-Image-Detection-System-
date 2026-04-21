
#include "DatasetLoader.h"
#include "CNN.h"
#include <iostream>
#include <algorithm>
#include <random>
#include <windows.h>
#include <shellapi.h>
#include <fstream>

bool fileExists(const std::string& name)
{
    std::ifstream f(name.c_str());
    return f.good();
}

// ================= GLOBAL =================
CNN model;
cv::Mat displayImage;
std::string resultText = "Drop Image Here";

// ================= WINDOW =================
LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
{
    switch (uMsg)
    {
    case WM_DROPFILES:
    {
        HDROP hDrop = (HDROP)wParam;

        char filePath[MAX_PATH];
        DragQueryFile(hDrop, 0, filePath, MAX_PATH);

        cv::Mat img = cv::imread(filePath);

        if (!img.empty())
        {
            displayImage = img.clone();

            double prob = model.forward(img);

            if (prob > 0.6)
                resultText = "REAL";
            else if (prob < 0.4)
                resultText = "FAKE";
            else
                resultText = "UNCERTAIN";

            resultText += " | Confidence: " + std::to_string(prob * 100) + "%";

            InvalidateRect(hwnd, NULL, TRUE);
        }

        DragFinish(hDrop);
        break;
    }

    case WM_PAINT:
    {
        PAINTSTRUCT ps;
        HDC hdc = BeginPaint(hwnd, &ps);

        SetBkMode(hdc, TRANSPARENT);

        if (!displayImage.empty())
        {
            cv::Mat resized;
            cv::resize(displayImage, resized, cv::Size(200, 200));

            cv::Mat rgb;
            cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

            BITMAPINFO bmi = {};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = rgb.cols;
            bmi.bmiHeader.biHeight = -rgb.rows;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 24;

            StretchDIBits(
                hdc, 50, 50, 200, 200,
                0, 0, rgb.cols, rgb.rows,
                rgb.data, &bmi, DIB_RGB_COLORS, SRCCOPY
            );
        }

        // Text color
        if (resultText.find("REAL") != std::string::npos)
            SetTextColor(hdc, RGB(0, 180, 0));
        else if (resultText.find("FAKE") != std::string::npos)
            SetTextColor(hdc, RGB(220, 0, 0));
        else
            SetTextColor(hdc, RGB(150, 150, 150));

        HFONT hFont = CreateFont(28, 0, 0, 0, FW_BOLD,
            FALSE, FALSE, FALSE, ANSI_CHARSET,
            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
            DEFAULT_QUALITY, DEFAULT_PITCH | FF_SWISS,
            "Segoe UI");

        SelectObject(hdc, hFont);
        TextOutA(hdc, 300, 120, resultText.c_str(), resultText.length());
        DeleteObject(hFont);

        EndPaint(hwnd, &ps);
        break;
    }

    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }

    return DefWindowProc(hwnd, uMsg, wParam, lParam);
}

// ================= MAIN =================
int main()
{
    int startEpoch = 0;
    double bestAcc = 0;
    cv::setUseOptimized(true);
    cv::setNumThreads(4);
    int MODE = 3;
    /*
    MODE = 1 → TRAIN + TEST
    MODE = 2 → ONLY TEST
    MODE = 3 → DEMO (UI)
    */

    DatasetLoader loader;

    // ================= TRAIN MODE =================
    if (MODE == 1)
    {
        std::vector<cv::Mat> trainImages;
        std::vector<int> trainLabels;

        loader.loadDataset("D:/MFAI_cp/RealFakeDetector/data/train",
            trainImages, trainLabels);

        std::cout << "Training images: " << trainImages.size() << std::endl;

        // Shuffle
        std::vector<int> idx(trainImages.size());
        for (int i = 0; i < idx.size(); i++) idx[i] = i;

        std::shuffle(idx.begin(), idx.end(), std::mt19937(std::random_device()()));

        std::vector<cv::Mat> shuffledImages(trainImages.size());
        std::vector<int> shuffledLabels(trainLabels.size());

        for (size_t i = 0; i < idx.size(); i++)
        {
            shuffledImages[i] = trainImages[idx[i]];
            shuffledLabels[i] = trainLabels[idx[i]];
        }

        // Train
        int epochs = 250;
        

        // Load checkpoint if exists
        if (fileExists("checkpoint.yml"))
        {
            std::cout << "Loading checkpoint...\n";
            model.loadModel("checkpoint.yml", startEpoch, bestAcc);

            std::cout << "Resuming from Epoch " << startEpoch << std::endl;
            std::cout << "Best Accuracy so far: " << bestAcc << "%\n";
        }

        // Training loop
        for (int e = startEpoch; e < epochs; e++)
        {
            std::cout << "\nEpoch " << e + 1 << "/" << epochs << std::endl;

            double acc = model.trainOneEpoch(shuffledImages, shuffledLabels);

            // ✅ Update best FIRST
            if (acc > bestAcc)
            {
                bestAcc = acc;
                model.saveModel("best_model.yml", e + 1, bestAcc);
                std::cout << "🔥 Best model updated!\n";
            }

            // ✅ THEN save checkpoint (with updated bestAcc)
            model.saveModel("checkpoint.yml", e + 1, bestAcc);
        }

        model.saveModel("model.yml", epochs, bestAcc);

        std::cout << "Model saved ✅\n";
    }

    // ================= TEST MODE =================
    if (MODE == 1 || MODE == 2)
    {
        int tempEpoch;
        double tempAcc;

        model.loadModel("final_model.yml");
        model.saveModel("final_model.yml", tempEpoch, tempAcc);

        std::cout << "Final Model Saved \n";

        std::vector<cv::Mat> testImages;
        std::vector<int> testLabels;

        loader.loadDataset("D:/MFAI_cp/RealFakeDetector/data/test",
            testImages, testLabels);

        int correct = 0;

        for (size_t i = 0; i < testImages.size(); i++)
        {
            if (model.predict(testImages[i]) == testLabels[i])
                correct++;
        }

        double accuracy = (double)correct / testImages.size() * 100;

        std::cout << "Test Accuracy: " << accuracy << "%" << std::endl;
    }

    // ================= DEMO MODE =================
    if (MODE == 3)
    {
        int tempEpoch;
        double tempAcc;

        model.loadModel("final_model.yml");

        const char CLASS_NAME[] = "DragDropWindow";

        WNDCLASS wc = {};
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = GetModuleHandle(NULL);
        wc.lpszClassName = CLASS_NAME;

        RegisterClass(&wc);

        HWND hwnd = CreateWindowEx(
            0, CLASS_NAME,
            "AI Real vs Fake Detector",
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT, CW_USEDEFAULT, 600, 350,
            NULL, NULL, GetModuleHandle(NULL), NULL
        );

        ShowWindow(hwnd, SW_SHOW);
        DragAcceptFiles(hwnd, TRUE);

        MSG msg = {};

        while (GetMessage(&msg, NULL, 0, 0))
        {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
    }

    return 0;
}