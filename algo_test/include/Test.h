#ifndef TEST_H
#define TEST_H

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "TinyRTPNN.h"

std::vector<std::vector<double>> readEnvdataCsv(const std::string &filename);
std::vector<std::vector<int>> readWindowCsv(const std::string &filename);
std::vector<long> readLightData(const std::string &filename);

template <class T>
double getMaxData(const std::vector<T> &data)
{
    auto max = std::numeric_limits<T>::min();
    for (const auto el : data)
    {
        if (el > max)
        {
            max = el;
        }
    }
    return max;
}

template <class T>
double getMinData(const std::vector<T> &data)
{
    auto min = std::numeric_limits<T>::max();
    for (const auto el : data)
    {
        if (el < min)
        {
            min = el;
        }
    }
    return min;
}

template <class T>
struct Step
{
    T value;
    double prediction;

    Step(T value, const double prediction) : value(value), prediction(prediction) {
                                             };
};

struct Configuration
{
    int epochs;
    double learning_rate;
    int train_batch_size;

    Configuration(const int epochs, const double learning_rate, const int train_batch_size) : epochs(epochs),
                                                                                              learning_rate(learning_rate), train_batch_size(train_batch_size) {
                                                                                              };
};

template <class T>
struct Result
{
    double smapeWhole{};
    double smapeTrain{};
    double smapeTest{};

    double mseWhole{};
    double mseTrain{};
    double mseTest{};

    double maeWhole{};
    double maeTrain{};
    double maeTest{};

    std::vector<double> mseHistory{};

    std::vector<Step<T>> steps;
    std::array<double, 8> params{};
    Configuration configuration;
    int learningSetSize{};

    explicit Result(const Configuration &config, const int lrSize) : configuration(config), learningSetSize(lrSize) {
                                                                     };

    void printMseHistory()
    {
        std::cout << "MSE history:" << std::endl;
        for (auto i = 0; i < mseHistory.size(); i += 1)
        {
            std::cout << "[" << i << "] " << mseHistory[i] << std::endl;
        }
    }

    void printResult() const
    {
        auto detailed = false;
        std::cout << "=========================================" << std::endl;
        std::cout << "W1 (Trends): " << params[0] << " | ";
        std::cout << "W2 (Levels): " << params[1] << " | ";
        std::cout << "W3 (Values): " << params[2] << " | ";
        std::cout << "W4 (1): " << params[3] << std::endl;
        std::cout << "Level param 1: " << params[4] << " | Level param 2: " << params[5] << std::endl;
        std::cout << "Trend param 1: " << params[6] << " | Trend param 2: " << params[7] << std::endl;
        std::cout << "=========================================" << std::endl;
        if (detailed)
        {
            std::cout << "Whole SMAPE: " << (smapeWhole / steps.size()) * 100 << "%" << std::endl;
            std::cout << "Train SMAPE: " << (smapeTrain / learningSetSize) * 100 << "%" << std::endl;
            std::cout << "Test SMAPE: " << (smapeTest / (steps.size() - learningSetSize)) * 100 << "%" << std::endl;
            std::cout << "=========================================" << std::endl;
            std::cout << "Whole MSE: " << (mseWhole / steps.size()) << std::endl;
            std::cout << "Train MSE: " << (mseTrain / learningSetSize) << std::endl;
            std::cout << "Test MSE: " << (mseTest / (steps.size() - learningSetSize)) << std::endl;
            std::cout << "=========================================" << std::endl;
            std::cout << "Whole MAE: " << (maeWhole / steps.size()) << std::endl;
            std::cout << "Train MAE: " << (maeTrain / learningSetSize) << std::endl;
            std::cout << "Test MAE: " << (maeTest / (steps.size() - learningSetSize)) << std::endl;
        }
        else
        {
            std::cout << "Test SMAPE: " << (smapeTest / (steps.size() - learningSetSize)) * 100 << "%" << std::endl;
            std::cout << "Test MSE: " << (mseTest / (steps.size() - learningSetSize)) << std::endl;
            std::cout << "Test MAE: " << (maeTest / (steps.size() - learningSetSize)) << std::endl;
        }
        std::cout << "=========================================" << std::endl;
        std::cout << "Epochs: " << configuration.epochs << std::endl;
        std::cout << "Learning rate: " << configuration.learning_rate << std::endl;
        std::cout << "Training batch size: " << configuration.train_batch_size << std::endl;
        std::cout << std::endl
                  << std::endl;
    };
};

template <class T>
class Test
{
    std::vector<Configuration> m_configs;
    std::vector<T> m_data;
    std::vector<Result<T>> m_results;

    double m_min;
    double m_max;
    std::array<double, 8> m_params{};
    bool use_params = false;
    int m_learning_set_size;

public:
    Test(const std::vector<T> &data, const std::vector<Configuration> &config) : m_configs(config), m_data(data),
                                                                                 m_min(getMinData<T>(data)), m_max(getMaxData<T>(data)),
                                                                                 m_learning_set_size(static_cast<int>(std::round(m_data.size() * 0.7)))
    {
    }

    Test(const std::vector<T> &data, const std::vector<Configuration> &config,
         const std::array<double, 8> &params) : m_configs(config), m_data(data),
                                                m_min(getMinData<T>(data)), m_max(getMaxData<T>(data)),
                                                m_learning_set_size(-1),
                                                m_params(params)
    {
        use_params = true;
    }

    Result<T> getBestSmapeResult() const
    {
        Result<T> bestResult = m_results.at(0);
        for (int i = 1; i < m_results.size(); ++i)
        {
            if (bestResult.smapeTest > m_results.at(i).smapeTest)
            {
                bestResult = m_results.at(i);
            }
        }
        return bestResult;
    }

    Result<T> getBestMseResult() const
    {
        Result<T> bestResult = m_results.at(0);
        for (int i = 1; i < m_results.size(); ++i)
        {
            if (bestResult.mseTest > m_results.at(i).mseTest)
            {
                bestResult = m_results.at(i);
            }
        }
        return bestResult;
    }

    Result<T> getBestMaeResult() const
    {
        Result<T> bestResult = m_results.at(0);
        for (int i = 1; i < m_results.size(); ++i)
        {
            if (bestResult.maeTest > m_results.at(i).maeTest)
            {
                bestResult = m_results.at(i);
            }
        }
        return bestResult;
    }

    void runAllTests()
    {
        for (const auto config : m_configs)
        {
            run(config);
        }
    }

    void run(Configuration config)
    {
        Result<T> result{config, m_learning_set_size};

        RTPNN::SDP rtpnn{m_min, m_max, config.epochs, config.learning_rate, config.train_batch_size};

        // if (use_params)
        // {
        //     rtpnn.setParams(m_params);
        // }

        int i = 0;
        double pred = 0;

        for (auto el : m_data)
        {
            result.steps.push_back(Step<T>{el, pred});

            // SMAPE
            auto smape_val = std::abs(pred - el) / ((std::abs(el) + std::abs(pred)) / 2);
            result.smapeWhole += smape_val;
            if (i > m_learning_set_size)
            {
                result.smapeTest += smape_val;
            }
            else
            {
                result.smapeTrain += smape_val;
            }

            // MSE
            auto mse_val = (el - pred) * (el - pred);
            result.mseWhole += mse_val;
            if (i > m_learning_set_size)
            {
                result.mseTest += mse_val;
            }
            else
            {
                result.mseTrain += mse_val;
            }

            // MAE
            auto mae_val = std::abs(pred - el);
            result.maeWhole += mae_val;
            if (i > m_learning_set_size)
            {
                result.maeTest += mae_val;
            }
            else
            {
                result.maeTrain += mae_val;
            }

            auto t = i <= m_learning_set_size;
            pred = std::round(rtpnn.perform(static_cast<double>(el), t) * 10) / 10;
            ++i;
        }
        // result.mseHistory = rtpnn.get_mse_history();
        // result.params = rtpnn.getParams();
        m_results.emplace_back(result);
    }
};

#endif