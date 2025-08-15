#include <fstream>
#include <iostream>
#include <vector>
#include "Test.h"

int main()
{
    auto insideData = readEnvdataCsv("../esp8266_inside.csv");

    auto epochs = {120, 170, 150, 30};
    auto learning_rates = {.5, .6};
    auto train_batch_sizes = {30, 100, 8};

    std::vector<Configuration> configs;
    for (auto e : epochs)
    {
        for (auto lr : learning_rates)
        {
            for (auto tr : train_batch_sizes)
            {
                configs.emplace_back(e, lr, tr);
            }
        }
    }

    auto envLabels = std::vector{"Temperature", "Pressure", "Humidity", "IAQ"};

    // std::mt19937 rng(std::random_device{}()); // Mersenne Twister engine
    // std::vector<std::array<double, 8> > params = {
    //     {0.383433, 1.98882, 2.03974, -2.73778, 1.24502, 0.38293, 0.579105, 0.595824},
    //     {-0.0184036, 0.813413, 0.709404, -1.49356, 0.698395, 0.540882, 0.499557, 0.499768},
    //     {-0.137914, 1.4032, 1.2853, -2.95788, 1.1429, 0.624709, 0.503258, 0.506094},
    //     {0.660255, 1.08382, 2.17926, -2.05359, 1.13248, 0.361619, 0.68926, 0.729562}
    // };

    // GAUSSIAN NOISE PARAMS
    // double noise_mean = 0; // Mean of the noise
    // double noise_stddev = 1; // Standard deviation (controls "spread")
    // std::normal_distribution<double> dist(noise_mean, noise_stddev);
    // for (int j = 0; j < params.size(); j++) {
    //     for (int i = 0; i < params[j].size(); i++) {
    //         //auto rnd = dist(rng);
    //         //params[j][i] = params[j][i] + rnd;
    //         params[j][i] = params[j][i] * 1.15;
    //     }
    // }

    // std::uniform_real_distribution<double> dist(-5, 5); // Uniform distribution [0, 99]
    // std::vector<std::array<double, 8> > params = {
    //     {dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng)},
    //     {dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng)},
    //     {dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng)},
    //     {dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng), dist(rng)},
    // };

    for (int i = 0; i < insideData.size(); i++)
    {
        std::cout << ">> " << envLabels.at(i) << " IN" << std::endl;
        Test test(insideData.at(i), configs);
        test.runAllTests();
        auto result = test.getBestSmapeResult();
        result.printResult();
    }

    return 0;
}
