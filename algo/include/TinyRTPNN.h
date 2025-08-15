#ifndef TINYRTPNN_H
#define TINYRTPNN_H

#include <vector>
#include <array>
#ifdef ESP_CODE
#include <ArduinoJson.h>
#endif
#include "Utils.h"

namespace RTPNN
{
    class SDP
    {
        enum Arg
        {
            Trends,
            Levels,
            Values,
            None
        };

#ifdef ESP_CODE
        String m_name;
#else
        std::string m_name;
#endif

        std::vector<double> m_values; // values

        std::vector<double> m_levels{0.5};
        std::vector<double> m_trends{0.5};

        std::vector<double> m_predictions;
        std::array<double, 4> m_weights{0.0, 0.0, 0.0, 0.0};

        double m_trendParam1 = 0.5;
        double m_trendParam2 = 0.5;

        double m_levelParam1 = 0.5;
        double m_levelParam2 = 0.5;

        double m_min = 0.0f;
        double m_max = 0.0f;

        double m_learningRate = 0.001;
        double m_epochs = 100;
        int m_trainBatchSize = 16;

        void calculateTrend(const double &value);

        void calculateLevel(const double &value);

        double MSE() const;

        double MAE() const;

        double Phi(double z);

        double DPhi(double z);

        double BPTT(double weight, Arg arg);

        double partSum(int i);

        void updateTrendParams();

        void updateLevelParams();

        bool validateSize();

    public:
        SDP(SensorType sensor_type)
        {
            m_name = sensorConfigs.at(sensor_type).name;
            m_min = sensorConfigs.at(sensor_type).minValue;
            m_max = sensorConfigs.at(sensor_type).maxValue;
        };

        SDP(const double min, const double max, const int epochs, const double learing_rate,
            const int train_batch_size) : m_min(min), m_max(max), m_learningRate(learing_rate), m_epochs(epochs),
                                          m_trainBatchSize(train_batch_size) {
                                          };

        double perform(double value, bool trainModel);

        double predict(const double &value);

#ifdef ESP_CODE
        void setParams(JsonObject &mlParams);
        void getParams(JsonObject &mlParams);
#endif
        void train();
    };
} // namespace RTPNN

#endif