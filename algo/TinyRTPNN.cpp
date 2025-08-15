#include "TinyRTPNN.h"
#include <numeric>
#include <cmath>
#include <iostream>

namespace RTPNN
{
    void SDP::calculateTrend(const double &value)
    {
        m_trends.push_back((m_trendParam1 * (value - m_values.back())) + (m_trendParam2 * m_trends.back()));
    }

    void SDP::calculateLevel(const double &value)
    {
        m_levels.push_back((m_levelParam1 * value) + (m_levelParam2 * m_levels.back()));
    }

    double SDP::perform(double value, bool trainModel)
    {
        auto val_norm = normalize(value, m_min, m_max);
        if (!m_values.empty())
        {
            calculateLevel(val_norm);
            calculateTrend(val_norm);
        }
        m_values.push_back(val_norm);

        m_predictions.push_back(predict(val_norm));

        if ((m_values.size() > m_trainBatchSize) && trainModel)
        {
            train();
        }
        return denormalize(m_predictions.back(), m_min, m_max);
    }

    double SDP::predict(const double &value)
    {
        return Phi(
            m_weights[0] * m_trends.back() + m_weights[1] * m_levels.back() + m_weights[2] * value + m_weights[3]);
    }

    double SDP::MSE() const
    {
        double sum = 0.0;
        for (int i = 0; i < m_values.size(); i++)
        {
            sum += ((m_values.at(i) - m_predictions.at(i)) * (m_values.at(i) - m_predictions.at(i)));
        }
        return sum / static_cast<double>(m_values.size());
    }

    double SDP::MAE() const
    {
        double sum = 0.0;
        for (int i = 0; i < m_values.size(); i++)
        {
            sum += std::abs(m_predictions.at(i) - m_values.at(i));
        }
        return sum / static_cast<double>(m_values.size());
    }

    double SDP::Phi(double z)
    {
        return 1 / (1 + std::exp(-z));
    }

    double SDP::DPhi(double z)
    {
        return z * (1 - z);
    }

    double SDP::BPTT(double weight, Arg arg)
    {
        double sum = 0.0;

        int N = static_cast<int>(m_values.size());
        for (int i = 0; i < N; ++i)
        {
            auto calc = partSum(i); // dL/dx

            switch (arg)
            {
            case Trends:
                calc *= m_trends[i];
                break;
            case Levels:
                calc *= m_levels[i];
                break;
            case Values:
                calc *= m_values[i];
                break;
            case None:
                break;
            }

            sum += calc;
        }

        return weight - (m_learningRate * 2 / N) * sum;
    }

    double SDP::partSum(int i)
    {
        return (m_values[i] - m_predictions[i]) * -1.0 * DPhi(m_predictions[i]);
    }

    void SDP::updateTrendParams()
    {
        auto sum = 0.0;
        for (int i = 3; i < m_values.size(); ++i)
        {
            sum += partSum(i) * m_weights[0]          // dL/d^xk * d^xk/dt^k
                   * ((m_values[i] - m_values[i - 1]) // dt^k/du^1
                      +
                      (m_trendParam2 * (m_values[i - 1] - m_values[i - 2])) // dt^k/dt^k-1 * dl^k-1/du^1
                      +
                      (m_trendParam2 * m_trendParam2 * (m_values[i - 2] - m_values[i - 3]))
                      // dt^k/dt^k-1 * dt^k-1/dt^k-2 * dt^k-2/du^1
                     );
        }

        m_trendParam1 = m_trendParam1 - (m_learningRate * 2 / m_values.size()) * sum;

        sum = 0.0;
        for (int i = 3; i < m_values.size(); ++i)
        {
            sum += partSum(i) * m_weights[0]          // dL/d^xk * d^xk/dt^k
                   * ((m_values[i] - m_values[i - 1]) // dt^k/du^2
                      +
                      (m_trendParam2 * m_trends[i - 2]) // dt^k/dt^k-1 * dl^k-1/du^2
                      +
                      (m_trendParam2 * m_trendParam2 * m_trends[i - 3])
                      // dt^k/dt^k-1 * dt^k-1/dt^k-2 * dt^k-2/du^2
                     );
        }

        m_trendParam2 = m_trendParam2 - (m_learningRate * 2 / m_values.size()) * sum;
    }

    void SDP::updateLevelParams()
    {
        auto sum = 0.0;
        for (int i = 3; i < m_values.size(); ++i)
        {
            sum += partSum(i) * m_weights[1]          // dL/d^xk * d^xk/dl^k
                   * ((m_values[i] - m_values[i - 1]) // dl^k/dv^1
                      +
                      (m_levelParam2 * m_values[i - 1]) // dl^k/dl^k-1 * dl^k-1/dv^1
                      +
                      (m_levelParam2 * m_levelParam2 * m_values[i - 2])
                      // dl^k/dl^k-1 * dl^k-1/dl^k-2 * dl^k-2/dv^1
                     );
        }
        m_levelParam1 = m_levelParam1 - (m_learningRate * 2 / m_values.size()) * sum;

        sum = 0.0;
        for (int i = 3; i < m_values.size(); ++i)
        {
            sum += partSum(i) * m_weights[1]          // dL/d^xk * d^xk/dl^k
                   * ((m_values[i] - m_values[i - 1]) // dl^k/dv^2
                      +
                      (m_levelParam2 * m_levels[i - 2]) // dl^k/dl^k-1 * dl^k-1/dv^2
                      +
                      (m_levelParam2 * m_levelParam2 * m_levels[i - 3])
                      // dl^k/dl^k-1 * dl^k-1/dl^k-2 * dl^k-2/dv^2
                     );
        }
        m_levelParam2 = m_levelParam2 - (m_learningRate * 2 / m_values.size()) * sum;
    }

#ifdef ESP_CODE
    void SDP::setParams(JsonObject &mlParams)
    {
        m_weights = {mlParams["weights"][0], mlParams["weights"][1], mlParams["weights"][2], mlParams["weights"][3]};
        m_levelParam1 = mlParams["level1"];
        m_levelParam2 = mlParams["level2"];
        m_trendParam1 = mlParams["trend1"];
        m_trendParam2 = mlParams["trend2"];
    }

    void SDP::getParams(JsonObject &mlParams)
    {
        JsonArray weights = mlParams["weights"].to<JsonArray>();
        weights.add(m_weights[0]);
        weights.add(m_weights[1]);
        weights.add(m_weights[2]);
        weights.add(m_weights[3]);
        mlParams["level1"] = m_levelParam1;
        mlParams["level2"] = m_levelParam2;
        mlParams["trend1"] = m_trendParam1;
        mlParams["trend2"] = m_trendParam2;
    }
#endif

    bool SDP::validateSize()
    {
        if (m_values.size() != m_levels.size() || m_values.size() != m_trends.size() || m_values.size() != m_predictions.size())
        {
            return false;
        }
        return true;
    }

    void SDP::train()
    {
        for (int i = 0; i < m_epochs; ++i)
        {
            // Update weights
            m_weights[0] = BPTT(m_weights[0], Arg::Trends);
            m_weights[1] = BPTT(m_weights[1], Arg::Levels);
            m_weights[2] = BPTT(m_weights[2], Arg::Values);
            m_weights[3] = BPTT(m_weights[3], Arg::None);

            // Update trend and level parameters
            updateTrendParams();
            updateLevelParams();

            // Update predictions
            m_predictions.clear();
            for (auto value : m_values)
            {
                m_predictions.push_back(predict(value));
            }
        }

        // After training, clear the vectors but leave last value
        m_values.erase(m_values.begin(), m_values.end() - 1);
        m_levels.erase(m_levels.begin(), m_levels.end() - 1);
        m_trends.erase(m_trends.begin(), m_trends.end() - 1);
        m_predictions.erase(m_predictions.begin(), m_predictions.end() - 1);
    }
}
