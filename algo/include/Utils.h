#ifndef UTILS_H
#define UTILS_H
#include <map>
#include <vector>
#include <string>

enum MLAlgo
{
    None,
    rTPNN,
    LinReg,
    LogReg,
    MLP
};

inline std::map<MLAlgo, std::string> algoString = {
    {rTPNN, "rTPNN"},
    {LinReg, "LinReg"},
    {LogReg, "LogReg"}};

enum SensorType
{
    Temperature = 0, // Min: -40     Max: 85       (Celcius degrees)
    Humidity = 1,    // Min: 0       Max: 100      (Percentage)
    IAQ = 2,         // Min: 0       Max: 500      (Quality score)
    Pressure = 3,    // Min: 30000   Max: 110000   (Pa)
    Light = 4,       // Min: 21      Max: 3256     (Analog read)
    Window = 5,      // Min: 0       Max: 1        (Bool)
    Blinds = 6,      // Min: 0       Max: 1        (Bool)
};

struct SensorConfig
{
#ifdef ESP_CODE
    String name;
#else
    std::string name;
#endif
    double minValue;
    double maxValue;
};

inline std::map<SensorType, SensorConfig> sensorConfigs = {
    {Temperature, {"Temperature", -40, 85}},
    {Humidity, {"Humidity", 0, 100}},
    {IAQ, {"IAQ", 0, 500}},
    {Pressure, {"Pressure", 30000, 110000}},
    {Light, {"Light", 21, 3256}},
    {Window, {"Window", 0, 1}},
    {Blinds, {"Blinds", 0, 1}},
};

template <class T>
double normalize(T value, double min, double max)
{
    return static_cast<double>(value - min) / (max - min);
}

template <class T>
double denormalize(T value, double min, double max)
{
    return min + (max - min) * static_cast<double>(value);
}
#endif