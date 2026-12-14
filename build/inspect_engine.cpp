#include <NvInferRuntime.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
class Logger : public nvinfer1::ILogger {
    void log(Severity, const char* message) noexcept override { std::cerr << message << '\n'; }
};
int main() {
    std::ifstream f("weights/yolo26n.fp16.engine", std::ios::binary | std::ios::ate);
    std::vector<char> data(static_cast<std::size_t>(f.tellg()));
    f.seekg(0);
    f.read(data.data(), static_cast<std::streamsize>(data.size()));
    Logger log;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(log));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!engine) return 1;
    std::cout << "IO=" << engine->getNbIOTensors() << " implicit=" << engine->hasImplicitBatchDimension() << '\n';
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        const char* name = engine->getIOTensorName(i);
        const auto dims = engine->getTensorShape(name);
        std::cout << name << " dims=";
        for (int j=0; j<dims.nbDims; ++j) std::cout << dims.d[j] << ',';
        std::cout << " mode=" << static_cast<int>(engine->getTensorIOMode(name))
                  << " dtype=" << static_cast<int>(engine->getTensorDataType(name))
                  << " fmt=" << static_cast<int>(engine->getTensorFormat(name))
                  << " components=" << engine->getTensorComponentsPerElement(name)
                  << " vecdim=" << engine->getTensorVectorizedDim(name)
                  << " loc=" << static_cast<int>(engine->getTensorLocation(name)) << '\n';
    }
}
