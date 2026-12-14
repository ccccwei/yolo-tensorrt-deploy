// Keep diagnostic preprocessing, FP32 I/O checks, and box rounding identical to chapter 01.
#define main baseline_cli_main
#include "../../src/01_baseline/main.cpp"
#undef main

#include <cstring>
#include <dlfcn.h>

int main(int argc, char** argv) {
    try {
        if (argc < 4) throw std::runtime_error("Usage: dump_outputs ENGINE IMAGES NEW_OUTPUT_DIR [PLUGIN.so ...]");
        for (int i = 4; i < argc; ++i) {
            // Keep registered creators alive until every TensorRT object is destroyed.
            if (!dlopen(argv[i], RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
        }
        std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0) throw std::runtime_error("Engine file missing or empty");
        const std::streamsize size = file.tellg();
        std::vector<char> bytes(static_cast<std::size_t>(size));
        if (!file.seekg(0).read(bytes.data(), size)) throw std::runtime_error("Cannot read engine");
        Logger logger;
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine || !valid_engine(*engine)) throw std::runtime_error("Incompatible engine or missing plugin");
        std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create execution context");
        CudaResources cuda;
        if (cudaMalloc(&cuda.input, INPUT_COUNT * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&cuda.output, OUTPUT_COUNT * sizeof(float)) != cudaSuccess ||
            cudaStreamCreate(&cuda.stream) != cudaSuccess ||
            !context->setTensorAddress(INPUT_NAME, cuda.input) ||
            !context->setTensorAddress(OUTPUT_NAME, cuda.output)) throw std::runtime_error("CUDA setup failed");
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(argv[2]))
            if (entry.is_regular_file() && is_image(entry.path())) paths.push_back(entry.path());
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) throw std::runtime_error("Empty image set");
        const std::filesystem::path out(argv[3]);
        if (!std::filesystem::create_directory(out)) throw std::runtime_error("Output directory must be new");
        std::ofstream csv(out / "detections.csv");
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv << "image,class_id,score,left,top,right,bottom\n" << std::setprecision(9);
        std::vector<float> first(OUTPUT_COUNT), repeat(OUTPUT_COUNT);
        for (const auto& path : paths) {
            const std::string name = path.filename().string();
            const cv::Mat image = cv::imread(path.string());
            if (image.empty()) throw std::runtime_error("Decode failed for " + name);
            float scale = 0;
            int px = 0, py = 0;
            const auto input = preprocess(image, scale, px, py);
            if (!infer(*context, cuda, input, first) || !infer(*context, cuda, input, repeat))
                throw std::runtime_error("Inference failed on " + name);
            const auto output_bytes = OUTPUT_COUNT * sizeof(float);
            if (std::memcmp(first.data(), repeat.data(), output_bytes))
                throw std::runtime_error("Repeated execution produced different outputs on " + name);
            std::ofstream raw(out / (name + ".bin"), std::ios::binary);
            raw.exceptions(std::ios::failbit | std::ios::badbit);
            raw.write(reinterpret_cast<const char*>(first.data()), static_cast<std::streamsize>(output_bytes));
            raw.close();
            for (const auto& d : postprocess(first, image, scale, px, py)) {
                csv << csv_quote(name) << ',' << d.class_id << ',' << d.score << ',' << d.box.x << ','
                    << d.box.y << ',' << d.box.x + d.box.width << ',' << d.box.y + d.box.height << '\n';
            }
        }
        csv.close();
        std::cout << "Saved " << paths.size() << " deterministic FP32 outputs in " << out << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
