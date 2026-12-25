#include "inference_engine.hpp"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>
using namespace mlis;
using Clock = std::chrono::steady_clock;

void require(bool ok) { if (!ok) throw std::runtime_error("Pareto fixture invariant failed"); }

void run(const SequentialModel& model, size_t batch, size_t threads, Precision precision,
         size_t iterations, size_t repeat) {
    Tensor input(batch, 16);
    for (size_t i=0; i<input.size(); ++i) input.data[i] = (int(i%17)-8)*0.1f;
    const auto fp = model.forward(input, Precision::FP32);
    const auto expected = model.forward(input, precision);
    const double error = max_abs_diff(fp, expected);
    require(error < 0.02);
    for (size_t r=0; r<batch; ++r) {
        double sum=0;
        for (size_t c=0; c<expected.cols; ++c) {
            float v=expected.data[r*expected.cols+c];
            require(std::isfinite(v) && v>=0 && v<=1); sum+=v;
        }
        require(std::abs(sum-1)<1e-5);
    }
    std::vector<std::vector<double>> times(threads);
    std::vector<std::exception_ptr> errors(threads);
    std::barrier ready(static_cast<std::ptrdiff_t>(threads+1));
    std::barrier start(static_cast<std::ptrdiff_t>(threads+1));
    std::vector<std::thread> workers;
    for (size_t t=0; t<threads; ++t) workers.emplace_back([&,t] {
        try {
            times[t].reserve(iterations);
            for (int i=0; i<20; ++i) require(max_abs_diff(model.forward(input,precision),expected)<1e-6);
        } catch (...) { errors[t]=std::current_exception(); }
        ready.arrive_and_wait();
        start.arrive_and_wait();
        if (errors[t]) return;
        try {
            for (size_t i=0; i<iterations; ++i) {
                auto begin=Clock::now();
                auto output=model.forward(input,precision);
                auto end=Clock::now();
                times[t].push_back(std::chrono::duration<double,std::micro>(end-begin).count());
                for(float v:output.data) require(std::isfinite(v));
                require(max_abs_diff(output,expected)<1e-6);
            }
        } catch (...) { errors[t]=std::current_exception(); }
    });
    ready.arrive_and_wait();
    auto begin=Clock::now();
    start.arrive_and_wait();
    for (auto& worker:workers) worker.join();
    double seconds=std::chrono::duration<double>(Clock::now()-begin).count();
    std::vector<double> all;
    for (size_t t=0; t<threads; ++t) {
        if (errors[t]) std::rethrow_exception(errors[t]);
        all.insert(all.end(),times[t].begin(),times[t].end());
    }
    require(all.size()==threads*iterations && seconds>0);
    std::sort(all.begin(),all.end());
    auto q=[&](double p){return all[size_t(std::ceil(p*all.size()))-1];};
    std::cout << "{\"batch\":"<<batch<<",\"threads\":"<<threads<<",\"precision\":\""
              <<(precision==Precision::FP32?"FP32":"INT8_WEIGHT_ONLY")<<"\",\"repeat\":"<<repeat
              <<",\"samples\":"<<all.size()<<",\"p50_us\":"<<q(.5)<<",\"p95_us\":"<<q(.95)
              <<",\"p99_us\":"<<q(.99)<<",\"wall_seconds\":"<<seconds
              <<",\"items_per_second\":"<<batch*threads*iterations/seconds
              <<",\"max_approximation_error\":"<<error<<"}";
}
int main(int argc,char** argv) {
    try {
        size_t iterations=argc>1?std::stoul(argv[1]):300;
        size_t repeats=argc>2?std::stoul(argv[2]):3;
        require(iterations>=30 && iterations<=5000 && repeats>=1 && repeats<=5);
        auto model=SequentialModel::create_deterministic_mlp({16,64,32,4},Activation::GELU,true,true,20261224);
        struct Config {size_t batch,threads; Precision precision;};
        std::vector<Config> configs;
        for(size_t b:{1U,8U,32U}) for(size_t t:{1U,2U,4U})
            for(auto p:{Precision::FP32,Precision::INT8}) configs.push_back({b,t,p});
        std::cout<<std::setprecision(12)<<"{\"compiler\":\""<<__VERSION__<<"\",\"runs\":[";
        bool comma=false;
        for(size_t r=0;r<repeats;++r) {
            auto order=configs;
            std::rotate(order.begin(),order.begin()+(r*5)%order.size(),order.end());
            if(r%2) std::reverse(order.begin(),order.end());
            for(auto c:order) {if(comma)std::cout<<',';comma=true;run(model,c.batch,c.threads,c.precision,iterations,r);}
        }
        std::cout<<"]}\n";
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
