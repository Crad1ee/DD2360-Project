#include <cstdlib>
#include <cstdio>
#include <vector>
#include <random>
#include "wmma_16x16_v2.cuh"
#include "wmma_v4.cuh"
#define OK(expr) do{auto e=(expr); if(e!=cudaSuccess){fprintf(stderr,"L%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);} }while(0)
int main(int argc,char**argv){
    int mode=argc>1?atoi(argv[1]):4;
    int M=4096,N=3072,K=768;
    __half *x,*w; float *y;
    std::mt19937 gen(42);std::uniform_real_distribution<float>d(-1,1);
    auto init=[&](auto& p,int n){
        std::vector<__half>a(n);for(auto&v:a)v=__float2half(d(gen));
        OK(cudaMalloc(&p,2*n));OK(cudaMemcpy(p,a.data(),n*2,cudaMemcpyHostToDevice));
    };
    init(x,M*K);init(w,N*K);OK(cudaMalloc(&y,size_t(M)*N*4));
    for(int i=0;i<15;i++){
        if(mode==2) dd2360::wmma_16x16_v2<<<dim3(N/32,M/32),128>>>(x,w,y,nullptr,M,N,K);
        else OK(dd2360::gemm_v4(x,w,y,nullptr,M,N,K));
        OK(cudaGetLastError());
    }
    OK(cudaDeviceSynchronize()); OK(cudaFree(x));OK(cudaFree(w));OK(cudaFree(y));
}
