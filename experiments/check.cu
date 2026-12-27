#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <cublas_v2.h>
#include "wmma_16x16_v2.cuh"
#include "wmma_v4.cuh"
#define CK(expr) do {cudaError_t res=(expr); if(res!=cudaSuccess){fprintf(stderr,"cuda line %d: %s\n",__LINE__,cudaGetErrorString(res));exit(2);} } while(0)
#define BL(expr) do {auto res=(expr); if(res!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"blas line %d: %d\n",__LINE__,(int)res);exit(3);} } while(0)
template<class T>T *alloc(size_t n) {T*p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>T *upload(const std::vector<T>& h) {auto p=alloc<T>(h.size()); CK(cudaMemcpy(p,h.data(),sizeof(T)*h.size(),cudaMemcpyHostToDevice)); return p;}
using namespace dd2360;
bool test(int M,int N,int K,cublasHandle_t h) {
    if(!supported(M,N,K)) return false;
    size_t sz=size_t(M)*N;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> f(-1,1);
    std::vector<__half> x(size_t(M)*K),w(size_t(N)*K);
    std::vector<float> b(N);
    for(auto &e:x)e=__float2half(f(rng));
    for(auto &e:w)e=__float2half(f(rng));
    for(auto &e:b)e=f(rng);
    auto dx=upload(x),dw=upload(w);
    auto db=upload(b),v2=alloc<float>(sz),v4=alloc<float>(sz);
    bool small=M<=256;
    std::vector<double> cpu(small?sz:0);
    float *ref=nullptr;
    if(small) {
        for(int i=0;i<M;i++)for(int j=0;j<N;j++)for(int k=0;k<K;k++)
            cpu[size_t(i)*N+j]+=double(__half2float(x[i*K+k]))*__half2float(w[j*K+k]);
    } else {
        ref=alloc<float>(sz);
        const float one=1,zero=0;
        BL(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&one,dw,CUDA_R_16F,K,
                        dx,CUDA_R_16F,K,&zero,ref,CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    const size_t chunk=std::min(sz,size_t(1)<<20);
    std::vector<float> a(chunk),c(chunk),g(chunk);
    dim3 grid(N/BLOCK_N,M/BLOCK_M);
    bool success=true;
    for(int bias=0;bias<=1;bias++){
        CK(cudaMemset(v2,0xff,sz*sizeof(float)));
        CK(cudaMemset(v4,0xff,sz*sizeof(float)));
        wmma_16x16_v2<<<grid,WARPS_PER_BLOCK*32>>>(dx,dw,v2,bias?db:nullptr,M,N,K);
        CK(cudaGetLastError());
        CK(gemm_v4(dx,dw,v4,bias?db:nullptr,M,N,K));
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        size_t nonfinite=0,diff=0,bad=0;
        double maxAbs=0,err=0,norm=0;
        for(size_t base=0;base<sz;base+=chunk){
            const auto num=std::min(chunk,sz-base);
            CK(cudaMemcpy(a.data(),v2+base,num*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c.data(),v4+base,num*4,cudaMemcpyDeviceToHost));
            if(!small) CK(cudaMemcpy(g.data(),ref+base,num*4,cudaMemcpyDeviceToHost));
            for(size_t t=0;t<num;t++){
                size_t idx=base+t;float z=bias?b[idx%N]:0.0f;
                double target=small?(cpu[idx]+z):double(g[t]+z);
                if(!std::isfinite(target)||!std::isfinite(a[t])||!std::isfinite(c[t])){nonfinite++;continue;}
                diff+=std::memcmp(&a[t],&c[t],4)!=0;
                double e=std::abs(double(c[t])-target);
                bad+=e>1e-4+1e-5*std::abs(target);
                maxAbs=std::max(maxAbs,e); err+=e*e;norm+=target*target;
            }
        }
        printf("path=%s %dx%dx%d bias=%d n=%zu ref=%s nonfinite=%zu bitdiff_V2=%zu bad=%zu maxAbs=%.9g rel_L2=%.9g\n",
            fits_v4(M,N,K)?"v4":"fallback",M,N,K,bias,sz,small?"CPU_FP64":"cuBLAS_FP16_FP32",nonfinite,diff,bad,maxAbs,std::sqrt(err/norm));fflush(stdout);
        if(nonfinite||diff||bad)success=false;
    }
    CK(cudaFree(dx));CK(cudaFree(dw));CK(cudaFree(db));CK(cudaFree(v2));CK(cudaFree(v4));
    if(ref)CK(cudaFree(ref));
    return success;
}
int main(int argc,char** argv){
    bool small=argc>1;
    cublasHandle_t h=nullptr;
    if(!small)BL(cublasCreate(&h));
    int shapes[][3]={{32,32,16},{96,64,48},{128,128,64},{128,256,64},{256,128,192},{256,384,128},{4096,3072,768},{4096,768,3072},{4096,2304,768},{4096,768,768},{4096,50304,768}};
    for(auto &d:shapes)if(!small||d[0]<=256)if(!test(d[0],d[1],d[2],h))return 1;
    if(h) BL(cublasDestroy(h));
    CK(cudaDeviceReset());
    return 0;
}
