#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cublasLt.h>
#define TESTING
#include "train_gpt2_fp32.cu"
#undef TESTING
#include "wmma_16x16_v2.cuh"
#include "wmma_v4.cuh"
template<class T>T *alloc(size_t n) {T*p;cudaCheck(cudaMalloc(&p,n*sizeof(T)));return p;}
constexpr size_t wsBytes=32*1024*1024;

struct LT {
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t w,x,y;
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulHeuristicResult_t choice;
    void* ws;
    LT(int M,int N,int K){
        ws=alloc<char>(wsBytes);
        cublasCheck(cublasLtCreate(&handle));
        cublasCheck(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t t=CUBLAS_OP_T;
        cublasCheck(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        cublasCheck(cublasLtMatrixLayoutCreate(&w,CUDA_R_16F,K,N,K));
        cublasCheck(cublasLtMatrixLayoutCreate(&x,CUDA_R_16F,K,M,K));
        cublasCheck(cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,N,M,N));
        cublasCheck(cublasLtMatmulPreferenceCreate(&pref));
        cublasCheck(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsBytes,sizeof(wsBytes)));
        int cnt=0;
        cublasCheck(cublasLtMatmulAlgoGetHeuristic(handle,op,w,x,y,y,pref,1,&choice,&cnt));
        if(cnt!=1 || choice.state!=CUBLAS_STATUS_SUCCESS)exit(4);
    }
    void run(__half* X,__half* W,float* Y){
        const float a=1,b=0;
        cublasCheck(cublasLtMatmul(handle,op,&a,W,w,X,x,&b,Y,y,Y,y,&choice.algo,ws,wsBytes,0));
    }
    ~LT(){
        cublasCheck(cublasLtMatmulPreferenceDestroy(pref));
        cublasCheck(cublasLtMatmulDescDestroy(op));
        cublasCheck(cublasLtMatrixLayoutDestroy(x));
        cublasCheck(cublasLtMatrixLayoutDestroy(w));
        cublasCheck(cublasLtMatrixLayoutDestroy(y));
        cublasCheck(cublasLtDestroy(handle));cudaCheck(cudaFree(ws));
    }
};
template<class T> void compare(T* y, T* ref, size_t n, const char* name, double maxRelative) {
    size_t chunk=std::min(n,size_t(1)<<20); std::vector<T>a(chunk),b(chunk);
    double d=0,norm=0,m=0;size_t bitDiff=0;
    for(size_t pos=0;pos<n;pos+=chunk) {
        size_t count=std::min(n-pos,chunk);
        cudaCheck(cudaMemcpy(a.data(),y+pos,count*sizeof(T),cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(b.data(),ref+pos,count*sizeof(T),cudaMemcpyDeviceToHost));
        for(size_t j=0;j<count;j++){
            double u=a[j],v=b[j];
            if(!std::isfinite(u)||!std::isfinite(v))exit(5);
            bitDiff+=memcmp(&a[j],&b[j],sizeof(T))!=0;
            d+=(u-v)*(u-v);norm+=v*v;m=std::max(m,std::abs(u-v));
        }
    }
    double rel=std::sqrt(d/norm);
    printf("check %s n=%zu bitdiff=%zu maxAbs=%.8g relL2=%.9g\n",name,n,bitDiff,m,rel);
    if(!(rel<=maxRelative) || (maxRelative==0 && bitDiff))exit(6);
}
enum {K4,V1,V2,V4,BLAS,BLASLT,LIN4,LINV4,PREPARED,CASTS,COUNT};
const char* labels[COUNT]={"kernel4","V1","V2","V4","cuBLAS","cuBLASLt","linear_k4","linear_v4","prepared_v4","casts"};
void shape(const char* layer,int M,int N,int K,bool bias,int rounds,int repeats){
    printf("shape %s M=%d N=%d K=%d linear_bias=%d rounds=%d repeats=%d\n",layer,M,N,K,bias,rounds,repeats);
    if(!dd2360::fits_v4(M,N,K))exit(7);
    size_t nx=size_t(M)*K,nw=size_t(N)*K,ny=size_t(M)*N;
    float *xf=alloc<float>(nx),*wf=alloc<float>(nw),*b=alloc<float>(N);
    __half *x=alloc<__half>(nx),*w=alloc<__half>(nw);
    float* y[6]; for(auto& p:y)p=alloc<float>(ny);
    std::mt19937 rng(42);std::uniform_real_distribution<float>d(-1,1);
    auto init=[&](float* ptr,size_t n){
        std::vector<float> h(n);for(auto& v:h)v=d(rng);
        cudaCheck(cudaMemcpy(ptr,h.data(),n*4,cudaMemcpyHostToDevice));
    };
    init(xf,nx);init(wf,nw);init(b,N);
    LT lt(M,N,K); const float a=1,zero=0;
    auto run=[&](int id){
        const float* biasPtr=(id>=LIN4 && bias)?b:nullptr;
        switch(id){
            case K4: case LIN4:
                matmul_forward_kernel4<<<dim3(M/128,N/128),dim3(16,16)>>>(y[K4],xf,wf,biasPtr,K,N);
                break;
            case V1: dd2360::wmma_16x16<<<dim3(N/32,M/32),128>>>(x,w,y[V1],nullptr,M,N,K);break;
            case V2: dd2360::wmma_16x16_v2<<<dim3(N/32,M/32),128>>>(x,w,y[V2],nullptr,M,N,K);break;
            case V4: case PREPARED:
                cudaCheck(dd2360::gemm_v4(x,w,y[id==V4?V4:V1],biasPtr,M,N,K));break;
            case BLAS:
                cublasCheck(cublasGemmEx(cublas_handle,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,
                    &a,w,CUDA_R_16F,K,x,CUDA_R_16F,K,&zero,y[BLAS],CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                break;
            case BLASLT: lt.run(x,w,y[BLASLT]);break;
            case LINV4: cudaCheck(dd2360::linear_v4(y[V4],xf,wf,biasPtr,M,N,K,x,w));break;
            case CASTS:
                dd2360::fp32_to_fp16<<<(nx+255)/256,256>>>(x,xf,nx);
                dd2360::fp32_to_fp16<<<(nw+255)/256,256>>>(w,wf,nw);
                break;
            default:exit(8);
        }
        cudaCheck(cudaGetLastError());
    };
    run(CASTS);
    cudaEvent_t start,stop;cudaCheck(cudaEventCreate(&start));cudaCheck(cudaEventCreate(&stop));
    auto series=[&](std::vector<int> order, int nr, int iters){
        for(int i=0;i<10;i++) for(int id:order)run(id);
        cudaCheck(cudaDeviceSynchronize());
        int n=order.size();std::vector<double> samples[COUNT];
        for(int r=0;r<nr;r++){
            // Williams balanced order, with a different starting kernel each round.
            for(int j=0;j<n;j++){
                int shift=(j%2==1)?(j+1)/2:n-j/2;
                int id=order[(r+shift)%n];
                cudaCheck(cudaEventRecord(start));
                for(int rep=0;rep<iters;rep++)run(id);
                cudaCheck(cudaEventRecord(stop));cudaCheck(cudaEventSynchronize(stop));
                float ms;cudaCheck(cudaEventElapsedTime(&ms,start,stop));
                if(!(ms>0))exit(9);
                samples[id].push_back(double(ms)/iters);
            }
        }
        for(int id:order){
            auto& v=samples[id];
            printf("raw_ms %s %s",layer,labels[id]); for(double ms:v)printf(" %.8f",ms);puts("");
            std::sort(v.begin(),v.end());double mid=(v[(nr-1)/2]+v[nr/2])/2;
            printf("median_ms %s %s %.8f",layer,labels[id],mid);
            if(id<LIN4) printf(" TFLOPS %.5f",2.0*M*N*K/1e9/mid);
            puts("");
        }
        fflush(stdout);
    };
    series({K4,V1,V2,V4,BLAS,BLASLT},rounds,repeats);
    compare(y[V4],y[V2],ny,"V4_vs_V2",0);
    compare(y[V4],y[BLAS],ny,"V4_vs_cuBLAS",1e-4);
    compare(y[V4],y[BLASLT],ny,"V4_vs_cuBLASLt",1e-4);
    compare(y[V4],y[K4],ny,"V4_vs_kernel4",2e-3);
    series({LIN4,LINV4,PREPARED,CASTS},rounds==24?24:12,repeats);
    compare(y[V4],y[V1],ny,"with_cast_vs_prepared",0);
    compare(y[V4],y[K4],ny,"full_linear_vs_kernel4",2e-3);
    cudaCheck(cudaEventDestroy(start));cudaCheck(cudaEventDestroy(stop));
    for(auto p:y)cudaCheck(cudaFree(p));
    cudaCheck(cudaFree(xf));cudaCheck(cudaFree(wf));cudaCheck(cudaFree(b));cudaCheck(cudaFree(x));cudaCheck(cudaFree(w));
}
int main(){
    cublasCheck(cublasCreate(&cublas_handle));
    puts("FP16 input FP32 compute/output; kernel4 FP32. GEMM no bias preconverted. Linear includes casts and per-layer bias. Lt first heuristic 32MiB. 10 warmups.");
    shape("up",4096,3072,768,true,24,100);
    shape("down",4096,768,3072,true,12,30);
    shape("qkv",4096,2304,768,true,12,30);
    shape("proj",4096,768,768,true,12,40);
    shape("head",4096,50304,768,false,12,4);
    cublasCheck(cublasDestroy(cublas_handle));return 0;
}
