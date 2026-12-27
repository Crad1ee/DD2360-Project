#include <vector>
#include <cmath>
#include <cstring>
#define TESTING
#include "train_gpt2_fp32.cu"
#undef TESTING
int main() {
    constexpr int B=4, T=1024, M=B*T;
    cudaCheck(cudaSetDevice(0));
    cublasCheck(cublasCreate(&cublas_handle));
    cublas_compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    cublasCheck(cublasSetMathMode(cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH));
    GPT2 model{};
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");
    DataLoader loader{};
    dataloader_init(&loader,"dev/data/tinyshakespeare/tiny_shakespeare_val.bin",B,T,0,1,0);
    dataloader_reset(&loader);
    dataloader_next_batch(&loader);
    int V=model.config.vocab_size, Vp=model.config.padded_vocab_size;
    auto run = [&](int version){
        if (version) gpt2_enable_wmma(&model,B,T,version==4);
        gpt2_forward(&model,loader.inputs,nullptr,B,T);
        std::vector<float> logits(size_t(M)*Vp);
        cudaCheck(cudaMemcpy(logits.data(),model.acts.output,logits.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return logits;
    };
    auto k4=run(0), v1=run(1), v4=run(4);
    size_t different=0, nonfinite=0;
    int agree=0;
    double sum=0, ref=0, worst=0;
    for(int r=0;r<M;r++){
        const auto start=size_t(r)*Vp;
        int a=0, b=0;
        for(int j=0;j<V;j++){
            const size_t p=start+j;
            different+=std::memcmp(&v1[p],&v4[p],sizeof(float))!=0;
            nonfinite+=!std::isfinite(k4[p])||!std::isfinite(v4[p])||!std::isfinite(v1[p]);
            double delta=double(v4[p])-k4[p];
            sum+=delta*delta;
            ref+=double(k4[p])*k4[p];
            if (fabs(delta)>worst) worst=fabs(delta);
            if(k4[p]>k4[start+a]) a=j;
            if(v4[p]>v4[start+b]) b=j;
        }
        agree+=a==b;
    }
    printf("B=%d T=%d V=%d valid_logits=%zu nonfinite=%zu V4_vs_V1_bitdiff=%zu\n",B,T,V,size_t(M)*V,nonfinite,different);
    printf("V4 vs kernel4 rel_L2=%.9g max_abs=%.9g top1_agree=%d/%d (%.4f%%)\n",sqrt(sum/ref),worst,agree,M,100.*agree/M);
    dataloader_free(&loader);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));
    return nonfinite || different || !(ref>0);
}
