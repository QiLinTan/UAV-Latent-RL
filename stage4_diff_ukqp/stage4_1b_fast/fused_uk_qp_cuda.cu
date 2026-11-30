// One block per frame. The frozen ADMM steps share the same four exact proximal maps.
// Matrix rows are ordered as [stage, Cartesian axis].

constexpr int H = 4, K = 36, D = 12, WIDTH = 265;
constexpr float SJ = .003f, SA = .2f, SV = 6.f, SR = 50.f, ALPHA = 1.6f;

__device__ __forceinline__ void compare(float& a, float& b) {
    const float lo = fminf(a, b);
    a = fmaxf(a, b);
    b = lo;
}

__device__ __forceinline__ float finish_slack(const float* x, int count, float linear, float quadratic) {
    float sum = -linear, result = 0.f;
    for (int i = 0; i < count; ++i) {
        sum += x[i];
        result = fmaxf(result, sum / (quadratic + i + 1));
    }
    return result;
}

__device__ __forceinline__ float slack4(float* x) {
    const float positive = fmaxf(x[0], 0.f) + fmaxf(x[1], 0.f) + fmaxf(x[2], 0.f) + fmaxf(x[3], 0.f);
    if (positive <= 40.f / SR) return 0.f;
    compare(x[0],x[1]); compare(x[2],x[3]); compare(x[0],x[2]);
    compare(x[1],x[3]); compare(x[1],x[2]);
    return finish_slack(x, 4, 40.f/SR, 400.f/SR);
}

__device__ __forceinline__ float slack8(float* x) {
    float positive = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) positive += fmaxf(x[i],0.f);
    if (positive <= 100.f / SV) return 0.f;
    compare(x[0],x[2]); compare(x[1],x[3]); compare(x[4],x[6]); compare(x[5],x[7]);
    compare(x[0],x[4]); compare(x[1],x[5]); compare(x[2],x[6]); compare(x[3],x[7]);
    compare(x[0],x[1]); compare(x[2],x[3]); compare(x[4],x[5]); compare(x[6],x[7]);
    compare(x[2],x[4]); compare(x[3],x[5]); compare(x[1],x[4]); compare(x[3],x[6]);
    compare(x[1],x[2]); compare(x[3],x[4]); compare(x[5],x[6]);
    return finish_slack(x, 8, 100.f/SV, 1000.f/SV);
}

__device__ __forceinline__ float relaxed(float x, float z, float u, bool initial) {
    return initial ? x : ALPHA*x + (1.f-ALPHA)*z + u;
}

__device__ __forceinline__ void set_pair(float y, float z, float& dest, float& dual, bool initial) {
    dest = z;
    dual = initial ? 0.f : y - z;
}

__device__ __forceinline__ void project_ball(const float* x, float* z, float* u, float radius, bool initial) {
    const float a = relaxed(x[0], z[0], u[0], initial);
    const float b = relaxed(x[1], z[1], u[1], initial);
    const float c = relaxed(x[2], z[2], u[2], initial);
    const float scale = fminf(1.f, radius / fmaxf(sqrtf(a*a + b*b + c*c), 1.e-20f));
    set_pair(a,a*scale,z[0],u[0],initial);
    set_pair(b,b*scale,z[1],u[1],initial);
    set_pair(c,c*scale,z[2],u[2],initial);
}

extern "C" __global__ void ukqp_admm(
    const float* all_factor, const float* all_normal, const unsigned char* all_mask,
    const float* all_bounds, const float* all_af, const float* all_vf, const float* all_rf,
    const float* all_linear, const float* unconstrained_inv, const float* ga,
    const float* gv, const int iterations, float* all_result) {

    const int tid = threadIdx.x, frame = blockIdx.x;
    const float* factor = all_factor + frame*D*D;
    const float* n = all_normal + frame*K*3;
    const unsigned char* mask = all_mask + frame*K;
    const float* bound = all_bounds + frame*K*H;
    const float* af = all_af + frame*D;
    const float* vf = all_vf + frame*D;
    const float* rf = all_rf + frame*K*H;
    const float* linear = all_linear + frame*D;
    float* out = all_result + frame*WIDTH;

    __shared__ float inverse[D*D], rhs[D], j[D], a[D], v[D];
    __shared__ float jz[D], az[D], vz[D], ju[D], au[D], vu[D];
    __shared__ float rz[K*H], ru[K*H], xi[K], zeta;
    __shared__ float nv[K*3], rb[K*H], free_r[K*H];
    for (int index=tid; index<K*H; index+=blockDim.x) {
        rb[index]=bound[index]; free_r[index]=rf[index];
    }
    for (int index=tid; index<K*3; index+=blockDim.x) nv[index]=n[index];
    if (tid<D) {
        // Compute one inverse column using the precomputed Cholesky factor.
        float work[D];
        for (int row=0; row<D; ++row) {
            float sum = (tid==row ? 1.f : 0.f);
            for (int col=0; col<row; ++col) sum -= factor[row*D+col]*work[col];
            work[row] = sum / factor[row*D+row];
        }
        for (int row=D-1; row>=0; --row) {
            float sum = work[row];
            for (int col=row+1; col<D; ++col) sum -= factor[col*D+row]*work[col];
            work[row] = sum / factor[row*D+row];
            inverse[row*D+tid] = work[row];
        }
        float warm = 0.f;
        #pragma unroll
        for (int col=0; col<D; ++col) warm -= unconstrained_inv[tid*D+col]*linear[col];
        j[tid]=warm;
        jz[tid]=az[tid]=vz[tid]=ju[tid]=au[tid]=vu[tid]=0.f;
    }
    if (tid<K) {
        #pragma unroll
        for (int stage=0; stage<H; ++stage) rz[tid*H+stage]=ru[tid*H+stage]=0.f;
    }
    __syncthreads();

    for (int iteration=-1; iteration<iterations; ++iteration) {
        if (iteration>=0) {
            if (tid<D) {
                const int stage = tid/3, dim = tid%3;
                float value = SJ*(jz[tid]-ju[tid])-linear[tid];
                #pragma unroll
                for (int m=0; m<H; ++m) {
                    if (m<stage) continue;
                    const int slot = m*3+dim;
                    float product=0.f;
                    #pragma unroll 4
                    for (int k=0; k<K; ++k)
                        product += (rz[k*H+m]-ru[k*H+m]-free_r[k*H+m])*nv[k*3+dim];
                    value += SA * ga[m*H+stage]*(az[slot]-au[slot]-af[slot]);
                    value += gv[m*H+stage]*(SV*(vz[slot]-vu[slot]-vf[slot])+SR*product);
                }
                rhs[tid]=value;
            }
            __syncthreads();
            if (tid<D) {
                float value = 0.f;
                #pragma unroll
                for (int col=0; col<D; ++col) value += inverse[tid*D+col]*rhs[col];
                j[tid]=value;
            }
            __syncthreads();
        }
        if (tid<D) {
            const int stage=tid/3, dim=tid%3;
            float acc=af[tid], vel=vf[tid];
            #pragma unroll
            for (int col=0; col<H; ++col) {
                acc+=ga[stage*H+col]*j[col*3+dim];
                vel+=gv[stage*H+col]*j[col*3+dim];
            }
            a[tid]=acc; v[tid]=vel;
        }
        __syncthreads();
        const bool initial = iteration<0;
        if (tid<K && mask[tid]) {
            float y[H], excess[H];
            #pragma unroll
            for (int m=0; m<H; ++m) {
                const float product = nv[tid*3]*v[m*3]+nv[tid*3+1]*v[m*3+1]+nv[tid*3+2]*v[m*3+2];
                const int index=tid*H+m;
                y[m]=relaxed(product,rz[index],ru[index],initial);
                excess[m]=y[m]-rb[index];
            }
            const float slack=slack4(excess);
            xi[tid]=slack;
            #pragma unroll
            for (int m=0; m<H; ++m) {
                const int index=tid*H+m;
                set_pair(y[m],fminf(y[m],rb[index]+slack),rz[index],ru[index],initial);
            }
        }
        if (tid>=K && tid<K+H) {
            const int m=tid-K;
            project_ball(j+3*m,jz+3*m,ju+3*m,12.f,initial);
            project_ball(a+3*m,az+3*m,au+3*m,2.2f,initial);
        }
        if (tid==K+H) {
            float y[D], excess[8], length[H];
            #pragma unroll
            for (int m=0; m<H; ++m) {
                const int k=3*m;
                y[k]=relaxed(v[k],vz[k],vu[k],initial);
                y[k+1]=relaxed(v[k+1],vz[k+1],vu[k+1],initial);
                y[k+2]=relaxed(v[k+2],vz[k+2],vu[k+2],initial);
                length[m]=sqrtf(y[k]*y[k]+y[k+1]*y[k+1]);
                excess[m]=length[m]-.8f; excess[H+m]=fabsf(y[k+2])-.3f;
            }
            const float slack=slack8(excess);
            zeta=slack;
            #pragma unroll
            for (int m=0; m<H; ++m) {
                const int k=3*m;
                const float limit=.3f+slack;
                const float ratio=fminf(1.f,(.8f+slack)/fmaxf(length[m],1.e-20f));
                set_pair(y[k],y[k]*ratio,vz[k],vu[k],initial);
                set_pair(y[k+1],y[k+1]*ratio,vz[k+1],vu[k+1],initial);
                set_pair(y[k+2],fminf(limit,fmaxf(-limit,y[k+2])),vz[k+2],vu[k+2],initial);
            }
        }
        __syncthreads();
    }
    if (tid<D) {
        out[tid]=j[tid]; out[D+tid]=jz[tid]; out[2*D+tid]=az[tid]; out[3*D+tid]=vz[tid];
        out[4*D+tid]=ju[tid]; out[5*D+tid]=au[tid]; out[6*D+tid]=vu[tid];
    }
    if (tid<K) {
        #pragma unroll
        for (int m=0; m<H; ++m) out[7*D+tid*H+m]=ru[tid*H+m];
        out[7*D+K*H+tid]=mask[tid] ? xi[tid] : 0.f;
    }
    if (tid==0) out[WIDTH-1]=zeta;
}
