#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Params { uint size; uint channels; };

// DITTO's fixed 142 -> 22, 7x7x7 mask convolution. Gather tiles directly instead
// of materializing the multi-GiB im2col tensor. Products are F16, accumulation F32.
kernel void motion_mask(device const float * input [[buffer(0)]],
    device const half * weights [[buffer(1)]], device float * output [[buffer(2)]],
    device const float * bias [[buffer(3)]], threadgroup half * shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int channels = 142, padded_channels = 160, reduction = 343 * padded_channels;
    constexpr int positions = 16 * 64 * 64;
    const int row_base = group.y * 64;
    const int row = row_base + tid / 2;
    const int ox = row % 64, oy = (row / 64) % 64, oz = row / 4096;
    const int weight_row = min(int(tid / 4), 21);
    threadgroup half * a_tile = shared, * b_tile = shared + 2048;
    simdgroup_half8x8 a[4], b[2];
    simdgroup_float8x8 accum[8];
    for (short i = 0; i < 8; ++i) accum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int base = 0; base < reduction; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k = base + 16 * (tid % 2), channel = k % padded_channels, tap = k / padded_channels;
        const int ix = ox + tap % 7 - 3, iy = oy + (tap / 7) % 7 - 3, iz = oz + tap / 49 - 3;
        for (short i = 0; i < 16; ++i) {
            half value = 0;
            if (channel + i < channels && ix >= 0 && ix < 64 && iy >= 0 && iy < 64 && iz >= 0 && iz < 16)
                value = half(input[((channel + i) * 16 + iz) * 4096 + iy * 64 + ix]);
            const short sx = 2 * (tid % 2) + i / 8, sy = (tid / 2) / 8;
            a_tile[64 * (8 * sx + sy) + 8 * (i % 8) + (tid / 2) % 8] = value;
        }
        for (short i = 0; i < 8; ++i) {
            const short sx = tid % 4, sy = (tid / 4) / 8;
            b_tile[64 * (4 * sx + sy) + 8 * ((tid / 4) % 8) + i] =
                weights[weight_row * reduction + base + 8 * (tid % 4) + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half * ap = a_tile + 4 * 64 * (sg % 2), * bp = b_tile + 2 * 64 * (sg / 2);
        for (short k = 0; k < 4; ++k) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; ++i) simdgroup_load(a[i], ap + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; ++i) simdgroup_load(b[i], bp + 64 * i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; ++i)
                simdgroup_multiply_accumulate(accum[i], b[i / 4], a[i % 4], accum[i]);
            ap += 8 * 64;
            bp += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * tile = (threadgroup float *)shared + 32 * (sg & 1) + 16 * (sg >> 1) * 64;
    for (short i = 0; i < 8; ++i)
        simdgroup_store(accum[i], tile + 8 * (i % 4) + 8 * 64 * (i / 4), 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 22; i += 128)
        output[row_base + i % 64 + (i / 64) * positions] = ((threadgroup float *)shared)[i] + bias[i / 64];
}
float3 grid_at(uint i, uint s) {
    return float3(float(i%s)*2.0f/float(s-1)-1.0f,
                  float((i/s)%s)*2.0f/float(s-1)-1.0f,
                  float(i/(s*s))*2.0f/15.0f-1.0f);
}
float sample3(device const float * x, uint c, uint w, uint h, uint d, float3 q) {
    float3 p=(q+1.0f)*float3(w,h,d)*0.5f-0.5f;
    if (!all(isfinite(p)) || any(p <= -1.0f) || any(p >= float3(w,h,d))) return 0;
    int3 lo=int3(floor(p));
    float3 f=p-float3(lo);
    float sum=0;
    for(uint corner=0;corner<8;++corner) {
        int3 off=int3(corner&1,(corner>>1)&1,(corner>>2)&1);
        int3 at=lo+off;
        if(any(at<0) || at.x>=int(w) || at.y>=int(h) || at.z>=int(d)) continue;
        float3 a=select(1.0f-f,f,bool3(off));
        sum+=x[((c*d+uint(at.z))*h+uint(at.y))*w+uint(at.x)]*a.x*a.y*a.z;
    }
    return sum;
}
kernel void compress_source(device const float * x [[buffer(0)]],
    device const float * weights [[buffer(1)]], device const float * bias [[buffer(2)]],
    device const float * scale [[buffer(3)]], device const float * shift [[buffer(4)]],
    device float * output [[buffer(5)]], constant Params & p [[buffer(6)]],
    uint id [[thread_position_in_grid]]) {
    uint vox=16*p.size*p.size;
    if(id>=4*vox) return;
    uint c=id/vox, v=id%vox, xx=v%p.size, yy=(v/p.size)%p.size, z=v/(p.size*p.size);
    uint factor=64/p.size;
    float total=0;
    for(uint dy=0;dy<factor;++dy) for(uint dx=0;dx<factor;++dx) {
        uint pos=(z*64+yy*factor+dy)*64+xx*factor+dx;
        float sum=bias[c];
        for(uint ci=0;ci<32;++ci) sum+=x[ci*65536+pos]*weights[c*32+ci];
        total+=max(sum*scale[c]+shift[c],0.0f);
    }
    output[id]=total/float(factor*factor);
}
kernel void source_heat(device const float * source [[buffer(0)]],
    device float * output [[buffer(1)]], constant Params & p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    uint vox=16*p.size*p.size;
    if(id>=21*vox) return;
    uint k=id/vox;
    float3 delta=grid_at(id%vox,p.size)-float3(source[k*3],source[k*3+1],source[k*3+2]);
    output[id]=exp(-50.0f*dot(delta,delta));
}
kernel void motion_input(device const float * compressed [[buffer(0)]],
    device const float * source [[buffer(1)]], device const float * driving [[buffer(2)]],
    device const float * heat [[buffer(3)]], device float * output [[buffer(4)]],
    constant Params & p [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    uint vox=16*p.size*p.size;
    if(id>=110*vox) return;
    uint c=id/vox, k=c/5, component=c%5, v=id%vox;
    float3 q=grid_at(v,p.size);
    if(component==0) {
        if(k==0) output[id]=0;
        else {
            uint point=(k-1)*3;
            float3 delta=q-float3(driving[point],driving[point+1],driving[point+2]);
            output[id]=exp(-50.0f*dot(delta,delta))-heat[(k-1)*vox+v];
        }
    } else {
        if(k) {
            uint point=(k-1)*3;
            q+=float3(source[point]-driving[point],source[point+1]-driving[point+1],
                      source[point+2]-driving[point+2]);
        }
        output[id]=sample3(compressed,component-1,p.size,p.size,16,q);
    }
}
kernel void deformation(device const float * logits [[buffer(0)]],
    device const float * source [[buffer(1)]], device const float * driving [[buffer(2)]],
    device packed_float3 * output [[buffer(3)]], constant Params & p [[buffer(4)]],
    uint v [[thread_position_in_grid]]) {
    uint vox=16*p.size*p.size;
    if(v>=vox) return;
    float largest=-INFINITY;
    for(uint k=0;k<22;++k) largest=max(largest,logits[k*vox+v]);
    float denominator=0;
    float3 sum=0, q=grid_at(v,p.size);
    for(uint k=0;k<22;++k) {
        float weight=exp(logits[k*vox+v]-largest);
        float3 at=q;
        if(k) {
            uint point=(k-1)*3;
            at+=float3(source[point]-driving[point],source[point+1]-driving[point+1],
                       source[point+2]-driving[point+2]);
        }
        sum+=weight*at;
        denominator+=weight;
    }
    output[v]=packed_float3(sum/denominator);
}
kernel void occlusion(device const float * x [[buffer(0)]], device const float * w [[buffer(1)]],
    device float * output [[buffer(2)]], constant Params & p [[buffer(3)]],
    constant float & bias [[buffer(4)]], uint pixel [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint yy=pixel/p.size, xx=pixel%p.size;
    float sum=0;
    for(uint i=tid;i<p.channels*49;i+=128) {
        uint c=i/49, k=i%49;
        int y=int(yy)+int(k/7)-3, z=int(xx)+int(k%7)-3;
        if(y>=0 && z>=0 && y<int(p.size) && z<int(p.size))
            sum+=x[(c*p.size+uint(y))*p.size+uint(z)]*w[i];
    }
    threadgroup float partial[4];
    sum=simd_sum(sum);
    if(lane==0) partial[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0) {
        float value=simd_sum(lane<4?partial[lane]:0.0f);
        if(lane==0) output[pixel]=1.0f/(1.0f+exp(-(value+bias)));
    }
}
kernel void sample_source(device const float * x [[buffer(0)]],
    device const packed_float3 * grid [[buffer(1)]], device float * output [[buffer(2)]],
    constant Params & p [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    if(id>=32*65536) return;
    uint c=id/65536, v=id%65536, z=v/4096, yy=(v/64)%64, xx=v%64;
    float2 q=(float2(xx,yy)+0.5f)*float(p.size)/64.0f-0.5f;
    int2 lo=int2(floor(q));
    float2 f=q-float2(lo);
    float3 at=0;
    for(uint dy=0;dy<2;++dy) for(uint dx=0;dx<2;++dx) {
        int2 pos=clamp(lo+int2(dx,dy),int2(0),int2(p.size-1));
        float weight=(dx?f.x:1-f.x)*(dy?f.y:1-f.y);
        at+=float3(grid[(z*p.size+uint(pos.y))*p.size+uint(pos.x)])*weight;
    }
    output[id]=sample3(x,c,64,64,16,at);
}
kernel void upsample_occlusion(device const float * x [[buffer(0)]],
    device float * output [[buffer(1)]], constant Params & p [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    if(id>=4096) return;
    float2 q=(float2(id%64,id/64)+0.5f)*float(p.size)/64.0f-0.5f;
    int2 lo=int2(floor(q));
    float2 f=q-float2(lo);
    float sum=0;
    for(uint dy=0;dy<2;++dy) for(uint dx=0;dx<2;++dx) {
        int2 at=clamp(lo+int2(dx,dy),int2(0),int2(p.size-1));
        sum+=x[uint(at.y)*p.size+uint(at.x)]*(dx?f.x:1-f.x)*(dy?f.y:1-f.y);
    }
    output[id]=sum;
}
