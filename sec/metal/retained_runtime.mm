#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
// Owned shared buffers and queue; all command buffers complete before return.
struct SecRuntime {
 id<MTLDevice> device;id<MTLCommandQueue> queue;id<MTLLibrary> library;
 NSMutableDictionary<NSString*,id<MTLComputePipelineState>>* pipelines;
 NSMutableArray<id<MTLBuffer>>* buffers;
 uint32_t rows,groups,rowsPerGroup;double gpuSeconds;
};
extern "C" void* sec_create(const char* path, const uint64_t* sizes, uint32_t count,
                           uint32_t rows, uint32_t groups, uint32_t rowsPerGroup) { @autoreleasepool {
    bool validMapping = rowsPerGroup == 1 || rowsPerGroup == 2 || rowsPerGroup == 4 || rowsPerGroup == 8;
    if ((count != 13 && count != 20) || !rows || !groups || !validMapping) return nullptr;
    SecRuntime* runtime = new SecRuntime();
    runtime->device = MTLCreateSystemDefaultDevice();
    runtime->rows = rows;
    runtime->groups = groups;
    runtime->rowsPerGroup = rowsPerGroup;
    runtime->queue = [runtime->device newCommandQueue];
    NSError* error = nil;
    NSURL* libraryURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    runtime->library = [runtime->device newLibraryWithURL:libraryURL error:&error];
    runtime->pipelines = [NSMutableDictionary dictionary];
    runtime->buffers = [NSMutableArray array];
    NSArray<NSString*>* names = @[@"dense_norms", @"dense_materialized", @"dense_scores",
        @"dense_fused", @"dense_local_filter", @"dense_global_max", @"dense_global_filter",
        @"selective_norms", @"selective_packed", @"selective_packed_shift", @"selective_refine"];
    for (NSString* name in names) {
        id<MTLFunction> function = [runtime->library newFunctionWithName:name];
        id<MTLComputePipelineState> pipeline = function ?
            [runtime->device newComputePipelineStateWithFunction:function error:&error] : nil;
        if (!pipeline || pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 256) {
            delete runtime;
            return nullptr;
        }
        runtime->pipelines[name] = pipeline;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!sizes[i] || sizes[i] > runtime->device.maxBufferLength) {
            delete runtime;
            return nullptr;
        }
        id<MTLBuffer> buffer = [runtime->device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
        if (!buffer) {
            delete runtime;
            return nullptr;
        }
        [runtime->buffers addObject:buffer];
    }
    return runtime;
}}
extern "C" void* sec_buffer(void* handle,uint32_t slot,uint64_t bytes){SecRuntime* r=(SecRuntime*)handle;if(!r||slot>=r->buffers.count||bytes>r->buffers[slot].length)return nullptr;return r->buffers[slot].contents;}
extern "C" uint64_t sec_allocated(void* handle){SecRuntime* r=(SecRuntime*)handle;uint64_t total=0;for(id<MTLBuffer> b in r->buffers)total+=b.allocatedSize;return total;}
static void encode(SecRuntime* r,id<MTLCommandBuffer> command,NSString* name,NSUInteger groups,NSUInteger width){
 id<MTLComputeCommandEncoder> e=[command computeCommandEncoder];[e setComputePipelineState:r->pipelines[name]];
 for(NSUInteger i=0;i<r->buffers.count;++i)[e setBuffer:r->buffers[i] offset:0 atIndex:i];
 [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];[e endEncoding];
}
extern "C" int sec_scan(void* handle,uint32_t fused){@autoreleasepool{SecRuntime* r=(SecRuntime*)handle;if(!r)return 1;
 id<MTLCommandBuffer> c=[r->queue commandBuffer];
 encode(r,c,@"dense_norms",(r->groups+255)/256,256);
 encode(r,c,fused?@"dense_fused":@"dense_materialized",(r->rows+r->rowsPerGroup-1)/r->rowsPerGroup,32*r->rowsPerGroup);
 if(!fused){encode(r,c,@"dense_scores",(r->rows+255)/256,256);encode(r,c,@"dense_local_filter",((r->rows+r->rowsPerGroup-1)/r->rowsPerGroup+255)/256,256);}
 encode(r,c,@"dense_global_max",1,256);encode(r,c,@"dense_global_filter",(r->rows+255)/256,256);
 [c commit];[c waitUntilCompleted];r->gpuSeconds=c.GPUEndTime-c.GPUStartTime;
 return c.status==MTLCommandBufferStatusCompleted?0:2;
}}
extern "C" double sec_gpu_seconds(void* handle){return ((SecRuntime*)handle)->gpuSeconds;}
extern "C" void sec_destroy(void* handle){delete (SecRuntime*)handle;}

// Read-only device identification: no queue, target buffers or pipelines.
extern "C" const char* sec_current_device_name(){
    static std::string name;
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    name=device ? device.name.UTF8String : "";
    return name.c_str();
}
extern "C" const char* sec_device_name(void* handle){return ((SecRuntime*)handle)->device.name.UTF8String;}

extern "C" int sec_selective(void* handle, uint32_t phase) { @autoreleasepool {
    SecRuntime* runtime = (SecRuntime*)handle;
    if (!runtime || runtime->buffers.count != 20 || phase > 1) return 1;
    const uint32_t* params = (const uint32_t*)runtime->buffers[0].contents;
    uint32_t selector = params[14];
    if (selector != 0 && !((selector == 5 && params[3] == 32) ||
                           (selector == 6 && params[3] == 64))) return 3;
    id<MTLCommandBuffer> command = [runtime->queue commandBuffer];
    if (phase == 0) encode(runtime, command, @"selective_norms", (runtime->groups + 255) / 256, 256);
    encode(runtime, command, phase == 0 ? (selector == 0 ? @"selective_packed" : @"selective_packed_shift") : @"selective_refine",
           (runtime->rows + runtime->rowsPerGroup - 1) / runtime->rowsPerGroup, 32 * runtime->rowsPerGroup);
    encode(runtime, command, @"dense_global_max", 1, 256);
    encode(runtime, command, @"dense_global_filter", (runtime->rows + 255) / 256, 256);
    [command commit];
    [command waitUntilCompleted];
    runtime->gpuSeconds = command.GPUEndTime - command.GPUStartTime;
    return command.status == MTLCommandBufferStatusCompleted ? 0 : 2;
}}
