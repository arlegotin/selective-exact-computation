#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
// Synchronous IPC runner. Only this exact precompiled library is dispatched.
int main(int argc, const char** argv) { @autoreleasepool {
 id<MTLDevice> device=MTLCreateSystemDefaultDevice();
 if (!device) { fprintf(stderr,"Metal device unavailable\n"); return 2; }
 if (argc==2 && std::string(argv[1])=="--device") {
   printf("{\"name\":\"%s\",\"max_threads\":%lu,\"registry_id\":\"omitted\"}\n",
     device.name.UTF8String,(unsigned long)device.maxThreadsPerThreadgroup.width); return 0;
 }
 if (argc<5) return 3;
 NSError* error=nil;
 id<MTLLibrary> library=[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
 id<MTLFunction> fn=[library newFunctionWithName:[NSString stringWithUTF8String:argv[2]]];
 id<MTLComputePipelineState> pipeline=fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
 if (!pipeline) { fprintf(stderr,"pipeline: %s\n",error.description.UTF8String); return 4; }
 unsigned grid=unsigned(strtoul(argv[3],nullptr,10)), inputs=unsigned(strtoul(argv[4],nullptr,10));
 id<MTLCommandQueue> queue=[device newCommandQueue];
 id<MTLCommandBuffer> command=[queue commandBuffer];
 id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
 [encoder setComputePipelineState:pipeline];
 NSMutableArray<id<MTLBuffer>>* outputs=[NSMutableArray array];
 for (unsigned i=0;i<inputs;i++) {
   uint32_t size; if (fread(&size,4,1,stdin)!=1 || !size) return 5;
   id<MTLBuffer> b=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
   if (!b || fread(b.contents,1,size,stdin)!=size) return 6;
   [encoder setBuffer:b offset:0 atIndex:i];
 }
 for (int a=5;a<argc;a++) {
   size_t size=strtoull(argv[a],nullptr,10);
   id<MTLBuffer> b=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
   if (!b) return 7; [outputs addObject:b];
   [encoder setBuffer:b offset:0 atIndex:inputs+a-5];
 }
 [encoder dispatchThreads:MTLSizeMake(grid,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(grid,32u),1,1)];
 [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
 if (command.status!=MTLCommandBufferStatusCompleted) { fprintf(stderr,"command: %s\n",command.error.description.UTF8String); return 8; }
 for (id<MTLBuffer> b in outputs) if(fwrite(b.contents,1,b.length,stdout)!=b.length) return 9;
 fprintf(stderr,"{\"gpu_seconds\":%.12g,\"device\":\"%s\"}\n",command.GPUEndTime-command.GPUStartTime,device.name.UTF8String);
 return 0;
} }
