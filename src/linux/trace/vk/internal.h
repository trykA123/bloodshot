#pragma once
#include "../packet_layout.h"
#include "../maps.h"
#include "vk_abi.h"

// One queue, device and set of resident tables per rendering thread. No
// function pointer crosses a device boundary. All submissions are ordered.
#define BS_INSTANCE(F) \
  F(DestroyInstance) F(EnumeratePhysicalDevices) F(GetPhysicalDeviceProperties2) F(GetPhysicalDeviceFormatProperties) \
  F(GetPhysicalDeviceFeatures2) F(GetPhysicalDeviceQueueFamilyProperties) \
  F(GetPhysicalDeviceMemoryProperties) F(EnumerateDeviceExtensionProperties) F(CreateDevice) \
  F(GetDeviceProcAddr)
#define BS_DEVICE(F) \
  F(DestroyDevice) F(GetDeviceQueue) F(CreateBuffer) F(DestroyBuffer) \
  F(GetBufferMemoryRequirements) F(AllocateMemory) F(FreeMemory) F(BindBufferMemory) F(MapMemory) \
  F(UnmapMemory) F(GetBufferDeviceAddress) F(CreateAccelerationStructureKHR) \
  F(DestroyAccelerationStructureKHR) F(GetAccelerationStructureBuildSizesKHR) \
  F(GetAccelerationStructureDeviceAddressKHR) F(CmdBuildAccelerationStructuresKHR) \
  F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(ResetCommandBuffer) \
  F(BeginCommandBuffer) F(EndCommandBuffer) F(QueueSubmit) F(DeviceWaitIdle) F(CreateFence) \
  F(DestroyFence) F(WaitForFences) F(ResetFences) F(CmdPipelineBarrier) F(CmdCopyBuffer) \
  F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreateDescriptorPool) \
  F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) \
  F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateShaderModule) F(DestroyShaderModule) \
  F(CreateComputePipelines) F(DestroyPipeline) F(CreatePipelineCache) F(GetPipelineCacheData) \
  F(DestroyPipelineCache) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdPushConstants) \
  F(CmdDispatch) F(CreateImage) F(DestroyImage) F(GetImageMemoryRequirements) F(BindImageMemory) \
  F(CreateImageView) F(DestroyImageView) F(CreateSampler) F(DestroySampler) \
  F(CmdCopyBufferToImage)
typedef struct {
#define DECLARE(name) PFN_vk##name name;
  BS_INSTANCE(DECLARE)
  BS_DEVICE(DECLARE)
#undef DECLARE
} Api;

typedef struct { uint32_t x0,cols,origin,rows,first,end; } Tile;
static_assert(sizeof(Tile)==24);

enum : unsigned { Ring=8, Variants=8, BS_MAP_PLANES=16,
       MapsOn=1, GlossOn=2, GlassOn=4, CoatOn=8, SunOn=16, AlphaOn=32,
       FogOn=64, ClearShadow=128, Painted=256, HoldoutOn=512, DispersionOn=1024,
       TriOn=2048, SpecAaOn=4096, FuzzOn=8192, PomOn=16384, PrintOn=32768,
       CamMotionOn=65536, ScatterOn=131072, MistOn=262144,
       PrioOn=524288, AirOn=1048576, SkinOn=2097152, PaneOn=4194304, DetailOn=8388608,
       MatteOn=16777216, MediaOn=33554432, RockOn=67108864, FogAirExtOn=134217728,
       GroupsOn=268435456, StellarOn=536870912, FiberOn=1073741824,
       MovingOn=2147483648u, Specializations=32 };
typedef struct {
  VkBuffer handle;
  VkDeviceMemory memory;
  VkDeviceAddress address;
  size_t size;
  void *host;
} Buffer;
typedef struct {
  Buffer storage;
  VkAccelerationStructureKHR handle;
  VkDeviceAddress address;
} Accel;
typedef struct {
  Accel tree;
  Span span;
  uint32_t bvh_root;
} Bottom;
typedef struct {
  uint64_t owner,version;
  Buffer vertices,indices,vertexCopy,indexCopy,instances,scratch,aabb;
  Bottom *meshes;
  unsigned count;
  Accel unit_box,top;
} Geometry;
typedef struct {
  uint64_t owner,version,sky_stamp;
  int sky;
  unsigned offset;
  VkImage image;
  VkImageView view;
  VkDeviceMemory memory;
  VkSampler sampler;
  Buffer metadata,records,upload;
} Atlas;
typedef struct {
  unsigned bits;
  uint64_t tick;
  VkPipeline handle;
} Pipeline;
typedef struct {
  void *module;
  VkInstance instance;
  VkPhysicalDevice gpu;
  VkPhysicalDeviceProperties properties;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR limits;
  VkPhysicalDeviceMemoryProperties memory;
  VkDeviceSize maxAllocation;
  unsigned allocations;
  bool software;
  Api fn;
  VkDevice device;
  VkQueue queue;
  VkCommandPool pool;
  VkCommandBuffer commands[Ring],cmd;
  VkFence fences[Ring];
  bool inflight[Ring],unsafe_destroy;
  uint64_t submitted;
  VkDescriptorSetLayout bindings;
  VkDescriptorPool descriptors;
  VkDescriptorSet set;
  VkPipelineLayout layout;
  VkPipelineCache cache;
  VkShaderModule shader;
  Pipeline pipelines[Variants];
  uint64_t tick;
  Geometry geo;
  Atlas atlas;
  Buffer camera,draws,frame,lookup,tables,aux,pixels,read;
} Vulkan;

#define BS_CHECK(expr) do { const char *failure_=(expr); if (failure_) return failure_; } while (0)
#define BS_VK(expr) do { if ((expr)!=VK_SUCCESS) return "Vulkan failed: " #expr; } while (0)
#define BS_STORAGE VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
#define BS_INPUT VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
#define BS_ADDRESS VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
#define BS_BUILD VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
#define BS_COMPUTE VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
#define BS_TRANSFER VK_PIPELINE_STAGE_TRANSFER_BIT
#define BS_AS_READ VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
#define BS_AS_WRITE VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR

static inline uint64_t bs_vk_hash(const void *data,size_t size) {
  const unsigned char *p=data;
  uint64_t h=14695981039346656037ull;
  for (size_t j=0;j<size;j++) h=(h^p[j])*1099511628211ull;
  return h;
}
static inline bool bs_vk_same_v3(V a,V b) { return a.x==b.x && a.y==b.y && a.z==b.z; }
static inline bool bs_vk_static_regolith(const Object *o) {
  // Scene3D.regolith always writes close_origin.w == 1 even when open == close.
  return o->m.finish.w==BS_DRAW_REGOLITH && o->m.close_origin.w==1.f &&
         bs_vk_same_v3(o->open.b.x,o->close.b.x) && bs_vk_same_v3(o->open.b.y,o->close.b.y) &&
         bs_vk_same_v3(o->open.b.z,o->close.b.z) && bs_vk_same_v3(o->open.o,o->close.o);
}
static inline bool bs_vk_obj_moving(const Object *o) {
  return o->moves && !bs_vk_static_regolith(o);
}
static inline size_t bs_vk_align_pad(VkDeviceAddress addr,size_t align) {
  return (size_t)(((addr+(align-1u))&~(VkDeviceAddress)(align-1u))-addr);
}
static inline uint64_t bs_vk_mesh_bvh_words(const Mesh *m) {
  uint64_t u=m->tree.used;
  return 8ull*u+((u+1ull)/2ull)+(uint64_t)(m->span.length/3u);
}

#pragma GCC visibility push(hidden)
const char *bs_vk_device(Vulkan *v,bool force);
bool bs_vk_wait_idle(Vulkan *v);
bool bs_vk_close(Vulkan *v);
bool bs_vk_moving_pose_safe(const Object *o);
bool bs_vk_moving_mesh_safe(const World *w);
bool bs_vk_moving_proxy_box(const World *w,const Object *o,float bmin_out[3],float ext_out[3]);
const char *bs_vk_begin(Vulkan *v);
const char *bs_vk_submit(Vulkan *v);
void bs_vk_barrier(Vulkan *v,uint32_t src,uint32_t access,uint32_t dst,uint32_t need);
const char *bs_vk_allocate(Vulkan *v,VkMemoryRequirements req,bool host,bool address,VkDeviceMemory *mem);
const char *bs_vk_buffer(Vulkan *v,Buffer *b,size_t bytes,uint32_t usage,bool host);
void bs_vk_release(Vulkan *v,VkDeviceMemory memory);
void bs_vk_free(Vulkan *v,Buffer *b);
const char *bs_vk_geometry(Vulkan *v,const World *w,uint64_t owner,unsigned *built);
void bs_vk_free_geometry(Vulkan *v);
const char *bs_vk_atlas(Vulkan *v,const World *w,uint64_t owner);
void bs_vk_free_atlas(Vulkan *v);
const char *bs_vk_pipeline(Vulkan *v,unsigned bits,VkPipeline *p);
void bs_vk_free_pipeline(Vulkan *v);
void bs_vk_bind(Vulkan *v);
const char *bs_vk_cache(Vulkan *v,uint64_t hash);
void bs_vk_save(Vulkan *v,uint64_t hash);
#pragma GCC visibility pop
