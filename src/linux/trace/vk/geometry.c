// Local triangle indices and positions stay in mesh space. Changing a pose
// or a visibility set only changes the instance record in the next TLAS.
#include "internal.h"

static void destroy(Vulkan *v,Accel *a) {
  if (a->handle) v->fn.DestroyAccelerationStructureKHR(v->device,a->handle,NULL);
  bs_vk_free(v,&a->storage);
  *a=(Accel){0};
}

void bs_vk_free_geometry(Vulkan *v) {
  Geometry *g=&v->geo;
  destroy(v,&g->top);
  destroy(v,&g->unit_box);
  for (unsigned i=0;i<g->count;i++) destroy(v,&g->meshes[i].tree);
  free(g->meshes);
  bs_vk_free(v,&g->vertices);
  bs_vk_free(v,&g->indices);
  bs_vk_free(v,&g->vertexCopy);
  bs_vk_free(v,&g->indexCopy);
  bs_vk_free(v,&g->scratch);
  bs_vk_free(v,&g->instances);
  bs_vk_free(v,&g->aabb);
  *g=(Geometry){0};
}

static const char *upload(Vulkan *v,Buffer *src,Buffer *dst,const void *p,size_t first,size_t end) {
  BS_CHECK(bs_vk_buffer(v,src,end,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true));
  BS_CHECK(bs_vk_buffer(v,dst,end,BS_INPUT|BS_ADDRESS|BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
  memcpy((char *)src->host+first,(const char *)p+first,end-first);
  VkBufferCopy copy={first,first,end-first};
  v->fn.CmdCopyBuffer(v->cmd,src->handle,dst->handle,1,&copy);
  return NULL;
}

typedef struct {
  uint32_t *words;
  uint32_t node_off,leaf_off,end_nodes;
} RopeEmit;

static void emit_rope(RopeEmit *e,const Tree *tree,uint32_t i) {
  Node n=tree->nodes[i];
  uint32_t cur=e->node_off;
  e->node_off+=8u;
  uint32_t *dst=e->words+cur;
  memcpy(dst,n.x,12);
  memcpy(dst+4,n.y,12);
  if (n.count) {
    dst[3]=e->leaf_off;
    e->words[e->leaf_off++]=n.count;
    for (uint32_t k=0;k<n.count;k++)
      e->words[e->leaf_off++]=tree->order[n.start+k];
  } else {
    dst[3]=UINT32_MAX;
    emit_rope(e,tree,n.start);
    emit_rope(e,tree,n.start+1u);
  }
  dst[7]=e->node_off==e->end_nodes ? UINT32_MAX : e->node_off;
}

static const char *bank(Vulkan *v,const World *w,uint64_t owner) {
  Geometry *g=&v->geo;
  const Bank *b=w->bank;
  unsigned n=b->ns/4;
  if (g->owner!=owner) bs_vk_free_geometry(v);
  if (g->count!=n) {
    Bottom *meshes=calloc(n,sizeof *meshes);
    if (!meshes) return "Vulkan mesh table allocation failed";
    for (unsigned i=n;i<g->count;i++) destroy(v,&g->meshes[i].tree);
    if (g->count) memcpy(meshes,g->meshes,(g->count<n ? g->count : n)*sizeof *meshes);
    free(g->meshes);
    g->meshes=meshes;
    g->count=n;
    g->owner=owner;
  }
  bool bank_changed=g->version!=b->version;
  bool all=bank_changed && g->version<b->prefix;
  bool uploaded=false;
  if (bank_changed) {
    // A sampled suffix can change independently. On arbitrary edits compare
    // against our staging copies before replacing them, so a changed mesh
    // never evicts a different mesh whose geometry is still byte-identical.
    for (unsigned i=all ? 0 : n-1;i<n;i++) {
      Bottom *m=g->meshes+i;
      Span s=b->meshes[i].span;
      if (m->tree.handle && (!all || memcmp(&s,&m->span,sizeof s) ||
          memcmp((float *)g->vertexCopy.host+8ull*s.start,b->vertices+8ull*s.start,32ull*(s.count&CountMask)) ||
          memcmp((uint32_t *)g->indexCopy.host+s.index,b->indices+s.index,4ull*s.length)))
        destroy(v,&m->tree);
      m->span=s;
      m->bvh_root=0;
    }
    size_t first=all ? 0 : 32ull*g->meshes[n-1].span.start;
    BS_CHECK(upload(v,&g->vertexCopy,&g->vertices,b->vertices,first,4ull*b->packed_nv));
    uploaded=true;
    g->version=b->version;
  }
  bool *pack=calloc(n,sizeof *pack);
  if (!pack) return "Vulkan moving BVH mask allocation failed";
  bool need_pack=false;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (o->mask && bs_vk_obj_moving(o)) {
      pack[o->mesh]=true;
      if (!g->meshes[o->mesh].bvh_root) need_pack=true;
    }
  }
  const char *err=NULL;
  if (need_pack) {
    uint64_t bvh_words=0,active_words=0;
    for (unsigned i=0;i<n;i++) if (pack[i]) active_words+=bs_vk_mesh_bvh_words(b->meshes+i);
    size_t lim=v->properties.limits.maxStorageBufferRange;
    if (v->maxAllocation<lim) lim=v->maxAllocation;
    bvh_words=active_words;
    for (unsigned i=0;i<n;i++) {
      if (!all && !pack[i] && g->meshes[i].bvh_root) {
        uint64_t extra=bs_vk_mesh_bvh_words(b->meshes+i);
        if (extra<=UINT32_MAX && (uint64_t)b->ni+bvh_words+extra<UINT32_MAX &&
            4ull*((uint64_t)b->ni+bvh_words+extra)<=lim) {
          pack[i]=true;
          bvh_words+=extra;
        }
      }
    }
    uint64_t total=(uint64_t)b->ni+bvh_words;
    if (total>=UINT32_MAX || total>SIZE_MAX/4u) { free(pack); return "Vulkan moving BVH exceeds buffer range"; }
    bool full_idx=all || 4ull*total>g->indices.size || 4ull*total>g->indexCopy.size;
    if ((err=bs_vk_buffer(v,&g->indexCopy,4ull*total,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true)) ||
        (err=bs_vk_buffer(v,&g->indices,4ull*total,BS_INPUT|BS_ADDRESS|BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false))) {
      free(pack);
      return err;
    }
    uint32_t *words=g->indexCopy.host;
    if (full_idx) memcpy(words,b->indices,4ull*b->ni);
    uint32_t off=b->ni;
    for (unsigned i=0;i<n;i++) {
      if (!pack[i]) { g->meshes[i].bvh_root=0; continue; }
      const Mesh *mesh=b->meshes+i;
      uint32_t nodes_end=off+8u*mesh->tree.used;
      RopeEmit re={.words=words,.node_off=off,.leaf_off=nodes_end,.end_nodes=nodes_end};
      emit_rope(&re,&mesh->tree,0);
      g->meshes[i].bvh_root=off;
      off=re.leaf_off;
    }
    size_t copy_off=full_idx ? 0 : 4ull*b->ni;
    VkBufferCopy copy={copy_off,copy_off,4ull*total-copy_off};
    v->fn.CmdCopyBuffer(v->cmd,g->indexCopy.handle,g->indices.handle,1,&copy);
    uploaded=true;
  } else if (all) {
    err=upload(v,&g->indexCopy,&g->indices,b->indices,0,4ull*b->ni);
    if (err) { free(pack); return err; }
    uploaded=true;
  }
  free(pack);
  if (uploaded)
    bs_vk_barrier(v,BS_TRANSFER,VK_ACCESS_TRANSFER_WRITE_BIT,BS_BUILD|BS_COMPUTE,VK_ACCESS_SHADER_READ_BIT);
  return NULL;
}

static bool pose_arith_ok(Pose p) {
  if (!finite3(p.b.x) || !finite3(p.b.y) || !finite3(p.b.z) || !finite3(p.o)) return false;
  V k=cross(p.b.y,p.b.z),l=cross(p.b.z,p.b.x),m=cross(p.b.x,p.b.y);
  float det=dot(p.b.x,k);
  if (!finite3(k) || !finite3(l) || !finite3(m) || !isfinite(det) || fabsf(det)<=1.e-30f) return false;
  float inv=1.f/det;
  return isfinite(inv) && finite3(k*inv) && finite3(l*inv) && finite3(m*inv);
}

bool bs_vk_moving_pose_safe(const Object *o) {
  if (!finite3(o->open.o) || !finite3(o->close.o) || !finite3(o->close.o-o->open.o)) return false;
  if (o->m.finish.w==BS_DRAW_MIST)
    return finite3(o->dual.x) && finite3(o->dual.y) && finite3(o->dual.z);
  if (o->m.close_origin.w==BS_MOTION_SRT) {
    if (!srt_valid(o->open.b,o->close.b)) return false;
    Pose prev=srt_pose_key(o->open,o->close,0.f);
    if (!pose_arith_ok(prev)) return false;
    for (int k=1;k<BS_MOTION_SRT_KEYS;k++) {
      Pose cur=srt_pose_key(o->open,o->close,(float)k/(float)(BS_MOTION_SRT_KEYS-1));
      if (!pose_arith_ok(cur)) return false;
      if (!finite3(cur.b.x-prev.b.x) || !finite3(cur.b.y-prev.b.y) || !finite3(cur.b.z-prev.b.z))
        return false;
      if (!pose_arith_ok(interpolate(prev,cur,.5f))) return false;
      prev=cur;
    }
    return true;
  }
  if (!finite3(o->close.b.x-o->open.b.x) || !finite3(o->close.b.y-o->open.b.y) ||
      !finite3(o->close.b.z-o->open.b.z))
    return false;
  if (!pose_arith_ok(o->open) || !pose_arith_ok(o->close) ||
      !pose_arith_ok(interpolate(o->open,o->close,.5f)))
    return false;
  if (o->m.close_origin.w==BS_MOTION_ROLLING) {
    V d=o->close.o-o->open.o;
    if (!isfinite(d.x*d.x+d.z*d.z) || !isfinite(dot(o->open.b.x,o->open.b.x))) return false;
  }
  return true;
}

static bool box_transform_d(const double lmin[3],const double lmax[3],Pose p,
                            double out_min[3],double out_max[3]) {
  double c[3],h[3];
  for (int k=0;k<3;k++) {
    c[k]=.5*(lmin[k]+lmax[k]);
    h[k]=.5*(lmax[k]-lmin[k]);
  }
  for (int a=0;a<3;a++) {
    double wc=(double)p.o[a]+(double)p.b.x[a]*c[0]+(double)p.b.y[a]*c[1]+(double)p.b.z[a]*c[2];
    double r=fabs((double)p.b.x[a])*h[0]+fabs((double)p.b.y[a])*h[1]+fabs((double)p.b.z[a])*h[2];
    out_min[a]=wc-r;
    out_max[a]=wc+r;
    if (!isfinite(out_min[a]) || !isfinite(out_max[a]) || out_min[a]>out_max[a]) return false;
  }
  return true;
}

bool bs_vk_moving_proxy_box(const World *w,const Object *o,float bmin_out[3],float ext_out[3]) {
  if (o->mesh>=w->bank->ns/4u) return false;
  const Tree *tree=&w->bank->meshes[o->mesh].tree;
  if (!tree->used || !tree->nodes) return false;
  Node root=tree->nodes[0];
  double lmin[3],lmax[3];
  for (int k=0;k<3;k++) {
    lmin[k]=root.x[k]; lmax[k]=root.y[k];
    if (!isfinite(lmin[k]) || !isfinite(lmax[k]) || lmin[k]>lmax[k]) return false;
  }
  double dmin[3],dmax[3],kmin[3],kmax[3];
  if (o->m.close_origin.w==BS_MOTION_SRT) {
    if (!box_transform_d(lmin,lmax,srt_pose_key(o->open,o->close,0.f),dmin,dmax)) return false;
    for (int k=1;k<BS_MOTION_SRT_KEYS;k++) {
      Pose kp=srt_pose_key(o->open,o->close,(float)k/(float)(BS_MOTION_SRT_KEYS-1));
      if (!box_transform_d(lmin,lmax,kp,kmin,kmax)) return false;
      for (int a=0;a<3;a++) {
        if (kmin[a]<dmin[a]) dmin[a]=kmin[a];
        if (kmax[a]>dmax[a]) dmax[a]=kmax[a];
      }
    }
  } else {
    if (!box_transform_d(lmin,lmax,o->open,dmin,dmax)) return false;
    if (!box_transform_d(lmin,lmax,o->close,kmin,kmax)) return false;
    for (int a=0;a<3;a++) {
      if (kmin[a]<dmin[a]) dmin[a]=kmin[a];
      if (kmax[a]>dmax[a]) dmax[a]=kmax[a];
    }
  }
  for (int a=0;a<3;a++) {
    double mag=fabs(dmin[a])>fabs(dmax[a]) ? fabs(dmin[a]) : fabs(dmax[a]);
    double pad=mag*1.e-5;
    if (pad<1.e-6) pad=1.e-6;
    double lo=dmin[a]-pad,hi=dmax[a]+pad,ex=hi-lo;
    if (!isfinite(lo) || !isfinite(hi) || !isfinite(ex) || !(ex>0.0)) return false;
    float flo=(float)lo,fhi=(float)hi,fex=(float)ex;
    if (!isfinite(flo) || !isfinite(fhi) || !isfinite(fex) || !(fex>0.f)) return false;
    if ((double)flo>dmin[a]) flo=nextafterf(flo,-INFINITY);
    if ((double)flo+(double)fex<dmax[a]) {
      fex=(float)(dmax[a]-(double)flo);
      if ((double)flo+(double)fex<dmax[a]) fex=nextafterf(fex,INFINITY);
    }
    if (!isfinite(flo) || !isfinite(fex) || !(fex>0.f) || !isfinite(flo+fex)) return false;
    bmin_out[a]=flo;
    ext_out[a]=fex;
  }
  return true;
}

typedef struct {
  VkAccelerationStructureGeometryKHR shape;
  VkAccelerationStructureBuildGeometryInfoKHR info;
  VkAccelerationStructureBuildRangeInfoKHR range;
} Build;

static const char *plan(Vulkan *v,Accel *a,Build *b,Span *span,unsigned count,bool aabb,size_t addr_off,size_t *scratch) {
  Geometry *g=&v->geo;
  VkAccelerationStructureGeometryKHR *shape=&b->shape;
  shape->sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  if (span) {
    if (count>v->limits.maxPrimitiveCount) return "Vulkan mesh exceeds device primitive count";
    if ((g->vertices.address&3u) || (g->indices.address&3u))
      return "Vulkan unaligned geometry device address";
    shape->geometryType=VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    shape->flags=VK_GEOMETRY_OPAQUE_BIT_KHR;
    shape->geometry.triangles=(VkAccelerationStructureGeometryTrianglesDataKHR){
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
      .vertexFormat=VK_FORMAT_R32G32B32_SFLOAT,
      .vertexData.deviceAddress=g->vertices.address+32ull*span->start,
      .vertexStride=32,.maxVertex=(span->count&CountMask)-1,
      .indexType=VK_INDEX_TYPE_UINT32,.indexData.deviceAddress=g->indices.address+4ull*span->index};
  } else if (aabb) {
    shape->geometryType=VK_GEOMETRY_TYPE_AABBS_KHR;
    shape->flags=0;
    shape->geometry.aabbs=(VkAccelerationStructureGeometryAabbsDataKHR){
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
      .data.deviceAddress=g->aabb.address+addr_off,.stride=sizeof(VkAabbPositionsKHR)};
  } else {
    shape->geometryType=VK_GEOMETRY_TYPE_INSTANCES_KHR;
    shape->geometry.instances=(VkAccelerationStructureGeometryInstancesDataKHR){
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
      .data.deviceAddress=g->instances.address+addr_off};
  }
  b->info=(VkAccelerationStructureBuildGeometryInfoKHR){
    .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
    .type=(span || aabb) ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    .flags=VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
    .mode=VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,.geometryCount=1,.pGeometries=shape};
  b->range.primitiveCount=count;
  VkAccelerationStructureBuildSizesInfoKHR sizes={
    .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  v->fn.GetAccelerationStructureBuildSizesKHR(v->device,VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                             &b->info,&count,&sizes);
  if (sizes.buildScratchSize>*scratch) *scratch=sizes.buildScratchSize;
  if (a->storage.size<sizes.accelerationStructureSize) {
    destroy(v,a);
    BS_CHECK(bs_vk_buffer(v,&a->storage,sizes.accelerationStructureSize,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR|BS_ADDRESS,false));
    VkAccelerationStructureCreateInfoKHR create={
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,.type=b->info.type,
      .buffer=a->storage.handle,.size=a->storage.size};
    VkAccelerationStructureKHR handle=NULL;
    BS_VK(v->fn.CreateAccelerationStructureKHR(v->device,&create,NULL,&handle));
    a->handle=handle;
    VkAccelerationStructureDeviceAddressInfoKHR addr={
      .sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,.accelerationStructure=handle};
    a->address=v->fn.GetAccelerationStructureDeviceAddressKHR(v->device,&addr);
    if (!a->address) return "Vulkan missing acceleration structure address";
  }
  b->info.dstAccelerationStructure=a->handle;
  return NULL;
}

static const char *record(Vulkan *v,const World *w,Build *builds,unsigned *built) {
  Geometry *g=&v->geo;
  size_t inst_bytes=(size_t)w->count*sizeof(VkAccelerationStructureInstanceKHR)+16u;
  BS_CHECK(bs_vk_buffer(v,&g->instances,inst_bytes,BS_INPUT|BS_ADDRESS,true));
  size_t inst_off=bs_vk_align_pad(g->instances.address,16u);
  char *inst_dst=(char *)g->instances.host+inst_off;
  size_t scratch=0;
  unsigned count=0;
  for (unsigned i=0;i<w->count;i++) {
    const Object *o=w->objects+i;
    if (!o->mask) continue;
    if (bs_vk_obj_moving(o)) {
      if (!g->unit_box.handle) {
        static const VkAabbPositionsKHR unit={0.f,0.f,0.f,1.f,1.f,1.f};
        BS_CHECK(bs_vk_buffer(v,&g->aabb,sizeof unit+8u,BS_INPUT|BS_ADDRESS,true));
        size_t aabb_off=bs_vk_align_pad(g->aabb.address,8u);
        memcpy((char *)g->aabb.host+aabb_off,&unit,sizeof unit);
        BS_CHECK(plan(v,&g->unit_box,builds+*built,NULL,1,true,aabb_off,&scratch));
        (*built)++;
      }
      float bmin[3],ext[3];
      if (!bs_vk_moving_proxy_box(w,o,bmin,ext))
        return "Vulkan moving instance bounds exceed float32 range";
      VkAccelerationStructureInstanceKHR instance={
        .instanceCustomIndex=i,.mask=o->mask,.accelerationStructureReference=g->unit_box.address,
        .flags=VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR};
      instance.transform.matrix[0][0]=ext[0]; instance.transform.matrix[0][3]=bmin[0];
      instance.transform.matrix[1][1]=ext[1]; instance.transform.matrix[1][3]=bmin[1];
      instance.transform.matrix[2][2]=ext[2]; instance.transform.matrix[2][3]=bmin[2];
      memcpy(inst_dst+(size_t)count*sizeof instance,&instance,sizeof instance);
      count++;
      continue;
    }
    Bottom *m=&g->meshes[o->mesh];
    if (!m->tree.handle) {
      BS_CHECK(plan(v,&m->tree,builds+*built,&m->span,m->span.length/3,false,0,&scratch));
      (*built)++;
    }
    VkAccelerationStructureInstanceKHR instance={
      .instanceCustomIndex=i,.mask=o->mask,.accelerationStructureReference=m->tree.address,
      .flags=pt_alpha_binding(&o->m)!=0.f ? VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR : 0};
    for (unsigned k=0;k<3;k++) {
      float *row=instance.transform.matrix[k];
      row[0]=o->open.b.x[k]; row[1]=o->open.b.y[k]; row[2]=o->open.b.z[k]; row[3]=o->open.o[k];
    }
    memcpy(inst_dst+(size_t)count*sizeof instance,&instance,sizeof instance);
    count++;
  }
  BS_CHECK(plan(v,&g->top,builds+*built,NULL,count,false,inst_off,&scratch));
  // Reuse one aligned scratch range. Each barrier protects both scratch
  // reuse and the read of completed bottom levels by the top-level build.
  size_t align=v->limits.minAccelerationStructureScratchOffsetAlignment;
  BS_CHECK(bs_vk_buffer(v,&g->scratch,scratch+align,BS_STORAGE|BS_ADDRESS,false));
  unsigned triangles=0;
  for (unsigned i=0;i<=*built;i++) {
    // Break long cold builds between meshes. The scratch dependency also
    // applies across submissions to this queue.
    if (i && (i%32==0 || triangles>=262144)) {
      BS_CHECK(bs_vk_submit(v));
      BS_CHECK(bs_vk_begin(v));
      triangles=0;
    }
    Build *b=builds+i;
    const VkAccelerationStructureBuildRangeInfoKHR *range=&b->range;
    triangles+=range->primitiveCount;
    b->info.scratchData.deviceAddress=(g->scratch.address+align-1)&~(align-1);
    v->fn.CmdBuildAccelerationStructuresKHR(v->cmd,1,&b->info,&range);
    if (i<*built) bs_vk_barrier(v,BS_BUILD,BS_AS_READ|BS_AS_WRITE,BS_BUILD,BS_AS_READ|BS_AS_WRITE);
  }
  bs_vk_barrier(v,BS_BUILD,BS_AS_WRITE,BS_COMPUTE,BS_AS_READ);
  return NULL;
}

const char *bs_vk_geometry(Vulkan *v,const World *w,uint64_t owner,unsigned *built) {
  BS_CHECK(bank(v,w,owner));
  unsigned max=w->count<v->geo.count ? w->count : v->geo.count;
  Build *builds=calloc(max+2ull,sizeof *builds);
  if (!builds) return "Vulkan AS plan allocation failed";
  const char *error=record(v,w,builds,built);
  free(builds);
  return error;
}
