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
  const float *verts;
  const uint32_t *idx;
  Span span;
  uint32_t node_off,leaf_off,end_nodes;
} RopeEmit;

// Shewchuk exact expansion addition (two-sum) over exact double products of
// float32 coordinates. Every product of two finite float32 values has <= 48
// significand bits and exponent in [-90, +77], so all 6 products are exact in
// IEEE-754 double and the expansion sum is zero iff exact rational area is 0.
static int grow_exp_d(double *e,int n,double b) {
  int j=0;
  for (int i=0;i<n;i++) {
    double a=e[i],s=b+a,bv=s-b,av=s-bv,err=(b-av)+(a-bv);
    if (err!=0.0) e[j++]=err;
    b=s;
  }
  if (b!=0.0) e[j++]=b;
  return j;
}

static bool cross2_zero_exact(double x0,double y0,double x1,double y1,double x2,double y2) {
  double terms[6]={x1*y2,-y1*x2,x2*y0,-y2*x0,x0*y1,-y0*x1};
  double exp[6];
  int n=0;
  for (int i=0;i<6;i++) n=grow_exp_d(exp,n,terms[i]);
  return n==0;
}

static bool tri_zero_area_exact(V v0,V v1,V v2) {
  if (!finite3(v0) || !finite3(v1) || !finite3(v2)) return true;
  return cross2_zero_exact(v0.x,v0.y,v1.x,v1.y,v2.x,v2.y) &&
         cross2_zero_exact(v0.y,v0.z,v1.y,v1.z,v2.y,v2.z) &&
         cross2_zero_exact(v0.z,v0.x,v1.z,v1.x,v2.z,v2.x);
}

static void emit_rope(RopeEmit *e,const Tree *tree,uint32_t i) {
  Node n=tree->nodes[i];
  uint32_t cur=e->node_off;
  e->node_off+=8u;
  uint32_t *dst=e->words+cur;
  memcpy(dst,n.x,12);
  memcpy(dst+4,n.y,12);
  if (n.count) {
    dst[3]=e->leaf_off;
    uint32_t cnt_pos=e->leaf_off++;
    uint32_t kept=0;
    for (uint32_t k=0;k<n.count;k++) {
      uint32_t tri=tree->order[n.start+k];
      const uint32_t *ix=e->idx+e->span.index+3ull*tri;
      V v0=load3(e->verts+8ull*(e->span.start+ix[0]));
      V v1=load3(e->verts+8ull*(e->span.start+ix[1]));
      V v2=load3(e->verts+8ull*(e->span.start+ix[2]));
      if (tri_zero_area_exact(v0,v1,v2)) continue;
      e->words[e->leaf_off++]=tri;
      kept++;
    }
    e->words[cnt_pos]=kept;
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
      RopeEmit re={.words=words,.verts=b->vertices,.idx=b->indices,.span=mesh->span,
                   .node_off=off,.leaf_off=nodes_end,.end_nodes=nodes_end};
      emit_rope(&re,&mesh->tree,0);
      g->meshes[i].bvh_root=off;
      off=re.leaf_off;
    }
    size_t copy_off=full_idx ? 0 : 4ull*b->ni;
    size_t copy_end=4ull*off;
    if (copy_end>copy_off) {
      VkBufferCopy copy={copy_off,copy_off,copy_end-copy_off};
      v->fn.CmdCopyBuffer(v->cmd,g->indexCopy.handle,g->indices.handle,1,&copy);
      uploaded=true;
    }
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

static inline bool no_subnormal_f32(float x) {
  float ax=fabsf(x);
  return isfinite(ax) && (ax==0.f || ax>=FLT_MIN);
}

static double det3_seg_d(const double x[3],const double y[3],const double z[3]) {
  return x[0]*(y[1]*z[2]-y[2]*z[1])+x[1]*(y[2]*z[0]-y[0]*z[2])+x[2]*(y[0]*z[1]-y[1]*z[0]);
}

// Bound every float32 intermediate in poseAt() across the entire continuous
// interval u in [0, 1]. Keeping column peaks C_k in [2^-20, 2^20], origin in
// [-2^24, 2^24], and dmin > 64*Eps32 * max(dmax, 8*C0*C1*C2) proves
// |det(M_norm(u))| > 64*Eps32 >> 1e-30 and dual column norms in [2^-22, 2^38]
// for every u in [0, 1], with zero FTZ, zero overflow, and zero zero-dual hits.
static bool segment_pose_safe(Pose p0,Pose p1) {
  static const double SafeCol=1048576.0,MinCol=1.0/1048576.0,SafeOrig=16777216.0,Eps32=1.1920929e-7;
  if (!finite3(p0.b.x) || !finite3(p0.b.y) || !finite3(p0.b.z) || !finite3(p0.o) ||
      !finite3(p1.b.x) || !finite3(p1.b.y) || !finite3(p1.b.z) || !finite3(p1.o))
    return false;
  double a[3][3],b[3][3],d[3][3],m[3][3],col_max[3]={0.0,0.0,0.0};
  const V c0[3]={p0.b.x,p0.b.y,p0.b.z},c1[3]={p1.b.x,p1.b.y,p1.b.z};
  for (int k=0;k<3;k++) {
    if (!no_subnormal_f32(p0.o[k]) || !no_subnormal_f32(p1.o[k])) return false;
    double o0=p0.o[k],o1=p1.o[k],od=o1-o0;
    if (!isfinite(od) || fabs(o0)>SafeOrig || fabs(o1)>SafeOrig || fabs(od)>2.0*SafeOrig) return false;
    for (int r=0;r<3;r++) {
      if (!no_subnormal_f32(c0[k][r]) || !no_subnormal_f32(c1[k][r])) return false;
      a[k][r]=c0[k][r]; b[k][r]=c1[k][r]; d[k][r]=b[k][r]-a[k][r];
      double mx=fabs(a[k][r])>fabs(b[k][r]) ? fabs(a[k][r]) : fabs(b[k][r]);
      if (!isfinite(d[k][r]) || mx>SafeCol) return false;
      m[k][r]=mx;
      if (mx>col_max[k]) col_max[k]=mx;
    }
    if (!(col_max[k]>=MinCol)) return false;
  }
  double kv[3]={m[1][1]*m[2][2]+m[1][2]*m[2][1],
                m[1][2]*m[2][0]+m[1][0]*m[2][2],
                m[1][0]*m[2][1]+m[1][1]*m[2][0]};
  double lv[3]={m[2][1]*m[0][2]+m[2][2]*m[0][1],
                m[2][2]*m[0][0]+m[2][0]*m[0][2],
                m[2][0]*m[0][1]+m[2][1]*m[0][0]};
  double nv[3]={m[0][1]*m[1][2]+m[0][2]*m[1][1],
                m[0][2]*m[1][0]+m[0][0]*m[1][2],
                m[0][0]*m[1][1]+m[0][1]*m[1][0]};
  double cmax=0.0;
  for (int r=0;r<3;r++) {
    if (kv[r]>cmax) cmax=kv[r];
    if (lv[r]>cmax) cmax=lv[r];
    if (nv[r]>cmax) cmax=nv[r];
  }
  double dmax=m[0][0]*kv[0]+m[0][1]*kv[1]+m[0][2]*kv[2];
  double col_prod=8.0*col_max[0]*col_max[1]*col_max[2];
  if (!isfinite(cmax) || !isfinite(dmax) || !isfinite(col_prod)) return false;
  double f=det3_seg_d(a[0],a[1],a[2]),end=det3_seg_d(b[0],b[1],b[2]);
  if (!isfinite(f) || !isfinite(end) || f*end<=0.0) return false;
  double dmin=fabs(f)<fabs(end) ? fabs(f) : fabs(end);
  double r3=det3_seg_d(d[0],d[1],d[2]);
  double p=det3_seg_d(d[0],a[1],a[2])+det3_seg_d(a[0],d[1],a[2])+det3_seg_d(a[0],a[1],d[2]);
  double q=det3_seg_d(a[0],d[1],d[2])+det3_seg_d(d[0],a[1],d[2])+det3_seg_d(d[0],d[1],a[2]);
  // Solve p'(u) = a_q*u^2 + b_q*u + c_q = 0 via the cancellation-free Citardauq
  // formula and always sample u = 0.5 directly with det3_seg_d on (1-u)*A + u*B.
  double a_q=3.0*r3,b_q=2.0*q,c_q=p;
  double roots[4];
  int nroots=0;
  roots[nroots++]=0.5;
  if (fabs(a_q)<=1.e-18*(fabs(b_q)+fabs(c_q))) {
    if (b_q!=0.0) roots[nroots++]=-c_q/b_q;
  } else {
    double disc=b_q*b_q-4.0*a_q*c_q;
    if (disc>=0.0) {
      double sq=sqrt(disc);
      double t=-0.5*(b_q+copysign(sq,b_q));
      if (t!=0.0) {
        roots[nroots++]=t/a_q;
        roots[nroots++]=c_q/t;
      } else {
        roots[nroots++]=0.0;
      }
    } else if (isfinite(disc)) {
      roots[nroots++]=-b_q/(2.0*a_q);
    }
  }
  for (int i=0;i<nroots;i++) {
    double u=roots[i];
    if (u>0.0 && u<1.0) {
      double w0=1.0-u,c[3][3];
      for (int k=0;k<3;k++)
        for (int r=0;r<3;r++) c[k][r]=w0*a[k][r]+u*b[k][r];
      double val=det3_seg_d(c[0],c[1],c[2]);
      if (!isfinite(val) || val*f<=0.0) return false;
      if (fabs(val)<dmin) dmin=fabs(val);
    }
  }
  double scale_bound=dmax>col_prod ? dmax : col_prod;
  double rel_floor=64.0*Eps32*scale_bound;
  double floor_det=rel_floor>1.e-24 ? rel_floor : 1.e-24;
  if (!(dmin>floor_det)) return false;
  double inv=1.0/dmin;
  return isfinite(inv) && isfinite(cmax*inv) && cmax*inv<=1.0e12;
}

static bool col_dot_safe(Axes b) {
  static const double SafeMax=1.0e37;
  const V c[3]={b.x,b.y,b.z};
  for (int k=0;k<3;k++) {
    double n2=(double)c[k].x*c[k].x+(double)c[k].y*c[k].y+(double)c[k].z*c[k].z;
    if (!isfinite(n2) || n2>SafeMax) return false;
  }
  return true;
}

bool bs_vk_moving_pose_safe(const Object *o) {
  if (!finite3(o->open.o) || !finite3(o->close.o) || !finite3(o->close.o-o->open.o)) return false;
  for (int k=0;k<3;k++) {
    if (!no_subnormal_f32(o->open.o[k]) || !no_subnormal_f32(o->close.o[k])) return false;
    if (!no_subnormal_f32(o->open.b.x[k]) || !no_subnormal_f32(o->open.b.y[k]) || !no_subnormal_f32(o->open.b.z[k]) ||
        !no_subnormal_f32(o->close.b.x[k]) || !no_subnormal_f32(o->close.b.y[k]) || !no_subnormal_f32(o->close.b.z[k]))
      return false;
  }
  if (o->m.finish.w==BS_DRAW_MIST)
    return finite3(o->dual.x) && finite3(o->dual.y) && finite3(o->dual.z);
  if (o->m.close_origin.w==BS_MOTION_SRT) {
    if (!srt_valid(o->open.b,o->close.b) || !col_dot_safe(o->open.b) || !col_dot_safe(o->close.b))
      return false;
    Pose prev=srt_pose_key(o->open,o->close,0.f);
    for (int k=1;k<BS_MOTION_SRT_KEYS;k++) {
      Pose cur=srt_pose_key(o->open,o->close,(float)k/(float)(BS_MOTION_SRT_KEYS-1));
      if (!segment_pose_safe(prev,cur)) return false;
      prev=cur;
    }
    return true;
  }
  if (!segment_pose_safe(o->open,o->close)) return false;
  if (o->m.close_origin.w==BS_MOTION_ROLLING) {
    double dx=(double)o->close.o.x-(double)o->open.o.x;
    double dz=(double)o->close.o.z-(double)o->open.o.z;
    double len2=dx*dx+dz*dz;
    if (!isfinite(len2) || len2>1.7e38 || !col_dot_safe(o->open.b)) return false;
  }
  return true;
}

bool bs_vk_moving_mesh_safe(const World *w) {
  // Keep every vertex coordinate, camera eye, and static pose in the safe
  // normal float32 envelope (no subnormals < FLT_MIN, |v|,|eye| <= 2^24,
  // |static_col| <= 2^20) so GPU input loads never suffer FTZ and WtVal
  // arithmetic stays exact across all exponent ranges.
  static const float SafeCoord=16777216.0f,SafeStatCol=1048576.0f;
  if (!no_subnormal_f32(w->c[BS_CAM_TAN_HALF_FOV])) return false;
  for (int k=0;k<3;k++) {
    if (!no_subnormal_f32(w->c[k]) || fabsf(w->c[k])>SafeCoord) return false;
    if (!no_subnormal_f32(w->c[BS_CAM_TARGET_X+k]) || fabsf(w->c[BS_CAM_TARGET_X+k])>SafeCoord) return false;
    if (w->c[BS_CAM_CLOSE_TAN_HALF_FOV]!=0.f &&
        (!no_subnormal_f32(w->c[BS_CAM_CLOSE_TAN_HALF_FOV]) ||
         !no_subnormal_f32(w->c[BS_CAM_CLOSE_EYE_X+k]) || fabsf(w->c[BS_CAM_CLOSE_EYE_X+k])>SafeCoord ||
         !no_subnormal_f32(w->c[BS_CAM_CLOSE_TARGET_X+k]) || fabsf(w->c[BS_CAM_CLOSE_TARGET_X+k])>SafeCoord))
      return false;
  }
  unsigned nmeshes=w->bank->ns/4u;
  bool *checked=calloc(nmeshes ? nmeshes : 1u,sizeof *checked);
  if (!checked) return false;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    if (!o->mask) continue;
    if (o->mesh>=nmeshes) { free(checked); return false; }
    if (!bs_vk_obj_moving(o)) {
      const V cols[3]={o->open.b.x,o->open.b.y,o->open.b.z};
      for (int k=0;k<3;k++) {
        if (!no_subnormal_f32(o->open.o[k]) || fabsf(o->open.o[k])>SafeCoord) { free(checked); return false; }
        for (int r=0;r<3;r++)
          if (!no_subnormal_f32(cols[k][r]) || fabsf(cols[k][r])>SafeStatCol) { free(checked); return false; }
      }
    }
    if (checked[o->mesh]) continue;
    checked[o->mesh]=true;
    Span sp=w->bank->meshes[o->mesh].span;
    uint32_t nv=sp.count&CountMask;
    for (uint32_t k=0;k<nv;k++) {
      V v=load3(w->bank->vertices+8ull*(sp.start+k));
      if (!no_subnormal_f32(v.x) || !no_subnormal_f32(v.y) || !no_subnormal_f32(v.z) ||
          fabsf(v.x)>SafeCoord || fabsf(v.y)>SafeCoord || fabsf(v.z)>SafeCoord) {
        free(checked);
        return false;
      }
    }
  }
  free(checked);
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
    shape->flags=VK_GEOMETRY_OPAQUE_BIT_KHR|VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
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
