#include "internal.h"
#include "denoise.h"
#include "../fuzz.h"
#include "../../../gpu/light_tree.h"
#include <stdio.h>
#include <stdatomic.h>
#ifdef _WIN32
#include "../../../win/compat.h"
#else
#include <pthread.h>
#endif

static bool mat_ext_unsupported(const BsMatExt *ext,bool visible) {
  // World-space triplanar_scale, specular_aa, dielectric_priority, matte_group, and diffuse_trans_color run on Vulkan.
  return ext && (ext->present_bits ||
                 (ext->weather_flags&~(uint32_t)BS_WEATHER_TRIPLANAR) ||
                 (visible && ext->medium_id) ||
                 ext->weave_warp || ext->weft_finish || ext->weft_anisotropy!=0.f ||
                 ext->sheer || ext->fiber_tt || ext->fiber_tint);
}
static bool world_has_mat_ext(const World *w,unsigned bits) {
  bool want_map=(bits&MapsOn) && (bits&(TriOn|SpecAaOn));
  bool want_prio=(bits&PrioOn)!=0u,want_matte=(bits&MatteOn)!=0u;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const BsMatExt *ext=o->m.finish.w==0.f ? o->ext : NULL;
    if (!ext) continue;
    if (ext->diffuse_trans_color!=0u) return true;
    if (want_prio && ext->dielectric_priority>0u) return true;
    if (want_matte && ext->matte_group>0u) return true;
    if (want_map && (((ext->weather_flags&BS_WEATHER_TRIPLANAR) && ext->triplanar_scale>0.f) ||
                     ext->specular_aa>0.f)) return true;
  }
  return false;
}
enum { FogAirExtWords=16 };
static bool has_fog_air_ext(const World *w) {
  return w->fog3.x>0.f || w->fog3.y>0.f || w->fog3.z>0.f || w->fog4.z>0.f ||
         w->air0.y>0.f || w->air0.z>0.f || w->air1.x>0.f || w->air1.y>0.f ||
         w->env_cam.w>0.f;
}
static unsigned max_samples(const World *w) {
  unsigned n=(unsigned)w->c[BS_CAM_SPP];
  if (w->stellar) {
    unsigned edge=(unsigned)w->c[BS_CAM_EDGE_BUDGET];
    if (edge>n) n=edge;
    if (w->orbit && n<64u) n=64u;
  }
  return n;
}
static size_t pixel_planes(const Exposure *e) {
  return (e->world->c[BS_CAM_DENOISE_PASSES]>0.f ? 2u : 1u)+
         ((e->media || e->matte) ? 1u : 0u)+(e->groups ? 1u : 0u);
}
static uint64_t moving_bvh_words(const World *w) {
  unsigned n=w->bank->ns/4;
  bool *seen=calloc(n,sizeof *seen);
  if (!seen) return UINT64_MAX;
  uint64_t words=0;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    if (o->mask && bs_vk_obj_moving(o) && !seen[o->mesh]) {
      seen[o->mesh]=true;
      words+=bs_vk_mesh_bvh_words(w->bank->meshes+o->mesh);
    }
  }
  free(seen);
  return words;
}

// Provable upper bound on traceRayOnce invocations per pixel sample for the
// hasMoving path (where traceRaySkipped executes exactly 1 traceRayOnce call),
// covering every loop in integrate.glsl, query.glsl, pane.glsl, light.glsl,
// subsurface.glsl, surface.glsl, and path.comp.
static uint64_t queries_per_sample(const World *w,unsigned depth,unsigned bits) {
  bool has_sources=w->light_count>0u || w->dome!=NULL;
  bool has_panes=(bits&PaneOn)!=0u && w->panes!=0u;
  bool has_diel=false,has_skin=false,uncapped_clear=(bits&(PaneOn|PrioOn))!=0u;
  uint64_t pane_dust=0;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    int kind=(int)m->finish.w;
    bool prio_diel=kind==BS_DRAW_INSTANCE && o->ext && o->ext->dielectric_priority>0u;
    if (kind==BS_DRAW_PANE || kind==BS_DRAW_OPTICAL_SHELL || prio_diel) uncapped_clear=true;
    if (m->medium.w>1.f || (prio_diel && m->medium.w==1.f && m->media.w==0.f)) {
      has_diel=true;
      if (m->medium.w>1.f) {
        bool thin_ts=kind==BS_DRAW_INSTANCE && (((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)!=0u) &&
                     m->media.w>0.f && m->lamp.w>0.f;
        if (!thin_ts) uncapped_clear=true;
      }
    }
    if (kind==BS_DRAW_PANE && m->lamp.x>0.f) pane_dust=w->light_count;
    if (m->close_z.w>0.f || peak(m->media.xyz)>0.f) has_skin=true;
  }
  uint64_t vis_steps=has_sources ? (!(bits&ClearShadow) ? 1u : (uncapped_clear ? 32u : 9u)) : 0u;
  uint64_t walk_d0=has_panes ? 32u*(3u+pane_dust*vis_steps) : 0u;
  uint64_t walk_dn=has_panes ? 32u : 0u;
  bool glass_active=(bits&GlassOn)!=0u && has_diel;
  uint64_t glint_d0=glass_active ? (1u+((has_panes && w->c[BS_CAM_SPLIT_GLASS]>0.f) ? walk_dn : 0u)) : 0u;
  uint64_t glint_dn=glass_active ? 1u : 0u;
  uint64_t fiber_q=(bits&FiberOn) ? (has_sources ? 2u : 1u) : 0u;
  uint64_t skin_q=((bits&SkinOn) && has_skin) ? 512u : 0u;
  uint64_t contact_q=w->contact_range>0.f ? 1u : 0u;
  uint64_t max_thin=glass_active ? 16u : 0u;
  uint64_t total=1u+walk_d0;
  if (depth>0u) {
    uint64_t ng_dn=vis_steps+fiber_q+skin_q;
    uint64_t step_dn=1u+walk_dn+(ng_dn>glint_dn ? ng_dn : glint_dn);
    uint64_t ng_d0=ng_dn+contact_q;
    uint64_t step_d0=1u+walk_d0+(ng_d0>glint_d0 ? ng_d0 : glint_d0);
    uint64_t term_dn=1u+walk_dn;
    // Branch 0 with a non-thin depth 0 step vs a thinCross++ depth 0 step.
    uint64_t thin_extra=max_thin*(1u+walk_dn)+(max_thin ? 3u*glint_dn : 0u);
    total=step_d0+(uint64_t)(depth-1u)*step_dn+thin_extra+term_dn;
    if (max_thin>0u) {
      uint64_t d0_thin=(1u+walk_d0+glint_d0)+(uint64_t)depth*step_dn+
                       (max_thin-1u)*(1u+walk_dn)+3u*glint_dn+term_dn;
      if (d0_thin>total) total=d0_thin;
    }
    // Thin-glass split at depth 0 requires depth >= 2, always increments thinCross
    // to 1 on branch 0 (leaving 15), and spawns branch 1 with depth-1 steps + 16 thinCross.
    if (glass_active && w->c[BS_CAM_SPLIT_GLASS]>0.f && depth>=2u) {
      uint64_t b0=(uint64_t)depth*step_dn+(max_thin-1u)*(1u+walk_dn)+3u*glint_dn+term_dn;
      uint64_t b1=(uint64_t)(depth-1u)*step_dn+max_thin*(1u+walk_dn)+3u*glint_dn+term_dn;
      uint64_t split_total=(1u+walk_d0+glint_d0)+b0+b1;
      if (split_total>total) total=split_total;
    }
  }
  unsigned cap=(unsigned)w->c[BS_CAM_OPAQUE_SPP];
  if ((bits&GlassOn) && cap>0u && cap<max_samples(w)) total+=w->pilots;
  return total;
}

static bool budget_fits(uint64_t queries,uint64_t tris,uint64_t ops,unsigned depth,
                        uint64_t min_tile,uint64_t *limit_out) {
  static const uint64_t MaxDispTris=134217728ull,MaxDispOps=268435456ull;
  if (tris>65536u || ops>131072u) return false;
  uint64_t limit=1048576ull/((uint64_t)depth+1u);
  if (tris) {
    if (queries>MaxDispTris/tris) return false;
    uint64_t by_tris=MaxDispTris/(queries*tris);
    if (by_tris<limit) limit=by_tris;
  }
  if (ops) {
    if (queries>MaxDispOps/ops) return false;
    uint64_t by_ops=MaxDispOps/(queries*ops);
    if (by_ops<limit) limit=by_ops;
  }
  if (limit<min_tile) return false;
  *limit_out=limit;
  return true;
}

// Bound worst-case moving-mesh Rope-BVH and shader-inspected static candidate
// work per single queue submission so overlapping draws cannot trigger a TDR.
// Moving draws are capped at 256 (deduplicated per query via a 256-bit mask).
// Small static scenes (<= 4096 tris) use exactStatic (charging all static tris);
// larger static scenes keep opaque static triangles on fixed-function hardware
// and charge 9x non-opaque (cutout or skip-group) static tris for retry passes.
static const char *moving_work_budget(const World *w,unsigned width,unsigned depth,unsigned bits,
                                      unsigned *paths_out,bool *exact_static_out) {
  unsigned nmeshes=w->bank->ns/4u;
  uint32_t *mesh_leaf=calloc(nmeshes ? nmeshes : 1u,sizeof *mesh_leaf);
  if (!mesh_leaf) return "Vulkan moving budget allocation failed";
  bool has_skip_light=false;
  for (unsigned j=0;j<w->count;j++) {
    const Material *m=&w->objects[j].m;
    if (m->finish.w>0.f && pt_lamp_ignore(m)) { has_skip_light=true; break; }
  }
  uint64_t draws=0,mov_tris=0,mov_ops=0,total_leaf=0,stat_all=0,stat_nonopaque=0;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    if (!o->mask) continue;
    if (o->mesh>=nmeshes) { free(mesh_leaf); return "Vulkan moving instance mesh out of range"; }
    const Mesh *m=w->bank->meshes+o->mesh;
    uint64_t tris=m->span.length/3u;
    if (!bs_vk_obj_moving(o)) {
      stat_all+=tris;
      if (has_skip_light || pt_alpha_binding(&o->m)!=0.f) stat_nonopaque+=tris;
      continue;
    }
    uint32_t leaf_max=mesh_leaf[o->mesh];
    if (!leaf_max && m->tree.used && m->tree.nodes) {
      for (unsigned k=0;k<m->tree.used;k++)
        if (m->tree.nodes[k].count>leaf_max) leaf_max=m->tree.nodes[k].count;
      mesh_leaf[o->mesh]=leaf_max ? leaf_max : 1u;
    }
    draws++;
    mov_tris+=tris;
    mov_ops+=(uint64_t)m->tree.used+tris;
    total_leaf+=leaf_max;
    if (draws>256u || total_leaf>4096u || mov_tris>65536u || mov_ops>131072u) {
      free(mesh_leaf);
      return "Vulkan moving instance complexity exceeds dispatch budget";
    }
  }
  free(mesh_leaf);
  uint64_t queries=queries_per_sample(w,depth,bits);
  uint64_t min_tile=width<64u ? (uint64_t)width : 64ull;
  uint64_t limit=0;
  bool exact_static=false;
  if (stat_all<=4096u &&
      budget_fits(queries,mov_tris+stat_all,mov_ops+stat_all,depth,min_tile,&limit)) {
    exact_static=true;
  } else {
    uint64_t stat_charge=stat_nonopaque<=UINT64_MAX/9u ? 9u*stat_nonopaque : UINT64_MAX;
    if (stat_charge>65536u ||
        !budget_fits(queries,mov_tris+stat_charge,mov_ops+stat_charge,depth,min_tile,&limit))
      return "Vulkan moving instance complexity exceeds dispatch budget";
  }
  if (paths_out) *paths_out=(unsigned)limit;
  if (exact_static_out) *exact_static_out=exact_static;
  return NULL;
}

// Reject before looking up a device or touching the exposure. Every extra
// shader path must opt in here, including new negative draw tags.
static const char *vk_supports(const Exposure *e,unsigned *bits) {
  const World *w=e->world;
  const float *c=w->c;
  if (e->width>65535*8) return "Vulkan dispatch width exceeded";
  if (e->budget || c[BS_CAM_HISTORY_COUNT]) return "Vulkan does not support temporal history";
  if (w->spheres) return "Vulkan does not support SphereCloud3D";
  if (w->mediums) return "Vulkan does not support Medium3D";
  if (w->bank->grooms) return "Vulkan does not support grooms";
  if (w->bank->deform) return "Vulkan does not support motion blur";
  if (c[BS_CAM_DI_CANDIDATES]) return "Vulkan does not support reservoir reuse";
  if (c[BS_CAM_PROBE_ITERS]) return "Vulkan does not support probe grids";
  if (c[BS_CAM_PHOTONS]) return "Vulkan does not support photon caustics";
  if (w->fire) return "Vulkan does not support plumes";
  unsigned key=0;
  if (w->stellar) key|=StellarOn;
  if (e->matte) key|=MatteOn;
  if (e->media) key|=MediaOn;
  if (e->groups) key|=GroupsOn;
  if (c[BS_CAM_AIR_SIGMA_A] || c[BS_CAM_AIR_SIGMA_S]) key|=AirOn;
  if (w->fog0.x) key|=FogOn;
  if (has_fog_air_ext(w)) key|=FogAirExtOn;
  if (w->mists) key|=MistOn;
  if (c[BS_CAM_CLOSE_TAN_HALF_FOV]) key|=CamMotionOn;
  if (w->glass) key|=GlassOn;
  if (w->holdout) key|=HoldoutOn;
  if (w->dispersion) key|=DispersionOn;
  if (w->panes || pt_clear_shadow(w)) key|=ClearShadow;
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    const Material *m=&o->m;
    if (mat_ext_unsupported(o->ext,o->mask!=0u)) return "Vulkan does not support MatExt";
    if (o->canopy) return "Vulkan does not support moving instances";
    float mode=m->close_origin.w;
    if (mode!=0.f && mode!=1.f && mode!=2.f && mode!=3.f)
      return "Vulkan unsupported motion mode";
    if (bs_vk_obj_moving(o)) {
      int kind=(int)m->finish.w;
      if (kind==BS_DRAW_INSTANCE) {
        // BS_MOTION_AFFINE (1), BS_MOTION_ROLLING (2), BS_MOTION_SRT (3)
      } else if (kind==BS_DRAW_OPTICAL_SHELL || kind==BS_DRAW_BOUNCE_CARD ||
                 kind==BS_DRAW_TERRAIN || kind==BS_DRAW_REGOLITH) {
        if (mode==BS_MOTION_ROLLING) return "Vulkan unsupported motion mode";
      } else if (kind==BS_DRAW_MIST) {
        if (mode!=BS_MOTION_AFFINE ||
            !bs_vk_same_v3(o->open.b.x,o->close.b.x) ||
            !bs_vk_same_v3(o->open.b.y,o->close.b.y) ||
            !bs_vk_same_v3(o->open.b.z,o->close.b.z))
          return "Vulkan unsupported motion mode";
      } else {
        return "Vulkan does not support moving instances";
      }
      if (!bs_vk_moving_pose_safe(o))
        return "Vulkan moving instance bounds exceed float32 range";
      if (o->mask) {
        float bmin[3],ext[3];
        if (!bs_vk_moving_proxy_box(w,o,bmin,ext))
          return "Vulkan moving instance bounds exceed float32 range";
      }
      key|=MovingOn;
    }
    switch ((int)m->finish.w) {
      case BS_DRAW_FOG: case BS_DRAW_MIST: case BS_DRAW_CONTACT_SHADOWS: continue;
      case BS_DRAW_DIRECTIONAL: key|=SunOn; continue;
      case BS_DRAW_SOFTBOX: case BS_DRAW_STUDIO_LIGHT: case BS_DRAW_SILK: case BS_DRAW_DIFFUSER: case BS_DRAW_STAR: continue;
      case BS_DRAW_SPOT: case BS_DRAW_POINT_LIGHT:
        if (m->lamp.y) key|=MapsOn;
        continue;
      case BS_DRAW_PANE: key|=PaneOn; if (m->maps.z) key|=MapsOn; if (pt_alpha_binding(m)!=0.f) key|=MapsOn|AlphaOn; continue;
      case BS_DRAW_OPTICAL_SHELL: key|=PaneOn|GlassOn; break;
      case BS_DRAW_TERRAIN: key|=RockOn; break;
      case BS_DRAW_REGOLITH: key|=RockOn; if (m->lamp.y) key|=MapsOn; break;
      case BS_DRAW_BOUNCE_CARD: case BS_DRAW_INSTANCE: break;
      default: return "Vulkan does not support this Scene3D draw kind";
    }
    if (m->cone.w==6 && !m->finish.w) key|=FiberOn;
    if (m->close_z.w || peak(m->media.xyz)>0) key|=SkinOn;
    if (m->finish.y || m->detail.w || m->x.w || m->z.w || m->y.w) key|=DetailOn;
    if (!m->finish.w && m->fuzz.w>0.f) key|=FuzzOn;
    if (!m->finish.w && m->aux_maps.z>0.f && m->aux_maps.w>0.f) key|=PomOn;
    if ((!m->finish.w || pt_is_holdout(m)) && m->lamp.x>0.f) key|=PrintOn;
    bool alpha=pt_alpha_binding(m)!=0.f;
    bool prio_diel=!m->finish.w && o->ext && o->ext->dielectric_priority>0u &&
                   m->medium.w==1.f && m->media.w==0.f;
    if ((m->medium.w>1 || prio_diel) && (peak(m->scatter.xyz)>0 || (!alpha && m->optic.w>0))) key|=ScatterOn;
    if (w->bank->meshes[o->mesh].span.count&PaintBit) key|=Painted|GlossOn;
    if (alpha) key|=MapsOn|AlphaOn;
    if (m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z ||
        m->scatter.w || (!m->finish.w && (m->aux_maps.x || m->aux_maps.y)) || m->y.w) key|=MapsOn;
    if (!m->finish.w && o->ext) {
      if ((o->ext->weather_flags&BS_WEATHER_TRIPLANAR) && o->ext->triplanar_scale>0.f) key|=TriOn;
      if (o->ext->specular_aa>0.f) key|=SpecAaOn;
      if (o->ext->dielectric_priority>0u) { key|=PrioOn; if (prio_diel) key|=GlassOn; }
    }
    if (m->finish.x) key|=CoatOn;
    if (m->film.w!=1 || m->emit.w || m->finish.x || m->base.w>0 || m->pbr.x || m->pbr.z) key|=GlossOn;
  }
  if (!(key&MapsOn)) key&=~(TriOn|SpecAaOn|PomOn);
  // The transport comparison mode asks for a single unspecialized path.
  // Keep shadow behavior, fog, and dispersion tied to the scene (DispersionOn
  // disables autoClearShadow), even on this variant.
  // Keep MatteOn/MediaOn/GroupsOn, FogAirExtOn, StellarOn, and FiberOn tied to
  // the exposure/scene (optional AOV planes, 16-word Fog/Air3D/env prefix, and
  // stellar meter / limb budget).
  if (e->control&Generic) key|=MapsOn|GlossOn|GlassOn|CoatOn|SunOn|AlphaOn|Painted|HoldoutOn|TriOn|SpecAaOn|FuzzOn|PomOn|PrintOn|CamMotionOn|ScatterOn|MistOn|PrioOn|AirOn|SkinOn|PaneOn|DetailOn|RockOn;
  if (key&MovingOn)
    BS_CHECK(moving_work_budget(w,e->width,(unsigned)c[BS_CAM_BOUNCES],key,NULL,NULL));
  *bits=key;
  return NULL;
}

// Check descriptor ranges before compiling, uploading or submitting. Large
// exposures can fall back without evicting the cached device and BLASes.
static const char *capacity(const Vulkan *v,const Exposure *e,unsigned bits) {
  const World *w=e->world;
  if (w->count>v->limits.maxInstanceCount || w->count>0x1000000u)
    return "Vulkan scene exceeds instance limit";
  size_t limit=v->properties.limits.maxStorageBufferRange;
  if (v->maxAllocation<limit) limit=v->maxAllocation;
  size_t planes=pixel_planes(e);
  if ((uint64_t)e->width*e->height>limit/(planes*sizeof(Pixel))) return "Vulkan frame exceeds storage buffer range";
  if (w->count>limit/sizeof(DrawPacket) || w->bank->ni>limit/4 || w->bank->packed_nv>limit/4)
    return "Vulkan scene exceeds storage buffer range";
  if (bits&MovingOn) {
    uint64_t bvh=moving_bvh_words(w);
    if (bvh==UINT64_MAX || bvh>limit/4 || (uint64_t)w->bank->ni+bvh>limit/4 || (uint64_t)w->bank->ni+bvh>=UINT32_MAX)
      return "Vulkan scene exceeds storage buffer range";
    BS_CHECK(moving_work_budget(w,e->width,(unsigned)w->c[BS_CAM_BOUNCES],bits,NULL,NULL));
  }
  size_t sky=w->dome ? (size_t)w->dome->width*w->dome->height : 0;
  if (BS_MAP_PLANES*2*w->maps->used+sky+1>limit/sizeof(V4))
    return "Vulkan lighting table exceeds storage buffer range";
  size_t lt=0;
  if (w->light_tree) {
    const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)w->light_tree;
    lt=bs_light_tree_buffer_size(hdr->finite_count,hdr->light_count,hdr->distant_count,NULL,NULL);
  }
  size_t tail=lt ? lt : 16;
  bool has_fa=(bits&FogAirExtOn)!=0u;
  size_t fa_bytes=has_fa ? (size_t)FogAirExtWords*4u : 0u;
  bool has_ext=world_has_mat_ext(w,bits) || has_fa;
  size_t ext_bytes=has_ext ? (size_t)w->count*16u : 0;
  bool has_mov=(bits&MovingOn)!=0u;
  size_t mov_bytes=has_mov ? (((size_t)w->count*8u+15u)&~(size_t)15u) : 0u;
  if (limit<sizeof(Batch) || tail>limit-sizeof(Batch) ||
      fa_bytes>limit-sizeof(Batch)-tail ||
      ext_bytes>limit-sizeof(Batch)-tail-fa_bytes ||
      mov_bytes>limit-sizeof(Batch)-tail-fa_bytes-ext_bytes ||
      (has_ext && (tail+fa_bytes)/4>UINT32_MAX) ||
      (has_mov && (tail+fa_bytes+ext_bytes)/4>UINT32_MAX))
    return "Vulkan light tree exceeds storage buffer range";
  return NULL;
}

static const char *frame(Vulkan *v,const Exposure *e,size_t count,size_t read_bytes,unsigned bits,bool exact_static) {
  const World *w=e->world;
  if (!v->tables.handle) {
    // Matches std430 Tables { uint net[65536]; vec2 energy[39200]; float fuzz[3072]; }.
    static_assert(sizeof pt_sobol==65536u*sizeof(uint32_t));
    static_assert(sizeof(V2)==8u);
    static_assert(sizeof k_fuzz_ltc==3072u*sizeof(float));
    size_t n;
    const void *energy=pt_energy(&n);
    if (n!=39200u*sizeof(V2)) return "Vulkan energy LUT size mismatch";
    size_t bytes=sizeof pt_sobol+n+sizeof k_fuzz_ltc;
    BS_CHECK(bs_vk_buffer(v,&v->lookup,bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true));
    memcpy(v->lookup.host,pt_sobol,sizeof pt_sobol);
    memcpy((char *)v->lookup.host+sizeof pt_sobol,energy,n);
    memcpy((char *)v->lookup.host+sizeof pt_sobol+n,k_fuzz_ltc,sizeof k_fuzz_ltc);
    BS_CHECK(bs_vk_buffer(v,&v->tables,bytes,BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
    VkBufferCopy copy={0,0,bytes};
    v->fn.CmdCopyBuffer(v->cmd,v->lookup.handle,v->tables.handle,1,&copy);
    bs_vk_barrier(v,BS_TRANSFER,VK_ACCESS_TRANSFER_WRITE_BIT,BS_COMPUTE,VK_ACCESS_SHADER_READ_BIT);
  }
  size_t lt=0;
  if (w->light_tree) {
    const BsLightTreeHeader *hdr=(const BsLightTreeHeader *)w->light_tree;
    lt=bs_light_tree_buffer_size(hdr->finite_count,hdr->light_count,hdr->distant_count,NULL,NULL);
  }
  // Keep cam.tree[] non-empty for std430 runtime-array binding and keep
  // DrawPacket staging 16-byte aligned (bs_light_tree_buffer_size is 64B-aligned).
  // When active, store the 16 extended Fog/Air3D/env floats (fog3, fog4.xy, air0,
  // air1.xy, fog4.z, env_cam.xyz) immediately before ext_base, then per-draw (triplanar_scale,
  // specular_aa, prio|(matte_group<<8), diffuse_trans_color) quads so
  // ext_base != 0 always implies w->count valid quads with no extra binding.
  size_t tail=lt ? lt : 16;
  bool has_fa=(bits&FogAirExtOn)!=0u;
  size_t fa_bytes=has_fa ? (size_t)FogAirExtWords*4u : 0u;
  bool has_ext=world_has_mat_ext(w,bits) || has_fa;
  size_t ext_bytes=has_ext ? (size_t)w->count*16u : 0;
  bool has_mov=(bits&MovingOn)!=0u;
  size_t mov_bytes=has_mov ? (((size_t)w->count*8u+15u)&~(size_t)15u) : 0u;
  size_t cam_bytes=sizeof(Batch)+tail+fa_bytes+ext_bytes+mov_bytes;
  Batch b={.width=e->width,.height=e->height,.top=has_mov ? (uint32_t)((tail+fa_bytes+ext_bytes)/4) : 0u,
    .mode=e->control|(e->guide ? 0x80000000u : 0u)|(exact_static ? 0x40000000u : 0u),.count=max_samples(w),
    .stellar=w->stellar ? 1u : 0u,.orbit=w->orbit ? (uint32_t)(w->orbit-w->objects) : UINT32_MAX,
    .draws=w->count,.lights=w->light_count,.sky=v->atlas.offset,.light_tree=lt ? 1u : 0u,.env_p=w->env_p,
    .sw=w->dome ? w->dome->width : 1,.sh=w->dome ? w->dome->height : 1,
    .backdrop=e->backdrop ? 0 : UINT32_MAX,.panes=w->panes ? 1u : 0u,.map_pitch=w->map_pitch,.pilots=w->pilots,.mists=w->mists,
    .contact_range=w->contact_range,.contact_loss=w->contact_loss,
    .fog_sun_inscatter=w->fog_sun_inscatter,.fog_anisotropy=w->fog_anisotropy,
    .ext_base=has_ext ? (uint32_t)((tail+fa_bytes)/4) : 0u,
    .fog0=w->fog0,.fog1=w->fog1};
  memcpy(b.camera,w->c,sizeof b.camera);
  size_t bytes=w->count*sizeof(DrawPacket);
  BS_CHECK(bs_vk_buffer(v,&v->frame,cam_bytes+bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true));
  BS_CHECK(bs_vk_buffer(v,&v->camera,cam_bytes,BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
  BS_CHECK(bs_vk_buffer(v,&v->draws,bytes,BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false));
  memcpy(v->frame.host,&b,sizeof b);
  if (lt) memcpy((char *)v->frame.host+sizeof b,w->light_tree,lt);
  else memset((char *)v->frame.host+sizeof b,0,16);
  if (has_fa) {
    const float fa[FogAirExtWords]={w->fog3.x,w->fog3.y,w->fog3.z,w->fog3.w,w->fog4.x,w->fog4.y,
                                    w->air0.x,w->air0.y,w->air0.z,w->air0.w,w->air1.x,w->air1.y,
                                    w->fog4.z,w->env_cam.x,w->env_cam.y,w->env_cam.z};
    memcpy((char *)v->frame.host+sizeof b+tail,fa,sizeof fa);
  }
  if (has_ext) {
    char *dst=(char *)v->frame.host+sizeof b+tail+fa_bytes;
    for (unsigned j=0;j<w->count;j++) {
      const Object *o=w->objects+j;
      const BsMatExt *ext=o->m.finish.w==0.f ? o->ext : NULL;
      float tri=(ext && (ext->weather_flags&BS_WEATHER_TRIPLANAR)) ? ext->triplanar_scale : 0.f;
      float aa=ext ? ext->specular_aa : 0.f;
      uint32_t prio=ext ? ((ext->dielectric_priority&0xffu)|((ext->matte_group&3u)<<8u)) : 0u;
      uint32_t dtc=ext ? ext->diffuse_trans_color : 0u;
      char *slot=dst+(size_t)j*16u;
      memcpy(slot,&tri,4);
      memcpy(slot+4,&aa,4);
      memcpy(slot+8,&prio,4);
      memcpy(slot+12,&dtc,4);
    }
  }
  if (has_mov) {
    uint32_t *dst=(uint32_t *)((char *)v->frame.host+sizeof b+tail+fa_bytes+ext_bytes);
    memset(dst,0xff,mov_bytes);
    uint32_t slot=0;
    for (unsigned j=0;j<w->count;j++) {
      const Object *o=w->objects+j;
      if (o->mask && bs_vk_obj_moving(o)) {
        dst[2u*j]=v->geo.meshes[o->mesh].bvh_root;
        dst[2u*j+1u]=slot++;
      }
    }
  }
  DrawPacket *objects=(DrawPacket *)((char *)v->frame.host+cam_bytes);
  for (unsigned j=0;j<w->count;j++) {
    const Object *o=w->objects+j;
    Span s=w->bank->meshes[o->mesh].span;
    // Store the local index and vertex bases plus the raw
    // span flags in mask: traversal already uses the mask from the TLAS.
    DrawPacket d={.m=o->m,.mesh=s.index,.mask=s.count,.span=s.start,
                  .light=j<w->light_count || j>=w->count-w->mists ? w->lights[j] : 0};
    if (bs_vk_static_regolith(o)) d.m.close_origin.w=0.f;
    d.nx.xyz=o->dual.x; d.nx.w=o->area;
    d.ny.xyz=o->dual.y; d.ny.w=o->pmf;
    d.nz.xyz=o->dual.z; d.nz.w=o->cdf;
    objects[j]=d;
  }
  VkBufferCopy cam={0,0,cam_bytes},draws={cam_bytes,0,bytes};
  v->fn.CmdCopyBuffer(v->cmd,v->frame.handle,v->camera.handle,1,&cam);
  v->fn.CmdCopyBuffer(v->cmd,v->frame.handle,v->draws.handle,1,&draws);
  bs_vk_barrier(v,BS_TRANSFER,VK_ACCESS_TRANSFER_WRITE_BIT,BS_COMPUTE,VK_ACCESS_SHADER_READ_BIT);
  BS_CHECK(bs_vk_buffer(v,&v->aux,(e->backdrop ? count : 1)*sizeof(V4),BS_STORAGE,true));
  if (e->backdrop) memcpy(v->aux.host,e->backdrop,count*sizeof(V4));
  // Keep Pixel at 96 bytes: optional glossy lobe, eye-media/matte, and light-group planes.
  size_t planes=pixel_planes(e);
  BS_CHECK(bs_vk_buffer(v,&v->pixels,count*planes*sizeof(Pixel),BS_STORAGE|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,false));
  BS_CHECK(bs_vk_buffer(v,&v->read,read_bytes,VK_BUFFER_USAGE_TRANSFER_DST_BIT,true));
  bs_vk_bind(v);
  return NULL;
}

static const char *expose(Vulkan *v,VkDenoise *dn,Exposure *e,uint64_t owner,unsigned bits) {
  const float *c=e->world->c;
  size_t n=(size_t)e->width*e->height;
  bool split=c[BS_CAM_DENOISE_PASSES]>0.f;
  bool media=e->media!=NULL,matte=e->matte!=NULL,aov_plane=media || matte;
  bool groups=e->groups!=NULL;
  size_t media_plane=split ? 2 : 1,group_plane=media_plane+(aov_plane ? 1 : 0);
  size_t planes=group_plane+(groups ? 1 : 0);
  size_t raw_bytes=n*planes*sizeof(Pixel),plane_bytes=n*sizeof(V4);
  unsigned samples=max_samples(e->world),depth=c[BS_CAM_BOUNCES];
  unsigned denoise_passes=split ? (unsigned)c[BS_CAM_DENOISE_PASSES] : 0u;
  const char *aov_dir=getenv("BLOODSHOT_AOV_DIR");
  bool has_aov=aov_dir && aov_dir[0]!='\0';
  bool keep_raw=has_aov || e->world->reveal || aov_plane || groups;
  VkPipeline p=NULL;
  BS_CHECK(bs_vk_pipeline(v,bits,&p));
  bool gpu_denoise=split && vk_denoise_eligible(v,e,samples);
  bool defer_out=gpu_denoise && keep_raw;
  if (gpu_denoise) {
    const char *dn_err=vk_denoise_prepare(v,dn,n,denoise_passes,defer_out);
    if (dn_err) {
      // Cleanly fall back to full-frame readback and CPU pt_filter on OOM or limit errors.
      vk_denoise_free(v,dn);
      if (v->unsafe_destroy) return dn_err;
      gpu_denoise=false;
      defer_out=false;
      if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr,"trace: vulkan denoiser falling back to CPU (%s)\n",dn_err);
    }
  }
  bool need_host_raw=!gpu_denoise || keep_raw;
  size_t read_bytes=need_host_raw ? raw_bytes : plane_bytes;
  unsigned paths=1048576u/(depth+1u);
  bool exact_static=false;
  if (bits&MovingOn) BS_CHECK(moving_work_budget(e->world,e->width,depth,bits,&paths,&exact_static));
  BS_CHECK(bs_vk_begin(v));
  unsigned built=0;
  BS_CHECK(bs_vk_geometry(v,e->world,owner,&built));
  BS_CHECK(bs_vk_atlas(v,e->world,owner));
  BS_CHECK(frame(v,e,n,read_bytes,bits,exact_static));
  if (gpu_denoise) vk_denoise_bind(v,dn);
  BS_CHECK(bs_vk_submit(v));

  // Bound the work per queue submission, not just per dispatch. Fences
  // throttle only when recycling command buffers. No pixels cross the bus
  // between sample batches, and the running sums retain Sobol order.
  if (!paths) paths=1u;
  unsigned cols=e->width,rows=1u,batch=1u;
  if (paths>=e->width) {
    batch=paths/e->width;
    if (batch>8u) batch=8u;
    if (batch>samples) batch=samples;
    rows=paths/(batch*e->width);
    if (!rows) rows=1u;
    if (rows>65535u*8u) rows=65535u*8u;
    if (rows>8u) rows&=~7u;
  } else {
    rows=(e->height>=8u && paths>=64u) ? 8u : (e->height<paths ? e->height : paths);
    if (!rows) rows=1u;
    cols=paths/rows;
    if (cols>8u) cols&=~7u;
    if (!cols) cols=1u;
    if (cols>e->width) cols=e->width;
  }
  unsigned submitted=0;
  for (unsigned y=0;y<e->height;y+=rows) {
    unsigned h=rows<e->height-y ? rows : e->height-y;
    for (unsigned x=0;x<e->width;x+=cols) {
      unsigned cw=cols<e->width-x ? cols : e->width-x;
      for (unsigned j=0;j<samples;j+=batch) {
        Tile t={x,cw,y,h,j,j+batch<samples ? j+batch : samples};
        BS_CHECK(bs_vk_begin(v));
        if (j) bs_vk_barrier(v,BS_COMPUTE,VK_ACCESS_SHADER_WRITE_BIT,BS_COMPUTE,
                             VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        v->fn.CmdBindPipeline(v->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p);
        v->fn.CmdBindDescriptorSets(v->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,v->layout,0,1,&v->set,0,NULL);
        v->fn.CmdPushConstants(v->cmd,v->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof t,&t);
        v->fn.CmdDispatch(v->cmd,(cw+7)/8,(h+7)/8,1);
        if (y+h==e->height && x+cw==e->width && t.end==samples) {
          if (gpu_denoise) {
            vk_denoise_record(v,dn,e,denoise_passes,samples,need_host_raw,raw_bytes);
          } else {
            bs_vk_barrier(v,BS_COMPUTE,VK_ACCESS_SHADER_WRITE_BIT,BS_TRANSFER,VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy copy={0,0,raw_bytes};
            v->fn.CmdCopyBuffer(v->cmd,v->pixels.handle,v->read.handle,1,&copy);
            bs_vk_barrier(v,BS_TRANSFER,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
          }
        }
        BS_CHECK(bs_vk_submit(v));
        submitted++;
      }
    }
  }
  VkFence active[Ring];
  unsigned active_count=0;
  for (unsigned i=0;i<Ring;i++) if (v->inflight[i] && v->fences[i]) active[active_count++]=v->fences[i];
  if (active_count) BS_VK(v->fn.WaitForFences(v->device,active_count,active,1,UINT64_MAX));
  memset(v->inflight,0,sizeof v->inflight);
  size_t readback_bytes=0;
  if (need_host_raw) {
    readback_bytes+=raw_bytes;
    const Pixel *pixels=v->read.host;
    for (size_t i=0;i<n;i++) {
      const Pixel *r=pixels+i;
      if (!r->samples || r->samples>samples || !finite3(r->total.xyz) || !isfinite(r->total.w))
        return "Vulkan produced an invalid path sample";
      if (split) {
        const Pixel *g=pixels+n+i;
        if (!finite3(g->total.xyz) || !isfinite(g->total.w))
          return "Vulkan produced an invalid path sample";
        if (e->glossy) { e->output[i]=r->total; e->glossy[i]=g->total; }
        else e->output[i]=r->total+g->total;
      } else e->output[i]=r->total;
      if (e->guide) e->guide[i]=(Guide){.normal=r->normal_z.xyz,.tint=r->tint_rough.xyz,
        .z=r->normal_z.w,.rough=r->tint_rough.w,.id=r->id,.second=r->second};
      if (aov_plane) {
        const Pixel *mp=pixels+media_plane*n+i;
        if (media) e->media[i]=(PtMedia){mp->total.xyz,mp->normal_z.xyz,mp->tint_rough.xyz};
        if (matte) e->matte[i]=mp->worst.xyz;
      }
      if (groups) {
        static_assert(sizeof(Pixel)==PtLightGroupCount*3u*sizeof(float) &&
                      offsetof(Pixel,id)==48 && offsetof(Pixel,samples)==52 &&
                      offsetof(Pixel,second)==56 && offsetof(Pixel,third)==60 &&
                      offsetof(Pixel,worst)==64 && offsetof(Pixel,next)==80);
        float f[PtLightGroupCount*3];
        memcpy(f,pixels+group_plane*n+i,sizeof f);
        for (unsigned k=0;k<PtLightGroupCount;k++)
          e->groups[i].g[k]=v3(f[3*k],f[3*k+1],f[3*k+2]);
      }
    }
    if (matte) e->has_matte=true;
    if (groups) e->has_groups=true;
    if (defer_out) {
      e->denoised_out=(const V4 *)dn->out_read.host;
      readback_bytes+=plane_bytes;
    }
  } else {
    const uint32_t *st=(const uint32_t *)dn->status.host;
    if (st[0]!=UINT32_MAX) return "Vulkan produced an invalid path sample";
    memcpy(e->output,v->read.host,plane_bytes);
    e->denoised=true;
    readback_bytes=plane_bytes+VkDenoiseStatusBytes;
  }
  if (split && e->glossy && !e->denoised) e->has_glossy=true;
  if (getenv("BLOODSHOT_GPU_INFO")) {
    const char *dn_mode=gpu_denoise ? "gpu" : (split ? "cpu" : "off");
    fprintf(stderr,"trace: vulkan %ux%u, %u spp, %u dispatches, %u BLAS built, variant=%u, denoise=%s, readback=%zu B\n",
            e->width,e->height,samples,submitted,built,bits,dn_mode,readback_bytes);
  }
  return NULL;
}

typedef struct Thread {
  Vulkan vk;
  VkDenoise denoise;
  const char *unavailable[2];
#ifdef _WIN32
  struct Thread *next;
#endif
} Thread;
static pthread_once_t once=PTHREAD_ONCE_INIT;
static pthread_key_t key;
static bool ready;
static atomic_uint_fast64_t serial=1;

static void dispose(Thread *t) {
  if (t) { vk_denoise_free(&t->vk,&t->denoise); bs_vk_close(&t->vk); free(t); }
}

#ifdef _WIN32
// The FLS destructor can run under the Windows loader lock. Leave all
// driver calls and FreeLibrary to the next render outside that callback.
// At process shutdown the OS reclaims any remaining devices.
static _Atomic(Thread *) retired;
static void drop(void *p) {
  Thread *t=p;
  if (!t) return;
  t->next=atomic_load(&retired);
  while (!atomic_compare_exchange_weak(&retired,&t->next,t)) {}
}
static void collect(void) {
  Thread *t=atomic_exchange(&retired,NULL);
  while (t) {
    Thread *next=t->next;
    dispose(t);
    t=next;
  }
}
#else
static void drop(void *p) { dispose(p); }
#endif
static void initialize(void) { ready=pthread_key_create(&key,drop)==0; }

const char *pt_vulkan(Scene *s,Exposure *e,bool force) {
  unsigned bits;
  BS_CHECK(vk_supports(e,&bits));
  pthread_once(&once,initialize);
  if (!ready) return "cannot allocate Vulkan thread key";
#ifdef _WIN32
  collect();
#endif
  Thread *t=pthread_getspecific(key);
  if (!t) {
    t=calloc(1,sizeof *t);
    if (!t || pthread_setspecific(key,t)) { free(t); return "cannot allocate Vulkan state"; }
  }
  Vulkan *v=&t->vk;
  if (t->unavailable[force]) return t->unavailable[force];
  if (!v->device) {
    const char *error=bs_vk_device(v,force);
    if (error) {
      bs_vk_close(v);
      t->unavailable[force]=error;
      return error;
    }
  }
  if (v->software && !force) return "software adapter";
  BS_CHECK(capacity(v,e,bits));
  if (!s->vk_id) s->vk_id=atomic_fetch_add_explicit(&serial,1,memory_order_relaxed);
  const char *error=expose(v,&t->denoise,e,s->vk_id,bits);
  // Never reuse partially submitted work, failed uploads or a lost device.
  if (error) {
    vk_denoise_free(v,&t->denoise);
    if (!bs_vk_close(v)) t->unavailable[0]=t->unavailable[1]="Vulkan device wait failed after error";
    e->denoised=false;
    e->denoised_out=NULL;
  }
  return error;
}
