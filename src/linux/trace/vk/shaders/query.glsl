// TLAS custom index = draw, primitive index = local triangle. Opaque
// instances stay on the fixed-function path. Only cutouts and a point
// light with an explicitly excluded housing need candidate inspection.
uint coverageSeed;
float rayTime;
uvec3 corners(uint id,uint tri) {
    uint i=objects[id].mesh+3u*tri;
    return objects[id].span+uvec3(indices[i],indices[i+1u],indices[i+2u]);
}
// Mirrors pt_is_holdout() and pt_alpha_binding() in world.h (BS_DRAW_HOLDOUT_BIT = 65536).
bool isHoldout(Object m) { return abs(m.pbr.w)>65536.; }
float alphaBinding(Object m) {
    float tag=abs(m.pbr.w)-1.;
    return tag>=65536. ? tag-65536. : tag;
}
bool covered(uint id,uint tri,vec2 q,Ray r) {
    Object m=objects[id];
    float bindingId=alphaBinding(m);
    if (!hasAlpha || bindingId==0.) return true;
    uvec3 ix=corners(id,tri);
    vec2 st=vertices[ix.x].b.zw;
    st+=(vertices[ix.y].b.zw-st)*q.x+(vertices[ix.z].b.zw-st)*q.y;
    vec2 uv=st*vec2(1,-1)*m.maps.w+vec2(0,1);
    float alpha=saturate(textureMap(bindingId,false,uv,0.).r);
    if (hasPaint && (m.mask&0x40000000u)!=0u) {
        uvec3 p=ix+(m.mask&0x1fffffffu);
        float w0=vertices[p.x].b.w,w1=vertices[p.y].b.w,w2=vertices[p.z].b.w;
        float a0=w0>=2. ? w0-2. : 1.,a1=w1>=2. ? w1-2. : 1.,a2=w2>=2. ? w2-2. : 1.;
        alpha*=saturate(a0+q.x*(a1-a0)+q.y*(a2-a0));
    }
    if (m.optic.w>0.) return alpha>=m.optic.w;
    // Independent layers, invariant to traversal order. A probe and the
    // continuation of the same reflected ray must see the same coverage.
    uvec3 a=floatBitsToUint(r.o),b=floatBitsToUint(r.d);
    uint key=hash32(coverageSeed^id);
    key=hash32((key+tri)^a.x^hash32(b.x));
    key=hash32((key+a.y)^b.y);
    return alpha>number(hash32((key+a.z)^b.z));
}
// `precise` helpers live outside loops to emit SPIR-V NoContraction cleanly
// on glslang 16. Use Veltkamp-Dekker TwoProd (pure mul/add/sub, no OpExtInst
// Fma) because glslang omits NoContraction on Fma and Mesa NIR can fold
// fma(a,b,-(a*b)) to 0.
vec2 wtTwoSum(float a,float b) {
    precise float s=a+b;
    precise float v=s-a;
    precise float e=(a-(s-v))+(b-v);
    return vec2(s,e);
}
vec2 wtSplit(float a) {
    precise float c=4097.*a;
    precise float big=c-a;
    precise float hi=c-big;
    precise float lo=a-hi;
    return vec2(hi,lo);
}
vec2 wtTwoProd(float a,float b) {
    precise float p=a*b;
    vec2 sa=wtSplit(a),sb=wtSplit(b);
    precise float t0=sa.x*sb.x;
    precise float e0=t0-p;
    precise float t1=sa.x*sb.y;
    precise float e1=e0+t1;
    precise float t2=sa.y*sb.x;
    precise float e2=e1+t2;
    precise float t3=sa.y*sb.y;
    precise float e=e2+t3;
    return vec2(p,e);
}
vec2 wtTwoProdSafe(float a,float b) {
    if (a==0. || b==0.) return vec2(0.);
    int ea,eb;
    float ma=wtFrexp(a,ea),mb=wtFrexp(b,eb);
    vec2 p=wtTwoProd(ma,mb);
    int e=ea+eb;
    return vec2(wtPow2(p.x,e),wtPow2(p.y,e));
}
vec2 wtDfAdd(vec2 a,vec2 b) {
    vec2 s=wtTwoSum(a.x,b.x),t=wtTwoSum(a.y,b.y);
    precise float c=s.y+t.x;
    vec2 v=wtTwoSum(s.x,c);
    precise float w=t.y+v.y;
    return wtTwoSum(v.x,w);
}
float wtPop(inout float q,float e) {
    vec2 w=wtTwoSum(q,e);
    q=w.x;
    return w.y;
}
// 5-sweep Ogita-Rump-Oishi SumK distillation on 8 scalar floats (no arrays,
// NoContraction, 0 Fma). Eliminates arbitrary multi-level cancellation across
// all 8 summands while keeping loop body tiny (7 wtTwoSum ops) for fast JIT.
vec2 wtExpand8(float e0,float e1,float e2,float e3,float e4,float e5,float e6,float e7) {
    for (int p=0;p<5;p++) {
        float q=e0;
        e0=wtPop(q,e1); e1=wtPop(q,e2); e2=wtPop(q,e3); e3=wtPop(q,e4);
        e4=wtPop(q,e5); e5=wtPop(q,e6); e6=wtPop(q,e7); e7=q;
    }
    float lo=e0;
    wtPop(lo,e1); wtPop(lo,e2); wtPop(lo,e3); wtPop(lo,e4); wtPop(lo,e5); wtPop(lo,e6);
    return wtTwoSum(e7,lo);
}
// Exact 8-term Shewchuk row: m0*ap.x + m1*ap.y + m2*ap.z + orig - rayO.
// Preserves tiny summands (e.g. 2^-75) even when s*s and origin cancel 2^-46 terms.
vec2 wtRowRel(float m0,float m1,float m2,vec3 ap,float orig,float rayO) {
    vec2 p0=wtTwoProdSafe(m0,ap.x),p1=wtTwoProdSafe(m1,ap.y),p2=wtTwoProdSafe(m2,ap.z);
    return wtExpand8(p0.x,p0.y,p1.x,p1.y,p2.x,p2.y,orig,-rayO);
}
float wtDotRel(vec2 rx,vec2 ry,vec2 rz,vec3 ng) {
    vec2 q0=wtTwoProd(rx.x,ng.x),q1=wtTwoProd(ry.x,ng.y),q2=wtTwoProd(rz.x,ng.z);
    if (abs(q0.x)<abs(q2.x)) { vec2 t=q0; q0=q2; q2=t; }
    if (abs(q1.x)<abs(q2.x)) { vec2 t=q1; q1=q2; q2=t; }
    vec2 s=wtDfAdd(wtDfAdd(q0,q1),q2);
    vec2 r0=wtTwoSum(rx.y*ng.x,ry.y*ng.y);
    vec2 res=wtDfAdd(s,wtDfAdd(r0,vec2(rz.y*ng.z,0.)));
    return res.x!=0. ? res.x : res.y;
}
float nextRayT(float t) {
    if (t<1.1754944e-38) return 1.1754944e-38;
    uint bits=floatBitsToUint(t);
    return bits>=0x7f7ffffeu ? 3.4028234e38 : uintBitsToFloat(bits+1u);
}
// Exact per-factor frexp-separated 2x2 determinant (a*b - c*d).
// Each factor is decomposed independently into m in [0.5, 1) and exponent e, so
// extreme exponent mixes (e.g. 2^-126 with 2^24) never underflow or flip sign.
float wtDet2(float a,float b,float c,float d) {
    bool z1=(a==0. || b==0.),z2=(c==0. || d==0.);
    if (z1 && z2) return 0.;
    if (z1) {
        int ec,ed;
        float mc=wtFrexp(c,ec),md=wtFrexp(d,ed);
        return -wtScaleSigned(mc*md,ec+ed);
    }
    if (z2) {
        int ea,eb;
        float ma=wtFrexp(a,ea),mb=wtFrexp(b,eb);
        return wtScaleSigned(ma*mb,ea+eb);
    }
    int ea,eb,ec,ed;
    float ma=wtFrexp(a,ea),mb=wtFrexp(b,eb),mc=wtFrexp(c,ec),md=wtFrexp(d,ed);
    int e1=ea+eb,e2=ec+ed,de=e1-e2;
    vec2 p1=wtTwoProd(ma,mb),p2=wtTwoProd(mc,md);
    if (de>=3) {
        precise float r=p1.x-(de<30 ? ldexp(p2.x,-de) : 0.);
        return wtScaleSigned(r,e1);
    }
    if (de<=-3) {
        precise float r=(de>-30 ? ldexp(p1.x,de) : 0.)-p2.x;
        return wtScaleSigned(r,e2);
    }
    int em=max(e1,e2);
    vec2 s1=ldexp(p1,ivec2(e1-em)),s2=ldexp(p2,ivec2(e2-em));
    vec2 diff=wtDfAdd(s1,-s2);
    float r=diff.x!=0. ? diff.x : diff.y;
    return wtScaleSigned(r,em);
}
// Full double-float multiply including lo*lo (a.y*b.y) so O(eps^2) areas
// like (1+2e)^2 - (1+4e) or (1+h)^2 - (1+2h) are preserved exactly.
vec2 wtDfMul(vec2 a,vec2 b) {
    vec2 p=wtTwoProd(a.x,b.x);
    precise float t1=a.x*b.y,t2=a.y*b.x,t3=a.y*b.y;
    vec2 s1=wtTwoSum(p.y,t1),s2=wtTwoSum(t2,t3);
    vec2 s3=wtTwoSum(s1.x,s2.x);
    vec2 h=wtTwoSum(p.x,s3.x);
    precise float rem=h.y+(s1.y+(s2.y+s3.y));
    return wtTwoSum(h.x,rem);
}
vec2 wtSubExact(float a,float b,out int e) {
    float m=max(abs(a),abs(b));
    if (m==0. || isnan(m) || isinf(m)) { e=0; return vec2(0.); }
    e=m>1.e30 ? 64 : (m<1.e-30 ? -64 : 0);
    vec2 d=wtTwoSum(wtPow2(a,-e),wtPow2(-b,-e));
    if (d.x==0.) { e=0; return vec2(0.); }
    int ed=wtScaleExp(abs(d.x));
    e+=ed;
    return wtPow2V2(d,-ed);
}
bool wtCross2ZeroExact(float x0,float y0,float x1,float y1,float x2,float y2) {
    int edx1,edy1,edx2,edy2;
    vec2 dx1=wtSubExact(x1,x0,edx1),dy1=wtSubExact(y1,y0,edy1);
    vec2 dx2=wtSubExact(x2,x0,edx2),dy2=wtSubExact(y2,y0,edy2);
    bool z1=(dx1.x==0. || dy2.x==0.),z2=(dy1.x==0. || dx2.x==0.);
    if (z1 && z2) return true;
    if (z1 || z2) return false;
    int e1=edx1+edy2,e2=edy1+edx2;
    if (abs(e1-e2)>=3) return false;
    vec2 p1=wtDfMul(dx1,dy2),p2=wtDfMul(dy1,dx2);
    int em=max(e1,e2);
    vec2 s1=wtPow2V2(p1,e1-em),s2=wtPow2V2(p2,e2-em);
    vec2 d=wtDfAdd(s1,-s2);
    return d.x==0. && d.y==0.;
}
bool wtTriZeroExact(vec3 v0,vec3 v1,vec3 v2) {
    return wtCross2ZeroExact(v0.x,v0.y,v1.x,v1.y,v2.x,v2.y) &&
           wtCross2ZeroExact(v0.y,v0.z,v1.y,v1.z,v2.y,v2.z) &&
           wtCross2ZeroExact(v0.z,v0.x,v1.z,v1.x,v2.z,v2.x);
}
vec2 wtProj(float vx,float vy,float vz,float sx,float sy) {
    precise float x=vx-sx*vz;
    precise float y=vy-sy*vz;
    return vec2(x,y);
}
float wtSum3(float a,float b,float c) {
    precise float ab=a+b;
    precise float abc=ab+c;
    return abc;
}
// Canonical endpoint order keeps shared edges strictly antisymmetric;
// per-factor frexp wtDet2 preserves exact sign across any scale mix.
float wtEdge(vec2 p,vec2 q) {
    if (all(equal(p,q))) return 0.;
    bool flip=(p.x>q.x) || (p.x==q.x && p.y>q.y);
    vec2 a=flip ? q : p,b=flip ? p : q;
    precise float e=wtDet2(a.x,b.y,a.y,b.x);
    return flip ? -e : e;
}
// Plane-equation hit distance from the two shortest edges anchored at their
// shared vertex using exact 8-term Shewchuk rows wtRowRel(basisM, ap, origin, rayO)
// and power-of-two scaled normal/relative dot product so residuals (e.g. 2^-75)
// and opposing offsets stay exact; returns -1 only when behind-origin is certified.
float triPlaneT(mat3 basisM,vec3 origin,vec3 rayO,vec3 d,vec3 p0,vec3 p1,vec3 p2,float fallback) {
    vec3 e0=basisM*(p1-p0),e1=basisM*(p2-p1),e2=basisM*(p0-p2);
    float me=max(peak(abs(e0)),max(peak(abs(e1)),peak(abs(e2))));
    if (!(me>0.) || isinf(me)) return fallback;
    int ee=wtScaleExp(me);
    vec3 s0=wtPow2V3(e0,-ee),s1=wtPow2V3(e1,-ee),s2=wtPow2V3(e2,-ee);
    float l0=dot(s0,s0),l1=dot(s1,s1),l2=dot(s2,s2);
    vec3 ng,ap;
    if (l0>=l1 && l0>=l2) { ng=cross(s1,s2); ap=p2; }
    else if (l1>=l2) { ng=cross(s2,s0); ap=p0; }
    else { ng=cross(s0,s1); ap=p1; }
    float mng=peak(abs(ng));
    if (!(mng>0.) || isinf(mng)) return fallback;
    ng=wtPow2V3(ng,-wtScaleExp(mng));
    float dn=dot(d,ng);
    if (!(abs(dn)>=1.e-30 && abs(dn)<1.e30)) return fallback;
    vec2 rx=wtRowRel(basisM[0].x,basisM[1].x,basisM[2].x,ap,origin.x,rayO.x);
    vec2 ry=wtRowRel(basisM[0].y,basisM[1].y,basisM[2].y,ap,origin.y,rayO.y);
    vec2 rz=wtRowRel(basisM[0].z,basisM[1].z,basisM[2].z,ap,origin.z,rayO.z);
    float mrel=max(ng.x!=0. ? abs(rx.x) : 0.,
                   max(ng.y!=0. ? abs(ry.x) : 0.,ng.z!=0. ? abs(rz.x) : 0.));
    if (isnan(mrel) || isinf(mrel)) return fallback;
    if (mrel==0.) return -1.;
    int er=wtScaleExp(mrel);
    vec2 srx=ng.x!=0. ? wtPow2V2(rx,-er) : vec2(0.);
    vec2 sry=ng.y!=0. ? wtPow2V2(ry,-er) : vec2(0.);
    vec2 srz=ng.z!=0. ? wtPow2V2(rz,-er) : vec2(0.);
    float numS=wtDotRel(srx,sry,srz,ng);
    if (isnan(numS) || isinf(numS)) return fallback;
    float errNumS=4.e-7*dot(abs(vec3(srx.x,sry.x,srz.x)),abs(ng));
    if ((numS==0. && errNumS==0.) || ((numS<0.)!=(dn<0.) && abs(numS)>errNumS)) return -1.;
    if (numS==0. || (numS<0.)!=(dn<0.)) return fallback;
    float t=wtPow2(numS/dn,er);
    return (isnan(t) || isinf(t) || !(t>0.)) ? fallback : t;
}
// Fixed-function and Woop ray-query intersectors can report a small positive
// t for a triangle at or behind the ray origin when the ray's dominant axis
// runs along a wide, high-aspect-ratio triangle (e.g. a 200 x 0.12 strip).
bool triHitBehind(uint id,uint tri,Ray r) {
    uvec3 ix=corners(id,tri);
    Pose mp=poseAt(objects[id],rayTime);
    return triPlaneT(mp.basis,mp.origin,r.o,r.d,
                     vertices[ix.x].a.xyz,vertices[ix.y].a.xyz,vertices[ix.z].a.xyz,1.)<0.;
}
bool slabHit(vec3 lo,vec3 hi,vec3 o,vec3 d,vec3 invD,float start,float tmax) {
    bvec3 z=lessThanEqual(abs(d),vec3(1.e-37));
    if (z.x && (o.x<lo.x || o.x>hi.x)) return false;
    if (z.y && (o.y<lo.y || o.y>hi.y)) return false;
    if (z.z && (o.z<lo.z || o.z>hi.z)) return false;
    vec3 p0=(lo-o)*invD,p1=(hi-o)*invD;
    vec3 t0=mix(min(p0,p1),vec3(-far),z);
    vec3 t1=mix(max(p0,p1),vec3(far),z);
    return max(start,peak(t0))<=min(tmax,-peak(-t1))*1.0000004;
}
bool hitWins(float dist,uint id,uint tri,float bestT,uint winId,uint winTri) {
    if (dist<bestT) return true;
    if (dist>bestT) return false;
    if (winId==none) return true;
    return id<winId || (id==winId && tri<winTri);
}
bool movSeenOrMark(uint slot,inout uvec4 s0,inout uvec4 s1) {
    uint bit=1u<<(slot&31u),w=slot>>5u;
    uint cur=w<4u ? (w==0u ? s0.x : (w==1u ? s0.y : (w==2u ? s0.z : s0.w)))
                  : (w==4u ? s1.x : (w==5u ? s1.y : (w==6u ? s1.z : s1.w)));
    if ((cur&bit)!=0u) return true;
    if (w==0u) s0.x|=bit;
    else if (w==1u) s0.y|=bit;
    else if (w==2u) s0.z|=bit;
    else if (w==3u) s0.w|=bit;
    else if (w==4u) s1.x|=bit;
    else if (w==5u) s1.y|=bit;
    else if (w==6u) s1.z|=bit;
    else s1.w|=bit;
    return false;
}
bool movingHit(uint id,Ray r,float start,inout float bestT,inout uint winId,inout uint winTri,
               uint skip,bool anyHit,inout float skipT,inout uint skipId,inout uint skipTri,
               out vec2 bestUv,out uint bestTri) {
    bestUv=vec2(0); bestTri=none;
    uint cur=cam.tree[cam.top+2u*id];
    if (cur==none) return false;
    Object m=objects[id];
    Pose mp=poseAt(m,rayTime);
    vec3 o=(r.o-mp.origin)*mp.dual;
    vec3 d=r.d*mp.dual;
    if (any(isnan(o)) || any(isinf(o)) || any(isnan(d)) || any(isinf(d))) return false;
    vec3 oErr=2.e-7*abs(o);
    vec3 invD=1./mix(vec3(1.),d,greaterThan(abs(d),vec3(1.e-37)));
    vec3 ad=abs(d);
    uint kz=ad.x>=ad.y && ad.x>=ad.z ? 0u : (ad.y>=ad.z ? 1u : 2u);
    uint kx=kz==2u ? 0u : kz+1u;
    uint ky=kx==2u ? 0u : kx+1u;
    float dz=d[kz];
    if (!(abs(dz)>0.)) return false;
    if (dz<0.) { uint tmp=kx; kx=ky; ky=tmp; }
    float sz=1./dz,sx=d[kx]*sz,sy=d[ky]*sz;
    if (isnan(sz) || isinf(sz) || isnan(sx) || isinf(sx) || isnan(sy) || isinf(sy)) return false;
    bool isSkip=skip!=0u && m.finish.w==0. && ((uint(m.offset.w)>>1)&255u)==skip;
    bool hitAny=false;
    while (cur!=none) {
        vec3 lo=vec3(uintBitsToFloat(indices[cur]),uintBitsToFloat(indices[cur+1u]),uintBitsToFloat(indices[cur+2u]));
        uint list=indices[cur+3u];
        vec3 hi=vec3(uintBitsToFloat(indices[cur+4u]),uintBitsToFloat(indices[cur+5u]),uintBitsToFloat(indices[cur+6u]));
        uint esc=indices[cur+7u];
        float limT=isSkip ? skipT : bestT;
        if (!slabHit(lo-oErr,hi+oErr,o,d,invD,start,limT)) {
            cur=esc; continue;
        }
        if (list==none) { cur+=8u; continue; }
        cur=esc;
        uint cnt=indices[list];
        for (uint j=0u;j<cnt;j++) {
            uint tri=indices[list+1u+j];
            uvec3 ix=corners(id,tri);
            vec3 v0=vertices[ix.x].a.xyz,v1=vertices[ix.y].a.xyz,v2=vertices[ix.z].a.xyz;
            vec3 amax=max(abs(v0),max(abs(v1),abs(v2)));
            if (any(isnan(amax)) || any(isinf(amax)) || wtTriZeroExact(v0,v1,v2)) continue;
            vec3 va=v0-o,vb=v1-o,vc=v2-o;
            vec2 pa=wtProj(va[kx],va[ky],va[kz],sx,sy);
            vec2 pb=wtProj(vb[kx],vb[ky],vb[kz],sx,sy);
            vec2 pc=wtProj(vc[kx],vc[ky],vc[kz],sx,sy);
            // Host envelope (|v|<=2^24, |C| in [2^-20,2^20]) bounds |pa,pb,pc| <= 2^47,
            // and per-factor frexp wtDet2 preserves exact edge signs across any scale mix.
            float u0=wtEdge(pc,pb);
            float u1=wtEdge(pa,pc);
            float u2=wtEdge(pb,pa);
            if ((u0<0. || u1<0. || u2<0.) && (u0>0. || u1>0. || u2>0.)) continue;
            float det=wtSum3(u0,u1,u2);
            if (!(det!=0.) || isnan(det) || isinf(det)) continue;
            float tw=(u0*(sz*va[kz])+u1*(sz*vb[kz])+u2*(sz*vc[kz]))/det;
            float dist=triPlaneT(mp.basis,mp.origin,r.o,r.d,v0,v1,v2,tw);
            if (isnan(dist) || isinf(dist) || !(dist>start)) continue;
            if (isSkip) {
                if (!(dist<=skipT) || !hitWins(dist,id,tri,skipT,skipId,skipTri)) continue;
                float bu=u1/det,bv=u2/det;
                if (isnan(bu) || isinf(bu) || isnan(bv) || isinf(bv)) continue;
                if (!covered(id,tri,vec2(bu,bv),r)) continue;
                skipT=dist; skipId=id; skipTri=tri;
                continue;
            }
            if (!(dist<=bestT) || !hitWins(dist,id,tri,bestT,winId,winTri)) continue;
            float bu=u1/det,bv=u2/det;
            if (isnan(bu) || isinf(bu) || isnan(bv) || isinf(bv)) continue;
            vec2 uv=vec2(bu,bv);
            if (!covered(id,tri,uv,r)) continue;
            bestT=dist; winId=id; winTri=tri;
            bestUv=uv; bestTri=tri; hitAny=true;
            if (anyHit) return true;
        }
    }
    return hitAny;
}
// Evaluate a static triangle's exact compensated world-space plane distance
// (matching movingHit) so Z-scaling round-trips, large world translations,
// opposing local/translation offsets, and hardware RT rounding stay exact.
float staticTriT(uint id,uint tri,Ray r,float fallback) {
    Object m=objects[id];
    mat3 basisM=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
    uvec3 ix=corners(id,tri);
    float t=triPlaneT(basisM,m.offset.xyz,r.o,r.d,
                      vertices[ix.x].a.xyz,vertices[ix.y].a.xyz,vertices[ix.z].a.xyz,fallback);
    return (isnan(t) || isinf(t)) ? fallback : t;
}
Hit traceRayOnce(Ray r,uint mask,float start,float end,uint skip,bool anyHit,inout bool skipped) {
    if (hasMoving) {
        if (!(end>start)) return Hit(end,vec2(0),none,none);
        float qStart=start<=0. ? 0. : max(0.,start*.9999-1.e-5);
        float qEnd=min(3.4028234e38,max(end,end*1.0001+1.e-5));
        if (!(qEnd>=qStart)) return Hit(end,vec2(0),none,none);
        rayQueryEXT query;
        // Unified exactStatic traversal: static BLASes carry NO_DUPLICATE_ANY_HIT,
        // moving AABBs are deduplicated via seen0/seen1 (<= 256 draws), behind-origin
        // hits are rejected in-place via triPlaneT, skipped casters are tracked by
        // closest (t, id, tri) and committed post-loop for callback-order invariance.
        rayQueryInitializeEXT(query,scene,gl_RayFlagsNoOpaqueEXT,mask,r.o,qStart,r.d,qEnd);
        float bestT=end,skipT=end;
        vec2 bestUv=vec2(0);
        uint bestId=none,bestTri=none,skipId=none,skipTri=none;
        uvec4 seen0=uvec4(0u),seen1=uvec4(0u);
        while (rayQueryProceedEXT(query)) {
            uint id=rayQueryGetIntersectionInstanceCustomIndexEXT(query,false);
            if (rayQueryGetIntersectionTypeEXT(query,false)==gl_RayQueryCandidateIntersectionAABBEXT) {
                uint slot=cam.tree[cam.top+2u*id+1u];
                if (slot>=256u || movSeenOrMark(slot,seen0,seen1)) continue;
                vec2 uv; uint tri;
                if (movingHit(id,r,start,bestT,bestId,bestTri,skip,anyHit,skipT,skipId,skipTri,uv,tri)) {
                    bestUv=uv;
                    if (anyHit) { rayQueryTerminateEXT(query); break; }
                }
                continue;
            }
            uint tri=rayQueryGetIntersectionPrimitiveIndexEXT(query,false);
            vec2 uv=rayQueryGetIntersectionBarycentricsEXT(query,false);
            if (!covered(id,tri,uv,r)) continue;
            float exactT=staticTriT(id,tri,r,rayQueryGetIntersectionTEXT(query,false));
            if (!(exactT>start)) continue;
            bool isSkip=skip!=0u && objects[id].finish.w==0. && ((uint(objects[id].offset.w)>>1)&255u)==skip;
            if (isSkip) {
                if (exactT<=skipT && hitWins(exactT,id,tri,skipT,skipId,skipTri)) {
                    skipT=exactT; skipId=id; skipTri=tri;
                }
                continue;
            }
            if (!(exactT<=bestT) || !hitWins(exactT,id,tri,bestT,bestId,bestTri)) continue;
            bestT=exactT; bestUv=uv; bestId=id; bestTri=tri;
            if (anyHit) { rayQueryTerminateEXT(query); break; }
        }
        if (skipId!=none && (bestId==none || hitWins(skipT,skipId,skipTri,bestT,bestId,bestTri)))
            skipped=true;
        if (bestId==none) return Hit(end,vec2(0),none,none);
        return Hit(bestT,bestUv,bestId,bestTri);
    }
    float qStart=start<=0. ? 1.e-30 : nextRayT(start);
    if (!(end>=qStart)) return Hit(end,vec2(0),none,none);
    rayQueryEXT query;
    uint flags=anyHit ? gl_RayFlagsTerminateOnFirstHitEXT : 0u;
    if (skip!=0u) flags|=gl_RayFlagsNoOpaqueEXT;
    rayQueryInitializeEXT(query,scene,flags,mask,r.o,qStart,r.d,end);
    while (rayQueryProceedEXT(query)) {
        uint id=rayQueryGetIntersectionInstanceCustomIndexEXT(query,false);
        if (!covered(id,rayQueryGetIntersectionPrimitiveIndexEXT(query,false),
                     rayQueryGetIntersectionBarycentricsEXT(query,false),r)) continue;
        if (skip!=0u && objects[id].finish.w==0. && ((uint(objects[id].offset.w)>>1)&255u)==skip) {
            skipped=true;
            continue;
        }
        rayQueryConfirmIntersectionEXT(query);
    }
    if (rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)
        return Hit(end,vec2(0),none,none);
    float hwT=rayQueryGetIntersectionTEXT(query,true);
    if (!(hwT>start && hwT<=end)) return Hit(end,vec2(0),none,none);
    return Hit(hwT,rayQueryGetIntersectionBarycentricsEXT(query,true),
               rayQueryGetIntersectionInstanceCustomIndexEXT(query,true),
               rayQueryGetIntersectionPrimitiveIndexEXT(query,true));
}
Hit traceRaySkipped(Ray r,uint mask,float start,float end,uint skip,bool anyHit,inout bool skipped) {
    float curStart=max(start,0.);
    if (!(end>curStart)) return Hit(end,vec2(0),none,none);
    bool fast=anyHit;
    Hit h=Hit(end,vec2(0),none,none);
    // Single rayQueryEXT site keeps SPIR-V and driver JIT compile time small.
    // Unified exactStatic rejects behind-origin hits in-place, returning on k=0.
    for (uint k=0u;k<9u;k++) {
        h=traceRayOnce(r,mask,curStart,end,skip,fast,skipped);
        if (hasMoving) return h;
        if (h.id==none || !triHitBehind(h.id,h.tri,r)) return h;
        // When an any-hit query returns a behind-origin triangle, re-query
        // closest-hit from the original start so a nearer real occluder is kept.
        if (fast) { fast=false; continue; }
        if (!(h.t<end)) return Hit(end,vec2(0),none,none);
        curStart=h.t;
    }
    return h;
}
Hit traceRay(Ray r,uint mask,float start,float end,uint skip,bool anyHit) {
    bool skipped=false;
    return traceRaySkipped(r,mask,start,end,skip,anyHit,skipped);
}

vec3 normalOf(Vertex v) { return vec3(v.a.w,v.b.xy); }
vec3 normalAt(mat3 dualM,Vertex a,Vertex b,Vertex c,vec2 uv,vec3 geometric) {
    vec3 na=normalOf(a),nb=normalOf(b),nc=normalOf(c);
    vec3 n=na==nb && na==nc ? na : na*(1.-uv.x-uv.y)+nb*uv.x+nc*uv.y;
    n=unit(dualM*n);
    return dot(n,n)<.5 ? geometric : n;
}
vec3 lastStretch(MediumStack media,float t0,float t1) {
    if (hasGlass && t1<0.9e5) {
        uint top=mediumTop(media);
        if (top!=none) {
            float seg=max(0.,t1-t0);
            vec3 sa=objects[top].medium.xyz;
            if (seg>0. && peak(sa)>0.) return exp(-sa*seg);
        }
    }
    return vec3(1);
}
float paneClean(Object m,vec3 p,float ci,float width) {
    float amount=m.lamp.x;
    if (hasMaps && m.maps.z!=0.) {
        vec3 q=p-m.offset.xyz;
        vec2 uv=.5+vec2(m.cone.w*dot(q,m.nx.xyz),-dot(q,m.ny.xyz));
        float size=width/max(.054,ci);
        amount*=footprintMap(m.maps.z,false,uv,vec2(size*length(m.nx.xyz),0.),vec2(0.,size*length(m.ny.xyz))).x;
    }
    return exp(-amount/max(1.e-5,ci));
}
vec3 panePlate(uint id,Object m,float ci) {
    float ct=transmitted(ci,m.medium.w);
    vec3 rho=m.film.x!=0. ? reflectance(id,ci) : vec3(dielectric(ci,1./m.medium.w,ct));
    vec3 beer=exp(-m.medium.xyz*(m.cone.x/max(1.e-6,ct)));
    return beer*(1.-rho)*(1.-rho)/max(vec3(1.e-8),1.-rho*rho*beer*beer);
}
vec3 thinShadowSlab(uint id,Object m) {
    float f0=sq((m.medium.w-1.)/(m.medium.w+1.));
    vec3 R=m.film.x>0. ? reflectance(id,1.) : vec3(f0);
    R*=saturate(m.surface.z);
    vec3 T=exp(-m.medium.xyz*m.media.w);
    vec3 omR=vec3(1)-R;
    return ((omR*omR)*T/max(vec3(1)-(R*R)*(T*T),vec3(1.e-6)))*m.lamp.w;
}
// W is 1 when the ray stepped through an ignored shadow_group caster, else 0.
vec4 visibilityFrom(Ray r,float start,float dist,uint skip,uint starId,out float hitT) {
    hitT=dist;
    bool isStar=hasStellar && starId!=none;
    float end=isStar ? far : dist*(1.-1./262144.);
    if (!isStar && end<=max(start,1.e-30)) return vec4(1,1,1,0);
    bool skipped=false;
    if (!clearShadows) {
        if (isStar) {
            Hit h=traceRaySkipped(r,2u,start,end,skip,false,skipped);
            if (h.id!=starId) return vec4(0);
            hitT=h.t;
            return vec4(1,1,1,skipped ? 1. : 0.);
        }
        return traceRaySkipped(r,2u,start,end,skip,true,skipped).id==none ? vec4(1,1,1,skipped ? 1. : 0.) : vec4(0);
    }
    vec3 trans=vec3(1);
    MediumStack media=emptyMedia();
    uint transHits=0u;
    float segStart=start;
    bool automatic=hasGlass && !hasDispersion && cam.quality.z>0. && cam.history.y==0. &&
                   cam.limits.x>0. && cam.reuse.z==0. && cam.quality.y>=4.;
    for (int k=0;k<32;k++) {
        Hit h=traceRaySkipped(r,2u,start,end,skip,false,skipped);
        if (h.id==none) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,end),skipped ? 1. : 0.);
        if (isStar && h.id==starId) {
            hitT=h.t;
            return vec4(trans*lastStretch(media,segStart,h.t),skipped ? 1. : 0.);
        }
        Object m=objects[h.id];
        if (hasPane && m.finish.w==-6.) {
            mat3 b=poseAt(m,rayTime).basis;
            float ci=saturate(abs(dot(r.d,unit(cross(b[0],b[1])))));
            trans*=sqrt(panePlate(h.id,m,ci));
        } else if (hasPane && m.finish.w==-4.) {
            float ci=-dot(r.d,m.z.xyz);
            if (ci>0.) {
                trans*=panePlate(h.id,m,ci);
                if (m.lamp.x>0.) trans*=paneClean(m,r.o+h.t*r.d,ci,0.);
            }
        } else if (hasGlass && m.finish.w==0. && (uint(m.offset.w)&512u)!=0u && isDielectric(m,objPrio(h.id)) && m.lamp.w>0.) {
            if (m.media.w>0.) {
                if (++transHits>8u) return vec4(0);
                trans*=thinShadowSlab(h.id,m);
            } else {
                uvec3 ix=corners(h.id,h.tri);
                Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
                Pose mp=poseAt(m,rayTime);
                mat3 tr=mp.basis;
                vec3 g=unit(cross(tr*(b.a.xyz-a.a.xyz),tr*(c.a.xyz-a.a.xyz)));
                bool front=dot(normalAt(mp.dual,a,b,c,h.uv,g),r.d)<=0.;
                uint hitPrio=objPrio(h.id);
                uint cur=mediumTop(media);
                bool falseB=mediumFalseBoundary(media,h.id,hitPrio,front);
                float eta=falseB ? 1. : mediumEta(media,h.id,hitPrio,m.medium.w,front,0.);
                if (abs(eta-1.)>=1.e-4) {
                    if (++transHits>8u) return vec4(0);
                    float f0=sq((eta-1.)/(eta+1.));
                    float omc=1.-saturate(abs(dot(r.d,g)));
                    trans*=1.-min(f0+(1.-f0)*sq(sq(omc))*omc,.92);
                }
                float seg=max(0.,h.t-segStart);
                if (seg>0.) {
                    if (cur!=none) {
                        vec3 sa=objects[cur].medium.xyz;
                        if (peak(sa)>0.) trans*=exp(-sa*seg);
                    } else if (!front && peak(m.medium.xyz)>0.) {
                        trans*=exp(-m.medium.xyz*seg);
                    }
                }
                if (front) mediumPush(media,h.id);
                else {
                    mediumRemove(media,h.id);
                    if (!falseB) {
                        trans*=m.lamp.w;
                        if (peak(m.medium.xyz)<=0.) trans*=m.base.xyz;
                    }
                }
                segStart=h.t;
                if (peak(trans)<=0.) return vec4(0);
            }
        } else if (automatic && m.medium.w>1. && m.optic.z==0.) {
            if (m.finish.w==0. && m.media.w>0.) {
                if (m.lamp.w<=0.) return vec4(0);
                trans*=thinShadowSlab(h.id,m);
            } else {
                uvec3 ix=corners(h.id,h.tri);
                Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
                Pose mp=poseAt(m,rayTime);
                mat3 tr=mp.basis;
                vec3 g=unit(cross(tr*(b.a.xyz-a.a.xyz),tr*(c.a.xyz-a.a.xyz)));
                float f0=sq((m.medium.w-1.)/(m.medium.w+1.));
                trans*=1.-f0;
                if (!(dot(normalAt(mp.dual,a,b,c,h.uv,g),r.d)<=0.)) {
                    trans*=peak(m.medium.xyz)>0. ? exp(-m.medium.xyz*max(0.,h.t-start)) : m.base.xyz;
                }
            }
        } else return vec4(0);
        start=h.t+max(1./524288.,h.t/262144.);
        if (start>=end) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,end),skipped ? 1. : 0.);
    }
    return vec4(0);
}
vec4 visibilitySkipped(Ray r,float dist,uint skip) {
    float hitT;
    return visibilityFrom(r,0.,dist,skip,none,hitT);
}
