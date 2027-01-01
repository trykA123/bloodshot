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
// Exact error-free sum of two normalized WtVals across arbitrary int32 exponents.
// When |a.e - b.e| >= 25 the operands are strictly non-overlapping (no shifting, no FTZ).
WtVal wtTwoSumVal(WtVal a,WtVal b,out WtVal err,out bool act) {
    act=false;
    if (a.m==0.) { err=WtVal(0.,0); return b; }
    if (b.m==0.) { err=WtVal(0.,0); return a; }
    if (a.e<b.e) { WtVal t=a; a=b; b=t; }
    int de=a.e-b.e;
    if (de>=25) { err=b; return a; }
    float bm=ldexp(b.m,-de);
    vec2 s=wtTwoSum(a.m,bm);
    if (s.x==a.m && s.y==bm) { err=b; return a; }
    act=true;
    int es,ee;
    WtVal hi=s.x==0. ? WtVal(0.,0) : WtVal(frexp(s.x,es),a.e+es);
    err=s.y==0. ? WtVal(0.,0) : WtVal(frexp(s.y,ee),a.e+ee);
    return hi;
}
WtVal wtTwoProdVal(WtVal a,WtVal b,out WtVal err) {
    if (a.m==0. || b.m==0.) { err=WtVal(0.,0); return WtVal(0.,0); }
    vec2 p=wtTwoProd(a.m,b.m);
    int ep,ee,e=a.e+b.e;
    WtVal hi=WtVal(frexp(p.x,ep),e+ep);
    err=p.y==0. ? WtVal(0.,0) : WtVal(frexp(p.y,ee),e+ee);
    return hi;
}
WtVal wtPopVal(inout WtVal q,WtVal e,inout bool act,inout int prevE) {
    WtVal r;
    bool stepAct;
    q=wtTwoSumVal(q,e,r,stepAct);
    if (stepAct) act=true;
    if (r.m!=0.) {
        if (r.e<prevE+25) act=true;
        prevE=r.e;
    }
    return r;
}
WtVal wtSum4Val(WtVal e0,WtVal e1,WtVal e2,WtVal e3) {
    for (int p=0;p<4;p++) {
        WtVal q=e0;
        bool act=false;
        int prevE=-1000000000;
        e0=wtPopVal(q,e1,act,prevE); e1=wtPopVal(q,e2,act,prevE); e2=wtPopVal(q,e3,act,prevE); e3=q;
        if (q.m!=0. && q.e<prevE+25) act=true;
        if (!act) break;
    }
    if (e3.m!=0.) return e3;
    if (e2.m!=0.) return e2;
    return e1.m!=0. ? e1 : e0;
}
// Exact 8-term WtVal distillation with early exit when strictly non-overlapping.
WtVal wtSum8Val(WtVal e0,WtVal e1,WtVal e2,WtVal e3,WtVal e4,WtVal e5,WtVal e6,WtVal e7,out WtVal lo) {
    for (int p=0;p<8;p++) {
        WtVal q=e0;
        bool act=false;
        int prevE=-1000000000;
        e0=wtPopVal(q,e1,act,prevE); e1=wtPopVal(q,e2,act,prevE); e2=wtPopVal(q,e3,act,prevE);
        e3=wtPopVal(q,e4,act,prevE); e4=wtPopVal(q,e5,act,prevE); e5=wtPopVal(q,e6,act,prevE);
        e6=wtPopVal(q,e7,act,prevE); e7=q;
        if (q.m!=0. && q.e<prevE+25) act=true;
        if (!act) break;
    }
    WtVal hi=e7;
    lo=WtVal(0.,0);
    if (e6.m!=0.) { if (hi.m==0.) hi=e6; else lo=e6; }
    if (e5.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e5; else lo=e5; }
    if (e4.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e4; else lo=e4; }
    if (e3.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e3; else lo=e3; }
    if (e2.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e2; else lo=e2; }
    if (e1.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e1; else lo=e1; }
    if (e0.m!=0. && lo.m==0.) { if (hi.m==0.) hi=e0; else lo=e0; }
    return hi;
}
// Exact 12-term zero predicate for 2D triangle area x0*y1 - y0*x1 + x1*y2 - y1*x2 + x2*y0 - y2*x0.
bool wtSum12Zero(WtVal e0,WtVal e1,WtVal e2,WtVal e3,WtVal e4,WtVal e5,
                 WtVal e6,WtVal e7,WtVal e8,WtVal e9,WtVal e10,WtVal e11) {
    for (int p=0;p<14;p++) {
        WtVal q=e0;
        bool act=false;
        int prevE=-1000000000;
        e0=wtPopVal(q,e1,act,prevE); e1=wtPopVal(q,e2,act,prevE); e2=wtPopVal(q,e3,act,prevE);
        e3=wtPopVal(q,e4,act,prevE); e4=wtPopVal(q,e5,act,prevE); e5=wtPopVal(q,e6,act,prevE);
        e6=wtPopVal(q,e7,act,prevE); e7=wtPopVal(q,e8,act,prevE); e8=wtPopVal(q,e9,act,prevE);
        e9=wtPopVal(q,e10,act,prevE); e10=wtPopVal(q,e11,act,prevE); e11=q;
        if (q.m!=0. && q.e<prevE+25) act=true;
        if (!act) break;
    }
    return e11.m==0. && e10.m==0. && e9.m==0. && e8.m==0. && e7.m==0. && e6.m==0. &&
           e5.m==0. && e4.m==0. && e3.m==0. && e2.m==0. && e1.m==0. && e0.m==0.;
}
// Exact 8-term WtVal row: m0*ap.x + m1*ap.y + m2*ap.z + orig - rayO.
WtVal wtRowRelVal(float m0,float m1,float m2,vec3 ap,float orig,float rayO,out WtVal lo) {
    WtVal p0l,p1l,p2l;
    WtVal p0h=wtTwoProdVal(wtNorm(m0),wtNorm(ap.x),p0l);
    WtVal p1h=wtTwoProdVal(wtNorm(m1),wtNorm(ap.y),p1l);
    WtVal p2h=wtTwoProdVal(wtNorm(m2),wtNorm(ap.z),p2l);
    return wtSum8Val(p0h,p0l,p1h,p1l,p2h,p2l,wtNorm(orig),wtNorm(-rayO),lo);
}
float wtDivToF32(WtVal num,WtVal dn) {
    if (num.m==0. || dn.m==0.) return 0.;
    int de=num.e-dn.e;
    if (de>130) return copySign1(num.m*dn.m)*3.4028234e38;
    if (de<-160) return 0.;
    return wtPow2(num.m/dn.m,de);
}
float nextRayT(float t) {
    if (t<1.1754944e-38) return 1.1754944e-38;
    uint bits=floatBitsToUint(t);
    return bits>=0x7f7ffffeu ? 3.4028234e38 : uintBitsToFloat(bits+1u);
}
// Exact normalized 2x2 determinant (a*b - c*d) as WtVal: never overflows,
// never underflows, never clamps tiny numerators up to FLT_MIN.
WtVal wtDet2Val(float a,float b,float c,float d) {
    WtVal p1l,p2l;
    WtVal p1h=wtTwoProdVal(wtNorm(a),wtNorm(b),p1l);
    WtVal p2h=wtTwoProdVal(wtNorm(c),wtNorm(d),p2l);
    p2h.m=-p2h.m; p2l.m=-p2l.m;
    return wtSum4Val(p1h,p2h,p1l,p2l);
}
// Exact 2D collinearity check using the 6-product expansion (no subtraction underflow).
bool wtCross2ZeroExact(float x0,float y0,float x1,float y1,float x2,float y2) {
    WtVal nx0=wtNorm(x0),ny0=wtNorm(y0),nx1=wtNorm(x1),ny1=wtNorm(y1),nx2=wtNorm(x2),ny2=wtNorm(y2);
    WtVal a1,b1,c1,d1,e1,f1;
    WtVal a0=wtTwoProdVal(nx0,ny1,a1),b0=wtTwoProdVal(ny0,nx1,b1);
    WtVal c0=wtTwoProdVal(nx1,ny2,c1),d0=wtTwoProdVal(ny1,nx2,d1);
    WtVal e0=wtTwoProdVal(nx2,ny0,e1),f0=wtTwoProdVal(ny2,nx0,f1);
    b0.m=-b0.m; b1.m=-b1.m; d0.m=-d0.m; d1.m=-d1.m; f0.m=-f0.m; f1.m=-f1.m;
    return wtSum12Zero(a0,b0,c0,d0,e0,f0,a1,b1,c1,d1,e1,f1);
}
bool wtTriZeroExact(vec3 v0,vec3 v1,vec3 v2) {
    for (int pl=0;pl<3;pl++) {
        int i=pl,j=pl==2 ? 0 : pl+1;
        if (!wtCross2ZeroExact(v0[i],v0[j],v1[i],v1[j],v2[i],v2[j])) return false;
    }
    return true;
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
// WtVal preserves exact signs and relative barycentric exponents across any scale.
WtVal wtEdgeVal(vec2 p,vec2 q) {
    if (all(equal(p,q))) return WtVal(0.,0);
    bool flip=(p.x>q.x) || (p.x==q.x && p.y>q.y);
    vec2 a=flip ? q : p,b=flip ? p : q;
    WtVal e=wtDet2Val(a.x,b.y,a.y,b.x);
    if (flip) e.m=-e.m;
    return e;
}
// Plane-equation hit distance from the two shortest edges anchored at their
// shared vertex, evaluated entirely in normalized WtVal arithmetic so opposing
// offsets, tiny residuals (e.g. 2^-126 after canceling 2^-76 terms), and extreme
// edge scales never overflow or underflow; returns -1 only when behind-origin is certified.
float triPlaneT(mat3 basisM,vec3 origin,vec3 rayO,vec3 d,vec3 p0,vec3 p1,vec3 p2,float fallback) {
    vec3 e0=basisM*(p1-p0),e1=basisM*(p2-p1),e2=basisM*(p0-p2);
    float me=max(peak(abs(e0)),max(peak(abs(e1)),peak(abs(e2))));
    if (!(me>0.) || isinf(me)) return fallback;
    int ee=wtScaleExp(me);
    vec3 s0=wtPow2V3(e0,-ee),s1=wtPow2V3(e1,-ee),s2=wtPow2V3(e2,-ee);
    float l0=dot(s0,s0),l1=dot(s1,s1),l2=dot(s2,s2);
    vec3 ea,eb,ap;
    if (l0>=l1 && l0>=l2) { ea=e1; eb=e2; ap=p2; }
    else if (l1>=l2) { ea=e2; eb=e0; ap=p0; }
    else { ea=e0; eb=e1; ap=p1; }
    WtVal ngx=WtVal(0.,0),ngy=WtVal(0.,0),ngz=WtVal(0.,0);
    for (int c=0;c<3;c++) {
        int a=c==2 ? 0 : c+1,b=a==2 ? 0 : a+1;
        WtVal g=wtDet2Val(ea[a],eb[b],ea[b],eb[a]);
        if (c==0) ngx=g; else if (c==1) ngy=g; else ngz=g;
    }
    if (ngx.m==0. && ngy.m==0. && ngz.m==0.) return fallback;
    WtVal d0l,d1l,d2l;
    WtVal d0h=wtTwoProdVal(wtNorm(d.x),ngx,d0l);
    WtVal d1h=wtTwoProdVal(wtNorm(d.y),ngy,d1l);
    WtVal d2h=wtTwoProdVal(wtNorm(d.z),ngz,d2l);
    WtVal dn=wtSum4Val(d0h,d1h,d2h,WtVal(0.,0));
    if (dn.m==0.) return fallback;
    WtVal rxh,rxl,ryh,ryl,rzh,rzl;
    for (int ax=0;ax<3;ax++) {
        WtVal lo,hi=wtRowRelVal(basisM[0][ax],basisM[1][ax],basisM[2][ax],ap,origin[ax],rayO[ax],lo);
        if (ax==0) { rxh=hi; rxl=lo; }
        else if (ax==1) { ryh=hi; ryl=lo; }
        else { rzh=hi; rzl=lo; }
    }
    WtVal q0l,q1l,q2l,r0l,r1l,r2l,nlo;
    WtVal q0h=wtTwoProdVal(rxh,ngx,q0l),q1h=wtTwoProdVal(ryh,ngy,q1l),q2h=wtTwoProdVal(rzh,ngz,q2l);
    WtVal r0h=wtTwoProdVal(rxl,ngx,r0l),r1h=wtTwoProdVal(ryl,ngy,r1l),r2h=wtTwoProdVal(rzl,ngz,r2l);
    WtVal nhi=wtSum8Val(q0h,q0l,q1h,q1l,q2h,q2l,r0h,r1h,nlo);
    WtVal num=wtSum4Val(nhi,nlo,r2h,WtVal(0.,0));
    int errE=-1000000000;
    if (q0h.m!=0.) errE=max(errE,q0h.e);
    if (q1h.m!=0.) errE=max(errE,q1h.e);
    if (q2h.m!=0.) errE=max(errE,q2h.e);
    if (errE==-1000000000) return -1.;
    if (num.m==0.) return fallback;
    if ((num.m<0.)!=(dn.m<0.)) return num.e>errE-19 ? -1. : fallback;
    float t=wtDivToF32(num,dn);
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
            // Host envelope forbids subnormal inputs and bounds |pa,pb,pc| <= 2^47;
            // normalized WtVal edge determinants keep exact signs and barycentric ratios
            // across arbitrary exponent ranges without underflow clamping.
            WtVal w0=wtEdgeVal(pc,pb),w1=wtEdgeVal(pa,pc),w2=wtEdgeVal(pb,pa);
            if ((w0.m<0. || w1.m<0. || w2.m<0.) && (w0.m>0. || w1.m>0. || w2.m>0.)) continue;
            if (w0.m==0. && w1.m==0. && w2.m==0.) continue;
            int eMax=-1000000000;
            if (w0.m!=0.) eMax=max(eMax,w0.e);
            if (w1.m!=0.) eMax=max(eMax,w1.e);
            if (w2.m!=0.) eMax=max(eMax,w2.e);
            float u0=w0.m==0. ? 0. : wtPow2(w0.m,w0.e-eMax);
            float u1=w1.m==0. ? 0. : wtPow2(w1.m,w1.e-eMax);
            float u2=w2.m==0. ? 0. : wtPow2(w2.m,w2.e-eMax);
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
    float walked=0.,origEnd=end,segStart=start;
    vec3 endPos=r.o+end*r.d;
    bool automatic=hasGlass && !hasDispersion && cam.quality.z>0. && cam.history.y==0. &&
                   cam.limits.x>0. && cam.reuse.z==0. && cam.quality.y>=4.;
    for (int k=0;k<32;k++) {
        Hit h=traceRaySkipped(r,2u,start,end,skip,false,skipped);
        if (h.id==none) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,origEnd),skipped ? 1. : 0.);
        float curDist=walked+h.t;
        if (isStar && h.id==starId) {
            hitT=curDist;
            return vec4(trans*lastStretch(media,segStart,curDist),skipped ? 1. : 0.);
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
                float seg=max(0.,curDist-segStart);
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
                segStart=curDist;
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
        // Match integrate.glsl:429 surfOffset(s, -s.geometric) continuation whenever
        // it is tighter than the ray-parameter step, so shadow rays agree with BSDF
        // rays behind slabs near the origin without skipping thin dielectric exits
        // at large world coordinates (e.g. z = 4096..4096.0625).
        float stepEps=max(1./524288.,h.t/262144.);
        uvec3 sx=corners(h.id,h.tri);
        vec3 sp0=vertices[sx.x].a.xyz,sp1=vertices[sx.y].a.xyz,sp2=vertices[sx.z].a.xyz;
        Pose smp=poseAt(m,rayTime);
        mat3 str=smp.basis;
        vec3 sg=unit(cross(str*(sp1-sp0),str*(sp2-sp0)));
        if (dot(sg,r.d)>0.) sg=-sg;
        vec3 slp=(1.-h.uv.x-h.uv.y)*sp0+h.uv.x*sp1+h.uv.y*sp2;
        vec3 sspan=max(abs(sp0),max(abs(sp1),abs(sp2)));
        vec3 swerr=abs(str[0])*sspan.x+abs(str[1])*sspan.y+abs(str[2])*sspan.z;
        vec3 hitP=smp.origin+str*slp;
        vec3 nextO=offsetErr(hitP,-sg,dot(abs(sg),swerr)/524288.);
        float fwd=dot(nextO-hitP,r.d);
        if (dot(sg,sg)>.5 && dot(nextO-hitP,-sg)>0. && fwd>=0. && fwd<stepEps) {
            walked+=h.t+fwd;
            r.o=nextO;
            start=0.;
            if (!isStar) {
                end=dot(endPos-nextO,r.d);
                if (!(end>0.)) return vec4(trans*lastStretch(media,segStart,origEnd),skipped ? 1. : 0.);
            }
        } else {
            start=h.t+stepEps;
            if (start>=end) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,origEnd),skipped ? 1. : 0.);
        }
    }
    return vec4(0);
}
vec4 visibilitySkipped(Ray r,float dist,uint skip) {
    float hitT;
    return visibilityFrom(r,0.,dist,skip,none,hitT);
}
