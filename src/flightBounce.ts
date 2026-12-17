import type {EventData,Point,Result} from './types.ts'

const valid=(p?:Point|null):p is Point=>!!p && Number.isFinite(p[0]) && Number.isFinite(p[1])
const sub=(p:Point,q:Point):Point=>[p[0]-q[0],p[1]-q[1]]
const det=(a:Point,b:Point)=>a[0]*b[1]-a[1]*b[0]
const distance=(p:Point,q:Point)=>Math.hypot(...sub(p,q))

// Invert the singles court homography at a ground contact. Leave out-of-bounds
// coordinates untouched. Airborne pixels are used only for motion checks.
function plane(q:Point[]) {
  if (q.length!==4 || !q.every(valid)) return
  const [a,b,c,d]=q, width=distance(a,b)
  const edges=q.map((p,i)=>sub(q[(i+1)%4],p))
  if (width<80 || b[0]-a[0]<.95*width || edges.some((p,i)=>det(p,edges[(i+1)%4])<1)) return
  const e=sub(b,c), f=sub(d,c), k=sub(sub(a,b),sub(d,c))
  const g=det(k,f)/det(e,f), h=det(e,k)/det(e,f)
  if (!(h<=.05 && h>-.9 && Math.abs(g)<.2)) return
  const project=(p:Point):Point=>{
    const delta=sub(p,a)
    const u:Point=[b[0]-a[0]+g*(b[0]-p[0]), b[1]-a[1]+g*(b[1]-p[1])]
    const v:Point=[d[0]-a[0]+h*(d[0]-p[0]), d[1]-a[1]+h*(d[1]-p[1])]
    return [det(delta,v)/det(u,v),det(u,delta)/det(u,v)]
  }
  return {width,project}
}

function rebound(track:Point[],i:number,n:number,width:number) {
  const p=track[i], [dx,dy]=sub(p,track[i-n]), [ex,ey]=sub(track[i+n],p)
  // The vertical velocity must change abruptly. Horizontal motion persists
  // through a bounce, unlike a racquet reversal or a switch to another object.
  // Perspective may foreshorten either leg. Demand visible motion on both
  // and a larger combined change of vertical velocity.
  const visible=Math.max(2.5,.015*width)
  if (dy<visible || ey> -visible || dy-ey<.065*width || dx*ex< -4 ||
      Math.abs(dx-ex)>.5*Math.abs(dx)+.02*width) return false
  if (p[1]-track[i-1][1]<.35*dy/n || p[1]-track[i+1][1]<-.35*ey/n) return false
  for (let j=i-n;j<i+n;j++) {
    const [x,y]=sub(track[j+1],track[j])
    const [vx,vy]=j<i?[dx/n,dy/n]:[ex/n,ey/n]
    if (y*vy<0 || Math.abs(y-vy)>Math.abs(vy)*.85+1 || Math.abs(x-vx)>.5*Math.abs(vx)+2) return false
  }
  return true
}

/** Recover an unrecorded terminal bounce from observed pixels only.
 *  No predicted touchdown, interpolation across gaps or fabricated event. */
export function flightBounce(r:Result,hit:EventData,end:number):Point|undefined {
  const {positions,fps}=r
  if (hit.kind!=='hit' || !hit.side || hit.landing_uv || !positions || !Number.isFinite(end) ||
      !(fps>=12 && fps<=240) || !Number.isInteger(hit.frame) || hit.frame<0 ||
      !['auto','manual'].includes(r.calibration)) return
  const part=r.rallies?.find(s=>s.start<=hit.time_s && s.end>hit.time_s)
  if (r.rallies?.length && !part) return
  const until=Math.min(part?.end??end,end)
  if (!(until>hit.time_s)) return
  if (r.events.some(e=>e.shot_id===hit.id || (e.time_s>hit.time_s && e.time_s<(part?.end??Infinity) &&
    (e.time_s<until || (e.time_s===until && (e.kind==='bounce' || e.side!==hit.side)))))) return
  const q=r.court_frames?.[hit.frame]??(r.multi?undefined:r.corners)
  const court=q&&plane(q)
  if (!court || !q) return
  const {width,project}=court, near=hit.side==='near'
  const stop=Math.min(positions.length,Math.ceil(Math.min(until,hit.time_s+2.5)*fps-1e-7))
  const track:Point[]=[], n=Math.max(3,Math.round(.12*fps))
  for (let frame=hit.frame;frame<stop;frame++) {
    const p=positions[frame]
    if (!valid(p) || p[0]<0 || p[0]>=640 || p[1]<0 || p[1]>=360) return
    const corners=r.court_frames?.[frame]
    if (corners && (corners.length!==4 || corners.some((c,j)=>!valid(c)||distance(c,q[j])>.02*width))) return
    if (track.length && distance(p,track[track.length-1])*fps>8*width) return
    track.push(p)
    const i=track.length-1-n
    if (i<n || i<.18*fps) continue
    const candidate=track[i]
    if (candidate[1]<=track[i-1][1] || candidate[1]<=track[i+1][1]) continue
    // An ambiguous earlier impact must not turn a second bounce into the first.
    if (!rebound(track,i,n,width)) return
    const local=r.court_frames?.[hit.frame+i]
    const uv=(local ? plane(local) : court)?.project(candidate)
    if (!valid(uv)) return
    const [u,v]=uv
    const from=project(track[0])[1]
    if (!Number.isFinite(from) || u<-.75 || u>1.75 || v<-.35 || v>1.35 ||
        (near ? v>.35 || from<.52 : v<.65 || from>.35)) return
    for (let j=i-n;j<=i+n;j++) {
      for (const racket of r.racket_frames?.[hit.frame+j]??[]) {
        if (racket.some(vertex=>valid(vertex) && distance(vertex,track[j])<.1*width)) return
      }
    }
    return uv
  }
}
