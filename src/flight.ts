import type {EventData, Point, Result} from './types.ts'

// Singles court in metres, far baseline at v=0. The tracker works at 640 × 360.
const WIDTH = 8.23, LENGTH = 23.77, CX = 320, CY = 180
const point = (p?:Point|null):p is Point => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1])
const distance = (p:Point,q:Point) => Math.hypot(p[0]-q[0],p[1]-q[1])
const subtract = (p:Point,q:Point):Point => [p[0]-q[0],p[1]-q[1]]
const det = (a:Point,b:Point) => a[0]*b[1]-a[1]*b[0]
const solve = (a:Point,b:Point,c:Point):Point => [det(c,b)/det(a,b),det(a,c)/det(a,b)]

function court(r:Result,frame:number) {
  const q = r.court_frames?.[frame] ?? (r.multi ? undefined : r.corners)
  if (!q || q.length!==4 || !q.every(point) || !['manual','auto'].includes(r.calibration)) return
  const edges = q.map((p,i)=>subtract(q[(i+1)%4],p))
  if (edges.some((e,i)=>det(e,edges[(i+1)%4])<1)) return
  return q
}

function contact(r:Result,hit:EventData) {
  const q = court(r,hit.frame)
  if (!q || hit.kind!=='hit' || !hit.side || !point(hit.hit_uv) || !point(hit.image_xy)) return
  const [u,v] = hit.hit_uv
  const [x,y] = hit.image_xy
  const near = hit.side==='near', serve = hit.stroke==='serve'
  if (x<0 || y<0 || x>=2*CX || y>=2*CY || (near ? v<.5 : v>.5)) return
  if (v<-.5 || v>1.5 || u< -1 || u>2) return

  // Decompose the court homography. A and B are the metric width and length
  // columns in homogeneous image coordinates, relative to the optical centre.
  const [p0,p1,p2,p3] = q
  const [g,h] = solve(subtract(p1,p2),subtract(p3,p2),subtract(subtract(p0,p1),subtract(p3,p2)))
  const axis = (p:Point,k:number,size:number) => [
    ((p[0]-CX)*(1+k)-p0[0]+CX)/size, ((p[1]-CY)*(1+k)-p0[1]+CY)/size, k/size,
  ]
  const A = axis(p1,g,WIDTH), B = axis(p3,h,LENGTH)
  // Square pixels and equal physical scale along the two orthogonal axes.
  const f2 = (A[0]**2+A[1]**2-B[0]**2-B[1]**2)/(B[2]**2-A[2]**2)
  const f = Math.sqrt(f2)
  const scale = Math.hypot(B[0],B[1],f*B[2])
  if (!(f>100 && f<10000) || B[2]>=0 || Math.abs(A[0]*B[0]+A[1]*B[1]+f2*A[2]*B[2])>.2*scale**2) return
  // The upward normal is the cross product of the calibrated axes.
  const D = [f*(B[1]*A[2]-B[2]*A[1])/scale, f*(B[2]*A[0]-B[0]*A[2])/scale,
    (B[0]*A[1]-B[1]*A[0])/scale/f]
  // One view cannot recover depth independently. Use the player's feet only
  // as a depth prior, allowing a forward reach, and intersect the ball's ray
  // with that vertical plane to obtain the lateral contact and its height.
  const depth = v*LENGTH + (near ? -1 : 1)*(serve ? .7 : .35)
  const ray = (axis:number[]):Point => [axis[0]-(x-CX)*axis[2],axis[1]-(y-CY)*axis[2]]
  const [dx,dy] = ray(B)
  const [lateral,height] = solve(ray(A),ray(D),[x-p0[0]-dx*depth,y-p0[1]-dy*depth])
  if (!(height>=(serve ? 1.6 : .05) && height<=3.7 && Math.abs(lateral-u*WIDTH)<=2.1)) return
  const origin:Point = [lateral/WIDTH,depth/LENGTH]
  const project = (X:number,Y:number,Z:number):Point => {
    const w = 1+A[2]*X+B[2]*Y+D[2]*Z
    return [CX+(p0[0]-CX+A[0]*X+B[0]*Y+D[0]*Z)/w, CY+(p0[1]-CY+A[1]*X+B[1]*Y+D[1]*Z)/w]
  }
  return {origin,lateral,depth,height,project,q}
}

export function contactOrigin(r:Result,hit:EventData):Point|undefined {
  return contact(r,hit)?.origin
}

/** Estimated mean horizontal speed to first bounce, in km/h. */
export function estimateFlight(r:Result,hit:EventData,bounce:EventData):{speed:number,origin:Point}|undefined {
  if (bounce.kind!=='bounce' || !point(bounce.court_uv) || bounce.shot_id!==hit.id) return
  const dt = bounce.time_s-hit.time_s, frames = bounce.frame-hit.frame
  if (!(dt>=.12 && dt<=3 && r.fps>0 && frames>=3 && Math.abs(dt*r.fps-frames)<=1)) return
  if (!r.positions || hit.frame<0 || bounce.frame>=r.positions.length) return
  if (r.rallies?.length && !r.rallies.some(s=>s.start<=hit.time_s && s.end>bounce.time_s)) return
  if (r.events.some(e=>e.frame>hit.frame && e.frame<bounce.frame && e.id!==hit.id && e.id!==bounce.id)) return
  const c = contact(r,hit), end = court(r,bounce.frame)
  if (!c || !end) return
  const {origin,lateral,depth,height,project,q} = c
  const tolerance = .15*distance(q[0],q[1])
  if (q.some((p,i)=>distance(p,end[i])>tolerance)) return
  const [u,v] = bounce.court_uv
  const dx = u*WIDTH-lateral, dy = v*LENGTH-depth
  const speed = Math.hypot(dx,dy)*3.6/dt
  if (!(speed>=5 && speed<=260) || Math.abs(u-.5)>1.5 || Math.abs(v-.5)>1 || (hit.side==='near' ? dy>=0 : dy<=0)) return

  // Check the intermediate ball pixels against a broad ballistic arc.
  // Allow modest horizontal deceleration and partial occlusion; the arc
  // only rejects implausible links, it does not add observations or speed.
  let matched = 0, moving = false, first:Point|undefined
  const landing = project(u*WIDTH,v*LENGTH,0)
  if (point(bounce.image_xy) && distance(bounce.image_xy,landing)>tolerance) return
  for (let i=1;i<frames;i++) {
    const p = r.positions[hit.frame+i]
    if (!point(p)) continue
    const t = i/frames, s = t+.18*t*(1-t)
    const predicted = project(lateral+dx*s,depth+dy*s,height*(1-t)+4.905*dt**2*t*(1-t))
    if (distance(p,predicted)<=tolerance) {
      matched++
      first ??= p
      if (distance(p,first)>3) moving = true
    }
  }
  if (!moving || matched<Math.max(2,(frames-1)/2)) return
  return {origin,speed:Math.round(speed)}
}
