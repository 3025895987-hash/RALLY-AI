import type {EventData,Point,Result} from './types.ts'

const valid = (p?:Point|null):p is Point => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1])
const sub = (p:Point,q:Point):Point => [p[0]-q[0],p[1]-q[1]]
const det = (a:Point,b:Point) => a[0]*b[1]-a[1]*b[0]
const length = (p:Point) => Math.hypot(...p)

// Project v=1/2 with the court homography. The image midpoint between
// baselines is generally several ball diameters away from the actual net.
function netPlane(q:Point[]) {
  if (q.length!==4 || !q.every(valid)) return
  const [a,b,c,d]=q
  const edges=q.map((p,i)=>sub(q[(i+1)%4],p))
  if (edges.some((p,i)=>det(p,edges[(i+1)%4])<1)) return
  const e=sub(b,c), f=sub(d,c), k=sub(sub(a,b),sub(d,c))
  const g=det(k,f)/det(e,f), h=det(e,k)/det(e,f)
  const middle=(p:Point,t:Point,w:number):Point=>[
    (p[0]*w+t[0]*(w+h))/(2*w+h),(p[1]*w+t[1]*(w+h))/(2*w+h),
  ]
  const left=middle(a,d,1), right=middle(b,c,1+g)
  const axis=sub(right,left), width=length(axis)
  if (!(width>=80 && axis[0]>.95*width && h<=.05 && h>-.9 && Math.abs(g)<.2)) return
  // Use the projected singles width as a local scale. These are image
  // offsets at net depth, not a reconstructed 3D position of the ball.
  const scale=8.23/(width*width)
  function project(p:Point):Point {
    const delta=sub(p,left)
    return [(axis[0]*delta[0]+axis[1]*delta[1])*scale-8.23/2,det(axis,delta)*scale]
  }
  return {width,project}
}

function stoppedAtNet(track:Point[],i:number,fps:number,near:boolean) {
  const [x,y]=track[i]
  // Require a strike into the mesh, leaving a margin below the tape.
  if (Math.abs(x)>4.6 || y<-.84 || y>-.22) return false
  const before=Math.max(3,Math.round(fps*.12)), after=Math.max(2,Math.round(fps*.08))
  if (i<before || i+after>=track.length) return false
  const sign=near?1:-1, incoming=sub(track[i],track[i-before])
  const advance=-sign*incoming[1]
  if (advance<.45 || advance*fps/before<3.5) return false
  // A smooth apex, a single bad pixel or an abrupt track swap is not a strike.
  for (let j=i-before+1;j<=i;j++) {
    const step=sub(track[j],track[j-1])
    if (-sign*step[1]<.3*advance/before || length(step)>2*length(incoming)/before) return false
  }
  const approach=sign*(track[i-1][1]-y)
  const departure=sign*(y-track[i+1][1])
  if (approach<.65*advance/before || departure>.55*approach) return false
  const outgoing=sub(track[i+after],track[i])
  const ratio=length(outgoing)*before/(length(incoming)*after)
  const reversed=sign*outgoing[1]>.06
  if (ratio>(reversed ? .85 : .45) || Math.abs(outgoing[0])>.2) return false

  // After a collision the ball must fall at the net on the hitter's side.
  // On the far side the projected fall is also the direction of a legal
  // crossing, so require a visible rebound or stop before the net base.
  let ground=-1, confirmed=false
  const limit=Math.min(track.length,i+1+Math.ceil(.75*fps))
  for (let j=i+1;j<limit;j++) {
    const [u,v]=track[j]
    if (Math.abs(u-x)>.8 || v<-.91 || v<y-.2 || v>(near ? .7 : .015)) return false
    if (length(sub(track[j],track[j-1]))>8/fps+.05) return false
    if (ground>=0 && j-ground>=Math.max(2,.08*fps)) {
      const drop=track[ground][1]-v
      if (drop>=.07 || (drop>=-.025 && j-ground>=.14*fps)) confirmed=true
    }
    if (v-y>=(near ? .25 : .18) && v>=(near ? .045 : -.18) && (ground<0 || v>track[ground][1]+.025)) ground=j
  }
  return ground>=0 && (near||confirmed) && (limit-1-i)/fps>=.16
}

// A near-side ball can vanish against the mesh. Do not infer a collision
// from the gap: require a second, sustained observation of the ball settling
// at the same part of the net and rolling back onto the near court.
function settledOnNearSide(track:Point[],tail:(Point|null)[],fps:number) {
  const window=Math.ceil(.24*fps)
  if (track.length<=window || track[0][1]<.3) return false
  let i=0
  for (let j=1;j<track.length;j++) if (track[j][1]<track[i][1]) i=j
  const [x,y]=track[i]
  if (i<window || Math.abs(x)>4.5 || y<-.86 || y>-.4 || track.length-1-i>.2*fps) return false
  const delta=sub(track[i-window],track[i])
  if (delta[1]<.29 || length(delta)<.68) return false
  for (let j=i-window+1;j<=i;j++) {
    if (track[j][1]>track[j-1][1]+.045 || length(sub(track[j],track[j-1]))>.5) return false
  }
  let gap=0, run=0, first:Point|undefined
  for (let j=i+1;j<tail.length;j++) {
    const p=tail[j]
    if (!p) {
      if (++gap>.42*fps) return false
      run=0
      first=undefined
      continue
    }
    gap=0
    if (Math.abs(p[0]-x)>.55 || p[1]<y-.06 || p[1]>.3) return false
    if (p[1]<-.32) continue
    if (!first) {
      if (j-i>.7*fps || p[1]>-.1) return false
      first=p
    }
    if (Math.abs(p[0]-first[0])>.2 || p[1]<first[1]-.065) return false
    if (++run>=.4*fps && p[1]>.035 && p[1]-first[1]>.15) return true
  }
  return false
}

/** True only for a supported net fault. False includes inconclusive flights.
 *  end is exclusive: pixels from a following contact or clip are not evidence. */
export function netFault(r:Result,hit:EventData,end:number):boolean {
  const {fps,positions}=r
  if (hit.kind!=='hit' || !hit.side || !positions || !(fps>=12 && fps<=240) ||
      !Number.isInteger(hit.frame) || hit.frame<0 || !Number.isFinite(end) || end<=hit.time_s ||
      !['manual','auto'].includes(r.calibration)) return false
  const part=r.rallies?.find(s=>s.start<=hit.time_s && s.end>hit.time_s)
  if (r.rallies?.length && !part) return false
  const q=r.court_frames?.[hit.frame]??(r.multi?undefined:r.corners)
  const net=q&&netPlane(q)
  if (!net || !q) return false
  const stop=Math.min(positions.length,Math.ceil(Math.min(end,part?.end??end,hit.time_s+2.5)*fps-1e-7))
  const track:Point[]=[], tail:(Point|null)[]=[]
  for (let frame=hit.frame;frame<stop;frame++) {
    const corners=r.court_frames?.[frame]
    if (corners && (corners.length!==4 || corners.some((p,j)=>!valid(p)||length(sub(p,q[j]))>.02*net.width))) return false
    const p=positions[frame]
    if (!valid(p) && !tail.length && frame-hit.frame<.08*fps) continue
    const pixel=valid(p)?net.project(p):null
    if (pixel && track.length===tail.length) track.push(pixel)
    tail.push(pixel)
  }
  const near=hit.side==='near'
  return track.some((_,i)=>stoppedAtNet(track,i,fps,near)) ||
    (near && tail.length>track.length && settledOnNearSide(track,tail,fps))
}
