import type {EventData, Point, Result} from './types.ts'

const valid = (p?:Point|null):p is Point => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1])
type Segment = {start:number;end:number}

// Only the launch is relevant. Never follow the ball to a target, a bounce or
// a return. A toss or a stationary racket can also appear above the baseline.
function launched(r:Result, hit:EventData, contact:Point, width:number, part:Segment) {
  const stop=Math.min(r.positions.length,Math.round(part.end*r.fps),hit.frame+1+Math.ceil(.15*r.fps))
  let first:Point|undefined, last:Point|undefined, start=0, finish=0
  for(let i=hit.frame+1;i<stop;i++){
    const p=r.positions[i]
    if(!valid(p))continue
    if(!first){
      if(Math.hypot(p[0]-contact[0],p[1]-contact[1])>width*(.08+4*(i-hit.frame)/r.fps))return false
      first=p
      start=i
    }
    last=p
    finish=i
  }
  if(!first||!last||finish===start)return false
  const dx=(last[0]-first[0])/(finish-start), dy=(last[1]-first[1])/(finish-start)
  const distance=Math.hypot(dx,dy), speed=distance*r.fps/width
  // Reject an uninterrupted track passing the racket, for instance a toss.
  const span=Math.max(2,Math.round(.12*r.fps))
  const before=r.positions[hit.frame-span], at=r.positions[hit.frame]
  if(hit.frame-span>=Math.round(part.start*r.fps)&&valid(before)&&valid(at)){
    const vx=(at[0]-before[0])/span, vy=(at[1]-before[1])/span
    if(Math.hypot(dx-vx,dy-vy)<.3*distance)return false
  }
  // From the near end a wide serve can travel almost horizontally in the
  // image. From the far end the ball must travel down towards the camera.
  return speed>.22&&speed<5&&(hit.side==='near'?dy<=.2*distance:dy>.25*distance)
}

function baselineOverhead(r:Result, hit:EventData, part:Segment) {
  if(!hit.side||!valid(hit.hit_uv)||!valid(hit.image_xy)||hit.frame<0)return false
  const court=r.court_frames?.[hit.frame]??(r.multi?undefined:r.corners)
  if(!court||court.length!==4||!court.every(valid))return false
  const near=hit.side==='near', [u,v]=hit.hit_uv
  if(u<0||u>1||Math.abs(v-(near?1:0))>.075)return false
  const [a,b]=near?[court[3],court[2]]:[court[0],court[1]]
  const width=Math.hypot(b[0]-a[0],b[1]-a[1])
  const [x,y]=hit.image_xy
  const height=(a[1]+u*(b[1]-a[1])-y)/width
  if(!(width>0&&height>.25&&height<.52)||Math.abs(a[0]+u*(b[0]-a[0])-x)>.2*width)return false
  const contact=r.racket_frames?.[hit.frame]?.some(racket=>{
    // Stored landmarks are top, bottom, handle, left and right.
    if(racket.length===5&&(!valid(racket[2])||racket[2][1]<=y))return false
    return racket.some((p,i)=>i!==2&&valid(p)&&Math.hypot(p[0]-x,p[1]-y)<width*.065)
  })
  return contact&&launched(r,hit,hit.image_xy,width,part)
}

/** Classify saved contacts only. Preserve IDs, user decisions and event order. */
export function serveAttempts(r:Result, events:EventData[]):EventData[] {
  if(r.calibration==='estimated'||!(r.fps>0)||!r.positions?.length)return events
  const edited=new Set(r.edits?.map(e=>e.id))
  const parts=r.rallies?.length?r.rallies:[{start:0,end:r.duration}]
  let previousHit:EventData|undefined
  return events.map((hit,i)=>{
    if(hit.kind!=='hit')return hit
    const prior=previousHit
    previousHit=hit
    if(hit.stroke||edited.has(hit.id))return hit
    const part=parts.find(p=>p.start<=hit.time_s&&hit.time_s<p.end)
    if(!part)return hit
    // Separate repeated attempts by the same server from a return or a
    // mid-rally overhead. Only inspect preceding play in the same camera shot.
    const last=events[i-1]
    if(last&&last.time_s>=part.start){
      const sameServer=prior&&prior.time_s>=part.start&&prior.side===hit.side&&prior.stroke==='serve'
      if(prior&&prior.time_s>=part.start&&hit.time_s-prior.time_s<(sameServer?1.2:2.8))return hit
      if(!sameServer&&last.kind==='bounce'&&hit.time_s-last.time_s<1.2)return hit
    }
    if(!baselineOverhead(r,hit,part))return hit
    previousHit={...hit,stroke:'serve'}
    return previousHit
  })
}
