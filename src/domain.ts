import type {Point, Side, EventData, Result, Rally, Personal, Shot, Movement} from './types'
import {serveAttempts} from './serveAttempt.ts'
import {performanceFor} from './performance.ts'

// Distribute leftover tenths to the largest remainders so a chart totals 100%.
export function shares(counts:number[]){
  const total=counts.reduce((sum,n)=>sum+n,0)
  if(!total)return counts.map(()=>undefined)
  const units=counts.map(n=>Math.floor(n*1000/total))
  const left=1000-units.reduce((sum,n)=>sum+n,0)
  const order=counts.map((n,i)=>({i,remainder:(n*1000)%total})).sort((a,b)=>b.remainder-a.remainder)
  for(const {i} of order.slice(0,left))units[i]++
  return units.map(n=>n/10)
}

export function zoneShares(counts:number[]){
  return counts.reduce((a,b)=>a+b,0)<2 ? counts.map(()=>undefined) : shares(counts)
}

export function clock(t:number, long=false) {
  const s=Math.max(0,Math.floor(t||0))
  const parts=[Math.floor(s/60)%60,s%60]
  if(long||s>=3600) parts.unshift(Math.floor(s/3600))
  return parts.map(x=>String(x).padStart(2,'0')).join(':')
}
export function dateLabel(t:string,short=false) {
  const d=new Date(t)
  return [d.getFullYear(),d.getMonth()+1,d.getDate()].slice(short?1:0).map(n=>String(n).padStart(2,'0')).join('.')
}
export function reviewed(r:Result) {
  const edits=new Map(r.edits?.map(e=>[e.id,e]))
  const events:EventData[]=[]
  for(const raw of r.events){
    const edit=edits.get(raw.id)
    if(!edit){events.push(raw); continue}
    if(edit.kind==='deleted')continue
    const {id,time_s,frame,image_xy}=raw
    events.push({id,time_s,frame,image_xy,kind:edit.kind,
      ...(edit.kind==='hit'?{...(raw.kind==='hit'&&raw.side===edit.side?raw:{}),side:edit.side,verdict:edit.verdict,
        stroke:edit.stroke==='unknown'?undefined:edit.stroke??(raw.side===edit.side?raw.stroke:undefined)}:{court_uv:edit.court_uv,shot_id:raw.shot_id})})
  }
  for(const edit of edits.values())if(edit.frame!=null&&edit.kind==='hit'&&edit.side){
    events.push({id:edit.id,frame:edit.frame,time_s:edit.frame/r.fps,side:edit.side,kind:'hit',verdict:edit.verdict,
      stroke:edit.stroke==='unknown'?undefined:edit.stroke})
  }
  events.sort((a,b)=>a.time_s-b.time_s)
  return r.vision==='contact-review-mix'?serveAttempts(r,events):events
}
export function recognitionNote(r:Result){
  const hits=reviewed(r).filter(e=>e.kind==='hit')
  if(!hits.length)return {text:'全片未识别到击球。可回看完整录像。'}
  const side=hits[0].side
  if(hits.length>1&&(!side||hits.some(e=>e.side!==side)||hits.every(e=>e.stroke==='serve')))return
  const who=side==='near'?'近端':side==='far'?'远端':''
  return {text:'全片仅识别到'+who+' '+hits.length+' 拍，可能有遗漏。',time:hits[0].time_s,side}
}
export function splitAt(duration:number,marks:number[],events:EventData[]):Rally[]{
  const times=[0,...new Set(marks.filter(t=>t>0&&t<duration).sort((a,b)=>a-b)),duration]
  return times.slice(1).map((end,i)=>({start:times[i],end,
    count:events.filter(e=>e.time_s>=times[i]&&e.time_s<end&&e.kind==='hit').length,complete:true}))
}
export function segments(r:Result, marks:number[]):Rally[]{
  if(!r.rallies?.length)return splitAt(r.duration,marks,reviewed(r))
  if(!r.edits?.length)return r.rallies
  const hits=reviewed(r).filter(e=>e.kind==='hit')
  return r.rallies.map(part=>({...part,count:hits.filter(e=>e.time_s>=part.start&&e.time_s<part.end).length}))
}
export function playWindow(r:Result,t:number){
  const current=r.rallies?.find(v=>v.start<=t&&v.end>t)
  return {at:Math.max(current?.start??0,t-.65),end:Math.min(current?.end??r.duration,t+1.55)}
}
// Only for the UI's fallback pairing of adjacent, unlinked marks.
// Do not infer a personal landing across a second or more of missing ball positions.
function hasTrackingGap(r:Result,hit:EventData,bounce:EventData){
  if(!r.positions?.length||!r.fps)return false
  let missing=0
  for(let i=hit.frame+1;i<bounce.frame&&i<r.positions.length;i++){
    if(r.positions[i]==null&&++missing>=r.fps)return true
  }
  return false
}
export function movement(r:Result, side:Side):Movement {
  const distance=r.distance?.[side], tracked=r.tracked_seconds?.[side], active=r.active_seconds?.[side]
  if(r.calibration==='estimated'||distance==null||!Number.isFinite(distance)||distance<0)return {}
  // Time fields are rounded to milliseconds in the video worker.
  if(tracked==null||!(tracked>0&&tracked<=r.duration+.001))return {distance}
  if(active==null||!(active>=0&&active<=tracked))return {distance,tracked}
  return {distance,tracked,active}
}
export function validWeight(kg:number){
  return Number.isFinite(kg)&&kg>=20&&kg<=300&&Number.isInteger(kg*10)
}
// 2024 Adult Compendium 15690, tennis singles. Gross kcal, including resting expenditure.
export function calories(activeSeconds:number|undefined,kg:number){
  if(activeSeconds==null||!Number.isFinite(activeSeconds)||activeSeconds<0||!validWeight(kg))return
  return 8 * 3.5 * kg * activeSeconds / 12000
}
// Distance towards the net, measured from this side's baseline in court lengths.
export function fromBaseline(y:number,side:Side){return side==='near'?1-y:y}

export function personal(r:Result, side:Side):Personal{
  const events=reviewed(r), shots:Shot[]=[]
  const estimatedStats=r.vision==='contact-review-mix'
  const linked=new Map<string,EventData>()
  const changedIds=new Set(r.edits?.map(e=>e.id))
  const changedLandings=new Set(r.events.filter(e=>e.shot_id&&changedIds.has(e.id)).map(e=>e.shot_id))
  for(const e of events) if(e.kind==='bounce'&&e.shot_id&&!linked.has(e.shot_id))linked.set(e.shot_id,e)
  events.forEach((e,i)=>{
    if(e.kind!=='hit'||e.side!==side)return
    const end=r.rallies?.find(v=>v.start<=e.time_s&&v.end>e.time_s)?.end??r.duration
    const link=linked.get(e.id)
    const changed=changedLandings.has(e.id)
    const next=events[i+1]
    let candidate:Point|undefined
    if(link){
      if(link.time_s>e.time_s&&link.time_s<end)candidate=link.court_uv
    }else if(!changed){
      candidate=e.landing_uv
      // Unlinked bounces in a paired report belong to replay only.
      if(!candidate&&!r.landing_links&&next?.kind==='bounce'&&!next.shot_id&&
         next.time_s>e.time_s&&next.time_s<end&&!hasTrackingGap(r,e,next))candidate=next.court_uv
    }
    const landing=candidate&&fromBaseline(candidate[1],side)>=.5?candidate:undefined
    const path=landing?(!changed&&e.path_uv?e.path_uv:e.hit_uv?[e.hit_uv,landing]:undefined):undefined
    const shot:Shot={id:e.id,time:e.time_s,stroke:e.stroke,speed:e.speed,zone:e.zone,direction:e.direction,
      success:e.success,hit:e.hit_uv,landing,path}
    shots.push(estimatedStats?performanceFor(r,events,i,end,shot,changed):shot)
  })
  const rallyLengths=r.rallies?.length?segments(r,[]).filter(a=>a.complete!==false).map(a=>a.count):[]
  return {duration:r.duration,shots,side,rallyLengths,...(estimatedStats?{estimatedStats}:{}),...(r.multi?{multi:true}:{}),...movement(r,side)}
}
export function coaching(p:Personal){
  const all=p.shots
  if(all.length<2)return {tag:null,title:'暂不评估技术表现',
    fact:all.length?'只识别到你的 1 次击球，无法判断技术短板。':'暂未识别到你的击球。',drill:'',time:all[0]?.time}
  const groups=([['backhand','反手'],['forehand','正手'],['serve','发球']] as const).map(([key,tag])=>{
    const valid=all.filter(s=>s.stroke===key&&s.success!==undefined)
    const missed=valid.filter(s=>!s.success)
    return {tag,valid,missed,ratio:missed.length/valid.length}
  }).filter(g=>g.valid.length>=5&&g.ratio>=0.3).sort((a,b)=>b.ratio-a.ratio)
  if(groups.length){
    const {tag,valid,missed}=groups[0]
    return {tag,title:tag+'稳定性',fact:'本次有结果的 '+valid.length+' 次'+tag+'中，'+missed.length+' 次未成功。', time:missed[0].time,
      drill:tag==='发球'?'选定一个发球区，先用舒适的速度连续发 10 球，记下进区数，再换区重复。':'请球友连续喂 10 个'+tag+'球，先瞄准对角场地中间，记录连续打进目标区的次数，再逐渐加快节奏。'}
  }
  const valid=all.filter(s=>s.landing)
  const center=valid.filter(s=>Math.abs(s.landing![0]-.5)<=1/6)
  if(valid.length>=5&&center.length/valid.length>=.6)return {tag:'落点控制',title:'尝试把落点拉开',fact:'能定位的 '+valid.length+' 个落点里，'+center.length+' 个集中在中路。',time:center[0].time,drill:'选左右两个目标区，各打 10 球。先稳定命中同一侧，再交替改变方向。'}
  const shallow=valid.filter(s=>fromBaseline(s.landing![1],p.side)<=.77)
  if(valid.length>=5&&shallow.length/valid.length>=.6)return {tag:'底线',title:'给回球多一点深度',time:shallow[0].time,
    fact:'能定位的 '+valid.length+' 个落点里，'+shallow.length+' 个落在对方发球区内。',drill:'练习底线对拉时，把目标定在对方发球线和底线之间。每组打 10 球，记录有几球落在这一区域。'}
  if(valid.length<5)return {tag:null,title:'暂不评估落点表现',fact:'本次定位到 '+valid.length+' 个落点，暂时无法判断专项短板。',drill:'',time:valid[0]?.time}
  return {tag:null,title:'本次落点分布',fact:'本次定位到 '+valid.length+' 个落点，中路有 '+center.length+' 个。暂无明显集中的薄弱项。',drill:'下次尝试固定目标区连续对拉，对比两次训练的落点分布。',time:valid[0]?.time}
}
