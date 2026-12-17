import type {EventData, Fault, Point, Result, Shot, Side} from './types.ts'
import {netFault} from './netFault.ts'
import {flightBounce} from './flightBounce.ts'
import {contactOrigin, estimateFlight} from './flight.ts'

const WIDTH = 8.23, LENGTH = 23.77, BOX_DEPTH = 6.40
const valid = (p?:Point|null):p is Point => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1])
const depth = (v:number, side:Side) => side==='near' ? 1-v : v

function servingSide([u]:Point, side:Side) {
  if(Math.abs(u-.5)<.025)return
  return (side==='near'?u:1-u)<.5 ? 'left' : 'right'
}

// Test singles lines and, for serves, the service line and centre line.
// The signed clearance is negative outside the intended court.
function target([u,v]:Point, side:Side, shot:Shot) {
  const serve=shot.stroke==='serve'
  const beyondNet=(depth(v,side)-.5)*LENGTH
  const sideline=Math.min(u,1-u)*WIDTH
  const back=(serve?BOX_DEPTH:LENGTH/2)-beyondNet
  if(sideline<0)return {margin:sideline,fault:'wide' as const}
  if(back<0)return {margin:back,fault:serve?'serveLong' as const:'long' as const}
  if(!serve)return {margin:Math.min(sideline,back)}
  if(!shot.zone)return
  const across=(side==='near'?u:1-u)-.5
  const centre=(shot.zone==='left'?across:-across)*WIDTH
  if(centre<0)return {margin:centre,fault:'wrongBox' as const}
  return {margin:Math.min(sideline,back,centre)}
}

function fail(shot:Shot, fault:Fault, outcome:Shot['outcome']='landing') {
  shot.success=false
  shot.fault=fault
  shot.outcome=outcome
  return shot
}

// Count evidence of a return, never invent an intervening bounce, direction or speed.
function returned(r:Result, hit:EventData, next:EventData) {
  if(next.kind!=='hit'||!next.side||next.side===hit.side||next.stroke==='serve'||
     !valid(next.hit_uv)||!valid(next.image_xy)||!valid(hit.image_xy))return false
  const dt=next.time_s-hit.time_s
  const v=depth(next.hit_uv[1],next.side)
  if(dt<.18||dt>2.2||v<.12||v>=.5||next.frame<=hit.frame||
     !r.fps||Math.abs(dt*r.fps-(next.frame-hit.frame))>1||next.frame>=r.positions.length)return false
  let missing=0, tracked=0
  for(let i=hit.frame+1;i<next.frame;i++){
    if(valid(r.positions[i])){missing=0; tracked++}
    else if(++missing>=r.fps)return false
  }
  return tracked>=(next.frame-hit.frame)*.45
}

// A turn hidden by the player can resemble a volley. It affects both sides
// if the preceding shot relies on this contact as its only evidence.
function obscured(r:Result, hit:EventData){
  return hit.estimated&&!valid(r.positions[hit.frame])&&!r.racket_frames?.[hit.frame]?.length&&
    !r.edits?.some(e=>e.id===hit.id)
}

// Some older reports leave own-side bounces unlinked by design. Do not
// associate a loose ball across an occlusion or with an unrelated contact.
function followsHit(r:Result,hit:EventData,bounce:EventData,end:number) {
  const frames=bounce.frame-hit.frame, dt=bounce.time_s-hit.time_s
  if(dt<.1||dt>2.5||frames<3||Math.abs(dt*r.fps-frames)>1)return false
  if(bounce.shot_id)return bounce.shot_id===hit.id
  if(bounce.frame>=r.positions.length||!valid(bounce.image_xy)||!valid(hit.image_xy)||
     !hit.side||!valid(hit.hit_uv)||!valid(bounce.court_uv))return false
  // A ball returning to the player's feet, or a stationary spare ball,
  // is not reliable evidence of a failed strike.
  if(depth(bounce.court_uv[1],hit.side)-depth(hit.hit_uv[1],hit.side)<.12)return false
  const path=r.positions.slice(hit.frame,bounce.frame+1)
  const last=path.at(-1)
  if(!valid(last)||Math.hypot(last[0]-bounce.image_xy[0],last[1]-bounce.image_xy[1])>12)return false
  if(path.filter(valid).length<path.length*.75)return false
  let gap=0
  for(const p of path){
    if(valid(p))gap=0
    else if(++gap>r.fps*.12)return false
  }
  const earlier=path.at(-1-Math.max(2,Math.round(r.fps*.10)))
  if(!valid(earlier)||last[1]-earlier[1]<4)return false
  const after=bounce.frame+Math.max(2,Math.round(r.fps*.12))
  if(after>=end*r.fps)return false
  const departure=r.positions[after]
  if(!valid(departure)||Math.hypot(last[0]-departure[0],last[1]-departure[1])<5)return false
  return Math.hypot(last[0]-hit.image_xy[0],last[1]-hit.image_xy[1])>18
}

function classifyLanding(shot:Shot, point:Point, side:Side, answered:boolean, reviewed:boolean, inferred=false) {
  const call=target(point,side,shot)
  const source=inferred?'trajectory':'landing'
  if(!call)shot.outcome='zone'
  else if(!reviewed && call.fault && answered)shot.outcome='conflict'
  else if(!reviewed && Math.abs(call.margin)<(inferred?.25:.10) && !answered)shot.outcome='close'
  else if(call.fault)return fail(shot,call.fault,source)
  else{
    shot.success=true
    shot.outcome=source
  }
  return shot
}

export function performanceFor(r:Result, events:EventData[], i:number, end:number, shot:Shot, changed:boolean) {
  const hit=events[i], side=hit.side
  if(!side)return shot
  const next=events[i+1]?.time_s<end ? events[i+1] : undefined
  const serve=shot.stroke==='serve'
  if(serve&&valid(hit.hit_uv))shot.zone??=servingSide(hit.hit_uv,side)
  // An explicit review wins even on a new manually added contact.
  if(hit.verdict){
    shot.outcome='manual'
    shot.success=hit.verdict==='unknown'?undefined:hit.verdict==='in'
    if(hit.verdict==='net'||hit.verdict==='out')shot.fault=hit.verdict
    if(hit.verdict==='net'){
      shot.landing=undefined
      shot.path=undefined
      shot.speed=undefined
      shot.direction=undefined
      return shot
    }
  }
  if(r.calibration==='estimated'||(next&&next.time_s<=hit.time_s))return shot
  const bounce=next?.kind==='bounce'?next:undefined
  const linked=bounce?.shot_id===hit.id
  const reply=events[i+2]
  const answered=!!(reply?.kind==='hit'&&reply.side&&reply.side!==side&&reply.stroke!=='serve'&&
    reply.time_s<end&&bounce&&reply.time_s>bounce.time_s&&reply.time_s-bounce.time_s<1.5)
  // A ball hitting the mesh may look like a bounce on the opposite court.
  // Check the rest of its motion before accepting a detector-estimated drop.
  const ownDrop=bounce?.court_uv&&depth(bounce.court_uv[1],side)<=.5
  const stop=Math.min(end,(bounce?reply:next)?.time_s??end)
  if(!hit.verdict&&!changed&&shot.success==null&&!answered&&
     (!bounce||ownDrop||bounce.estimated)&&(!bounce?.shot_id||linked)&&
     (!next?.side||next.side===side||next.stroke==='serve'||next.time_s-hit.time_s>2.5)&&
     netFault(r,hit,stop)){
    shot.landing=undefined
    shot.path=undefined
    return fail(shot,'net','trajectory')
  }
  if(obscured(r,hit)&&!changed&&!hit.verdict){
    if(shot.success==null)shot.outcome='contact'
    return shot
  }
  const paired=linked&&valid(shot.landing)
  if(paired&&bounce){
    const flight=estimateFlight(r,hit,bounce)
    shot.speed??=flight?.speed
    if(!serve&&!shot.direction){
      const origin=flight?.origin??contactOrigin(r,hit)
      if(origin){
        const x=origin[0], u=shot.landing![0]
        shot.direction=(x-.5)*(u-.5)<0&&Math.abs(x-u)*WIDTH>1.5?'cross':'line'
      }
    }
  }
  if(hit.verdict||shot.success!=null)return shot
  // An intentionally removed landing must not reappear via trajectory recovery.
  if(changed&&!linked)return shot
  if(bounce?.shot_id&&!linked)return shot
  if(bounce&&valid(bounce.court_uv)&&(paired||followsHit(r,hit,bounce,stop))){
    const d=depth(bounce.court_uv[1],side)
    if(d>.5)return classifyLanding(shot,bounce.court_uv,side,answered,changed)
    if(answered&&!changed){shot.outcome='conflict'; return shot}
    // The ball first bounced on the striker's half. It may have fallen
    // short without touching the net. Do not credit an opposite-side landing.
    if(!linked&&reply?.kind==='hit'&&reply.side===side&&reply.time_s-bounce.time_s<.45)return shot
    if(d<.5-.10/LENGTH||changed)return fail(shot,'short')
    shot.outcome='close'
    return shot
  }
  if(shot.landing||bounce)return shot
  if(!serve&&next&&returned(r,hit,next)){
    if(obscured(r,next))shot.outcome='reply'
    else{
      shot.success=true
      shot.outcome='return'
    }
    return shot
  }
  // A credible opposing contact contradicts a net fault. Silence, a missing
  // track or an edit alone does not imply either a fault or a successful shot.
  if(next&&next.side!==side&&next.stroke!=='serve')return shot
  const landing=flightBounce(r,hit,stop)
  if(landing&&depth(landing[1],side)>.5)return classifyLanding(shot,landing,side,false,false,true)
  return shot
}
