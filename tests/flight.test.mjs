import {test} from 'node:test'
import assert from 'node:assert/strict'
import {contactOrigin,estimateFlight} from '../src/flight.ts'

// Project a metric court and a ball with a known flight using a tilted camera.
const W=8.23, L=23.77
function pixel(x,y,z=0) {
  const s=Math.sin(.27), c=Math.cos(.27)
  const k=1150/(45-c*(y-L/2)-s*z)
  return [320+k*(x-W/2),180+k*(s*(y-L/2)-c*z)]
}
function fixture(near=false) {
  const corners=[pixel(0,0),pixel(W,0),pixel(W,L),pixel(0,L)]
  const x=5.5, y=near?L-.2:.3, z=near?1.2:2.8
  const bx=2.4, by=near?-1:17.4, dt=near?.92:.4, frame=Math.round(25*dt)
  const hit={id:'a',kind:'hit',frame:0,time_s:0,side:near?'near':'far',
    stroke:near?'forehand':'serve',image_xy:pixel(x,y,z),hit_uv:[4.7/W,(y+(near?.35:-.7))/L]}
  const bounce={id:'b',kind:'bounce',shot_id:'a',time_s:dt,frame,
    image_xy:pixel(bx,by),court_uv:[bx/W,by/L]}
  const positions=Array.from({length:frame+1},(_,i)=>{
    const t=i/frame
    return pixel(x+(bx-x)*t,y+(by-y)*t,z*(1-t)+4.905*dt*dt*t*(1-t))
  })
  const r={fps:25,calibration:'auto',positions,corners,events:[hit,bounce]}
  return {r,hit,bounce,x,y,speed:Math.round(Math.hypot(bx-x,by-y)*3.6/dt)}
}

test('发球和出界回球按触球至落地的水平距离计速，触球横坐标独立于双脚',()=>{
  for (const near of [false,true]) {
    const {r,hit,bounce,x,y,speed}=fixture(near)
    const result=estimateFlight(r,hit,bounce)
    assert.equal(result.speed,speed)
    assert.ok(Math.abs(result.origin[0]*W-x)<1e-6)
    assert.ok(Math.abs(result.origin[1]*L-y)<1e-6)
    assert.deepEqual(result.origin,contactOrigin(r,{...hit,hit_uv:[5/W,hit.hit_uv[1]]}))
  }
})

test('多段录像按帧使用场地，不跨镜头、跨击球或跨落点配对',()=>{
  const {r,hit,bounce,speed}=fixture()
  r.multi=true
  assert.equal(estimateFlight(r,hit,bounce),undefined)
  r.court_frames={0:r.corners,[bounce.frame]:r.corners}
  r.corners=[]
  assert.equal(estimateFlight(r,hit,bounce).speed,speed)
  assert.equal(estimateFlight({...r,rallies:[{start:0,end:.2},{start:.2,end:1}]},hit,bounce),undefined)
  const shifted=r.court_frames[0].map(([x,y])=>[x+80,y])
  assert.equal(estimateFlight({...r,court_frames:{0:r.court_frames[0],[bounce.frame]:shifted}},hit,bounce),undefined)
  assert.equal(estimateFlight(r,hit,{...bounce,shot_id:'other'}),undefined)
  for (const kind of ['bounce','hit']) {
    assert.equal(estimateFlight({...r,events:[hit,{id:'c',frame:3,kind},bounce]},hit,bounce),undefined)
  }
})

test('无法标定、缺站位、时间不符或轨迹无效时不填速度',()=>{
  const {r,hit,bounce,speed}=fixture()
  for (const patch of [{calibration:'estimated'},{corners:Array(4).fill([0,0])},
    {positions:r.positions.map(()=>null)},{positions:r.positions.map(()=>[320,130])},{fps:0}]) {
    assert.equal(estimateFlight({...r,...patch},hit,bounce),undefined)
  }
  for (const patch of [{hit_uv:undefined},{image_xy:undefined},{image_xy:[10,10]},{side:'near'}]) {
    assert.equal(estimateFlight(r,{...hit,...patch},bounce),undefined)
  }
  assert.equal(estimateFlight(r,hit,{...bounce,time_s:.9}),undefined)
  assert.equal(estimateFlight(r,hit,{...bounce,court_uv:[.6,1.6]}),undefined)
  r.positions[1]=null
  r.positions[2]=null
  assert.equal(estimateFlight(r,hit,bounce).speed,speed)
})
