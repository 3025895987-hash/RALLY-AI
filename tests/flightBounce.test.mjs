import {test} from 'node:test'
import assert from 'node:assert/strict'
import {flightBounce} from '../src/flightBounce.ts'

const corners=[[220,100],[420,100],[470,280],[170,280]]
function fixture(side='near',u=.62,v=.2) {
  const x=320+(u-.5)*200/(1-v/3), y=100+120*v/(1-v/3)
  const ys=side==='near'
    ? [108,79,51,28,8,-9,-20,-27,-30,-29,-25,-20,-13,-7,0].map(d=>y+d)
    : Array.from({length:15},(_,i)=>60+(y-60)*(i/14)**1.45)
  const positions=[...ys,y-6,y-11,y-15,y-18].map((h,i)=>[x+(i-14)*2,h])
  const hit={id:'terminal',kind:'hit',side,frame:0,time_s:0}
  const end=positions.length/25
  const r={positions,fps:25,corners,calibration:'auto',duration:end,events:[hit]}
  return {r,hit,end}
}

test('末拍有清晰反弹时恢复对侧落点，保留界外横纵坐标',()=>{
  for (const [side,u,v] of [['near',.62,.2],['near',-.14,-.08],['far',.5,.83],['far',1.09,1.08]]) {
    const {r,hit,end}=fixture(side,u,v)
    const before=JSON.stringify(r)
    const p=flightBounce(r,hit,end)
    assert.ok(p && Math.abs(p[0]-u)<1e-6 && Math.abs(p[1]-v)<1e-6)
    assert.equal(JSON.stringify(r),before)
  }
})

test('首落地已有记录或对方已击球时不重复推断，下一次同侧发球除外',()=>{
  const {r,hit,end}=fixture()
  for (const e of [
    {kind:'bounce',time_s:.56,shot_id:hit.id},
    {kind:'bounce',time_s:end},
    {kind:'hit',time_s:end,side:'far'},
    {kind:'hit',time_s:.44,side:'near'},
  ]) assert.equal(flightBounce({...r,events:[hit,e]},hit,end),undefined)
  const serve={kind:'hit',time_s:end,side:'near',stroke:'serve'}
  assert.ok(flightBounce({...r,events:[hit,serve]},hit,end))
  assert.equal(flightBounce(r,{...hit,landing_uv:[.4,.3]},end),undefined)
})

test('网前、方向矛盾、拍面附近折返和横向反向时不认作反弹',()=>{
  const {r,hit,end}=fixture()
  const net=fixture('near',.45,.46)
  assert.equal(flightBounce(net.r,net.hit,end),undefined)
  assert.equal(flightBounce(r,{...hit,side:'far'},end),undefined)
  const racket_frames={14:[[r.positions[14]]]}
  assert.equal(flightBounce({...r,racket_frames},hit,end),undefined)
  const positions=r.positions.map(([x,y],i)=>[i<=14?x:x-(i-14)*6,y])
  assert.equal(flightBounce({...r,positions},hit,end),undefined)
})

test('弧顶、丢球、末尾不足、遮挡和切镜不推算落点',()=>{
  const {r,hit,end}=fixture()
  for (const frame of [1,10,14,16]) {
    const positions=r.positions.slice()
    positions[frame]=null
    assert.equal(flightBounce({...r,positions},hit,end),undefined)
  }
  assert.equal(flightBounce(r,hit,11/25),undefined)
  assert.equal(flightBounce(r,hit,17/25),undefined)
  assert.equal(flightBounce({...r,calibration:'estimated'},hit,end),undefined)
  const clip={...r,multi:true,corners:[],court_frames:{0:corners},rallies:[{start:0,end}]}
  assert.ok(flightBounce(clip,hit,end))
  assert.equal(flightBounce({...clip,rallies:[{start:0,end:.56},{start:.56,end}]},hit,end),undefined)
  const court_frames={0:corners,13:corners.map(([x,y])=>[x+50,y])}
  assert.equal(flightBounce({...clip,court_frames},hit,end),undefined)
})
