import {test} from 'node:test'
import assert from 'node:assert/strict'
import {serveAttempts} from '../src/serveAttempt.ts'

const court=[[220,100],[420,100],[470,285],[170,285]]
const hit=(side='near',frame=5)=>({
  id:'hit-'+frame,kind:'hit',side,frame,time_s:frame/25,
  hit_uv:[.65,side==='near'?1:0],image_xy:side==='near'?[360,174]:[352,34],
})
const bounce=(frame,court_uv,shot_id)=>({id:'bounce-'+frame,kind:'bounce',frame,time_s:frame/25,court_uv,shot_id})
function report(events){
  const r={fps:25,duration:8,calibration:'auto',corners:court,multi:true,events,
    positions:Array(200).fill(null),court_frames:{},racket_frames:{},
    rallies:[{start:0,end:8,count:events.filter(e=>e.kind==='hit').length}]}
  for(const e of events){
    if(e.kind!=='hit')continue
    const [x,y]=e.image_xy
    r.court_frames[e.frame]=court
    r.racket_frames[e.frame]=[[[x,y-4],[x,y+4],[x,y+14],[x-3,y],[x+3,y]]]
    for(let j=0;j<=5;j++)r.positions[e.frame+j]=[x-6*j,y+(e.side==='near'?-5:13)*j]
  }
  return r
}
const detect=r=>serveAttempts(r,r.events).filter(e=>e.stroke==='serve').map(e=>e.id)

test('近远端发球均由触拍和出球判定，无落点、下网、宽出、长出、错区、未配对均不影响动作识别',()=>{
  for(const side of ['near','far']){
    const e=hit(side)
    for(const target of [null,[.2,.6],[-.1,.32],[.25,.12],[.8,.32],[.27,.32]]){
      const r=report([e])
      if(target){
        const [x,y]=target
        r.events.push(bounce(14,[x,side==='near'?y:1-y],x===.27?undefined:e.id))
      }
      const saved=structuredClone(r)
      assert.deepEqual(detect(r),[e.id])
      assert.deepEqual(r,saved)
    }
  }
})

test('同一镜头可连续发球，短时间内的重复触拍、对方接发和多拍回球不计发球',()=>{
  for(const side of ['near','far']){
    const other=side==='near'?'far':'near'
    const r=report([hit(side),hit(side,12),hit(side,90),bounce(99,[.2,.3]),hit(side,135),
      hit(other,154),bounce(163,[.4,.8]),hit(side,175)])
    assert.deepEqual(detect(r),['hit-5','hit-90','hit-135'])
    const consecutive=report([hit(side),hit(side,45),hit(side,85)])
    assert.deepEqual(detect(consecutive),['hit-5','hit-45','hit-85'])
  }
})

test('保留已标注和人工改判，输入中没有触拍事件时不新增发球',()=>{
  const r=report([{...hit(),stroke:'forehand'},hit('far',85),{...hit('near',165),stroke:'serve'}])
  r.edits=[{id:'hit-85',kind:'hit',side:'far',stroke:'unknown'}]
  delete r.racket_frames[165]
  const saved=structuredClone(r.events)
  assert.deepEqual(serveAttempts(r,r.events),saved)
  assert.deepEqual(serveAttempts(r,[]),[])
})

test('排除抛球、静止、低触点、离底线过远、反向出球、无有效拍面和来球反弹后的高压',()=>{
  for(const side of ['near','far']){
    const e=hit(side)
    for(const invalid of [r=>r.racket_frames={},r=>r.racket_frames[5][0][2][1]=0,
      r=>r.calibration='estimated',r=>r.court_frames={},r=>r.positions.fill(null),
      r=>r.positions.fill(e.image_xy),r=>r.events.unshift(bounce(2,[.3,.2])),
      r=>{for(let i=-4;i<=4;i++)r.positions[e.frame+i]=[e.image_xy[0],e.image_xy[1]+(side==='near'?-5:5)*i]},
      r=>{for(const p of r.positions)if(p)p[1]=2*e.image_xy[1]-p[1]}]){
      const r=report([e])
      invalid(r)
      assert.deepEqual(detect(r),[])
    }
    assert.deepEqual(detect(report([{...e,hit_uv:[.65,.45]}])),[])
    assert.deepEqual(detect(report([{...e,image_xy:[e.image_xy[0],e.image_xy[1]+55]}])),[])
  }
})

test('出球不跨切镜借用轨迹，新段不受上一段末拍影响，单机位可读固定标定',()=>{
  const r=report([hit(),hit('far',15)])
  r.rallies=[{start:0,end:.28,count:1},{start:.28,end:8,count:1}]
  assert.deepEqual(detect(r),['hit-15'])
  const fixed=report([hit('far',65)])
  assert.deepEqual(detect({...fixed,multi:false,rallies:undefined,court_frames:undefined}),['hit-65'])
})
