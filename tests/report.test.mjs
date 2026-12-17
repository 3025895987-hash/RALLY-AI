import {test} from 'node:test'
import assert from 'node:assert/strict'
import {personal, reviewed, splitAt, coaching, clock, playWindow, segments, shares, zoneShares, recognitionNote} from '../src/domain.ts'
test('图解与数据页共用百分比，零样本留空，有样本合计为 100%',()=>{
 assert.deepEqual(shares([5,1,2]),[62.5,12.5,25])
 assert.deepEqual(shares([0,0,0]),[undefined,undefined,undefined])
 for(let i=0;i<30;i++) for(let j=0;j<35;j++){
   const parts=shares([1,i,j])
   assert.equal(parts.reduce((n,v)=>n+Math.round(v*10),0),1000)
 }
})
const hit=(time_s,side)=>({kind:'hit',id:String(time_s),time_s,side})
const drop=(time_s,court_uv)=>({kind:'bounce',id:String(time_s),time_s,court_uv})
const clip={duration:3.57,events:[hit(.333,'near'),drop(1.2,[.38,.21]),hit(1.633,'far'),drop(2.5,[.3,.9]),hit(2.9,'near')]}
test('只有一个落点时保留回看时间，隐藏分布和没有依据的训练建议',()=>{
 const raw={duration:33.9,events:[drop(4.033,[.9,.3]),hit(4.367,'near'),drop(5.667,[.53,-.05]),drop(9.333,[.46,.26])]}
 const near=personal(raw,'near'),far=personal(raw,'far')
 assert.equal(recognitionNote(raw).time,4.367)
 assert.equal(recognitionNote(raw).side,'near')
 assert.equal(near.shots.length,1)
 assert.deepEqual(near.shots[0].landing,[.53,-.05])
 assert.equal(coaching(near).time,4.367)
 assert.equal(coaching(near).drill,'')
 assert.equal(coaching(far).time,undefined)
 assert.deepEqual(zoneShares([0,1,0]),[undefined,undefined,undefined])
 assert.deepEqual(zoneShares([0,0,0]),[undefined,undefined,undefined])
 assert.deepEqual(zoneShares([1,1,0]),[50,50,0])
 assert.deepEqual(zoneShares([0,2,0]),[0,100,0])
 assert.equal(recognitionNote({...raw,edits:[{id:'4.367',kind:'deleted'}]}).time,undefined)
 assert.equal(recognitionNote({...raw,edits:[{id:'4.033',kind:'hit',side:'far'}]}),undefined)
 assert.equal(recognitionNote(clip),undefined)
 assert.equal(recognitionNote({events:[hit(2,'near'),hit(6,'near')]}).side,'near')
})
test('切换个人只显示该球员的出球，截断的末拍不算失误',()=>{
 const me=personal(clip,'near'), opponent=personal(clip,'far')
 assert.equal(me.shots.length,2)
 assert.deepEqual(me.shots[0].landing,[.38,.21])
 assert.equal(me.shots[1].success,undefined)
 assert.equal(opponent.shots.length,1)
 assert.deepEqual(opponent.shots[0].landing,[.3,.9])
 assert.deepEqual(me.rallyLengths,[])
 assert.equal(coaching(me).tag,null)
})
test('切换远端保留录像中的左右、上下及完整球路',()=>{
 const path=[[.22,-.1],[.48,.55],[.8,1.03]]
 const far={...hit(.1,'far'),hit_uv:path[0],path_uv:path}
 const result={duration:1,events:[far,drop(.85,path[2])]}
 const shot=personal(result,'far').shots[0]
 assert.deepEqual(shot.hit,path[0])
 assert.deepEqual(shot.landing,path[2])
 assert.deepEqual(shot.path,path)
})
test('本方弹地留在回放里，不算自己的出球或出界',()=>{
 for(const side of ['near','far']){
  const p=[.3,side==='near'?.87:.13], foot=[.2,side==='near'?1.1:-.1]
  const events=[{...hit(.1,side),hit_uv:foot,path_uv:[foot,p]},drop(.22,p)]
  const r={duration:2,events}
  const shot=personal(r,side).shots[0]
  assert.equal(shot.landing,undefined)
  assert.equal(shot.path,undefined)
  assert.equal(reviewed(r).length,2)
 }
})
test('已做配对的报告仅使用对应的落地，手动修正后同步重画轨迹',()=>{
 const a={...hit(.2,'near'),hit_uv:[.15,1.12]}
 const loose=drop(.24,[.3,.2])
 const r={duration:2,landing_links:true,events:[a,loose]}
 assert.equal(personal(r,'near').shots[0].landing,undefined)
 const marked={...drop(.99,[.75,.15]),shot_id:a.id}
 const linked={...r,events:[{...a,path_uv:[a.hit_uv,marked.court_uv]},loose,marked]}
 assert.deepEqual(personal(linked,'near').shots[0].landing,marked.court_uv)
 const edit={id:marked.id,kind:'bounce',court_uv:[1.06,.25]}
 const edited=personal({...linked,edits:[edit]},'near').shots[0]
 assert.deepEqual(edited.path,[a.hit_uv,edit.court_uv])
 assert.equal(personal({...linked,edits:[{id:marked.id,kind:'deleted'}]},'near').shots[0].path,undefined)
 const split={...linked,rallies:splitAt(2,[.5],linked.events)}
 assert.equal(personal(split,'near').shots[0].landing,undefined)
})
test('不跨累计一秒的缺失轨迹猜落点，保留回放标记和明确关联',()=>{
 const a={...hit(4.4,'near'),frame:132}, b={...drop(14.04,[.12,.3]),frame:421}
 const positions=Array(500).fill([50,55])
 const r={duration:34,fps:30,events:[a,b],positions}
 positions.fill(null,140,155).fill(null,210,224)
 assert.deepEqual(personal(r,'near').shots[0].landing,b.court_uv)
 positions[224]=null
 assert.equal(personal(r,'near').shots[0].landing,undefined)
 assert.equal(reviewed(r).length,2)
 assert.deepEqual(personal({...r,events:[a,{...b,shot_id:a.id}]},'near').shots[0].landing,b.court_uv)
 assert.deepEqual(personal({...r,events:[{...a,landing_uv:[.2,.12]},b]},'near').shots[0].landing,[.2,.12])
})
test('同一事件只更正一次，保留后一次击球，可回到原判',()=>{
 const result={duration:4.6,events:[hit(2.25,'far'),hit(3.10,'near'),hit(3.55,'near'),drop(4.333,[.05,.13])]}
 const change={id:'3.1',kind:'bounce',court_uv:[.2,.8]}
 const next={...result,edits:[change,change]}
 assert.equal(personal(next,'near').shots.length,1)
 assert.equal(personal(next,'near').shots[0].time,3.55)
 assert.deepEqual(personal(next,'near').shots[0].landing,[.05,.13])
 assert.deepEqual(personal(next,'far').shots[0].landing,[.2,.8])
 assert.equal(reviewed(result).filter(e=>e.kind==='hit').length,3)
})
test('跨回合不能借用下一拍的落点，重复分割不能产生空片段',()=>{
 const r={...clip,events:[hit(1,'near'),drop(3,[.4,.4])],rallies:splitAt(3.57,[2,2,-1,88],clip.events)}
 assert.equal(r.rallies.length,2)
 assert.equal(personal(r,'near').shots[0].landing,undefined)
 assert.equal(clock(3600),'01:00:00')
})
test('教练建议有可查数据才推荐对应专项',()=>{
 const shots=Array.from({length:10},(_,i)=>({id:String(i),time:i,stroke:'backhand',success:i<3}))
 assert.equal(coaching({...personal(clip,'near'),shots}).tag,'反手')
})
test('点回放不越过回合切点，改判同步更新精选回合',()=>{
 const result={...clip,rallies:[{start:0,end:1.5,count:1},{start:1.5,end:3.57,count:2}],edits:[{id:'1.633',kind:'deleted'}]}
 assert.deepEqual(playWindow(result,1.633),{at:1.5,end:3.183})
 assert.equal(playWindow(result,1.2).end,1.5)
 assert.deepEqual(segments(result,[]).map(v=>v.count),[1,1])
 assert.equal(result.rallies[1].count,2)
})
test('修正已关联的落点后图解跟着变，撤销后恢复原点',()=>{
 const result={...clip,events:[{...hit(.3,'near'),landing_uv:[.1,.2]},{...drop(.9,[.1,.2]),shot_id:'0.3'}]}
 assert.deepEqual(personal({...result,edits:[{id:'0.9',kind:'bounce',court_uv:[.7,.4]}]},'near').shots[0].landing,[.7,.4])
 assert.equal(personal({...result,edits:[{id:'0.9',kind:'deleted'}]},'near').shots[0].landing,undefined)
 assert.deepEqual(personal(result,'near').shots[0].landing,[.1,.2])
})
test('原片方向下远端的浅球落在下半场',()=>{
 const shots=Array.from({length:5},(_,i)=>({id:String(i),time:i,landing:[.2,.62]}))
 assert.equal(coaching({...personal(clip,'far'),shots}).tag,'底线')
 assert.equal(coaching({...personal(clip,'far'),shots:shots.map(s=>({...s,landing:[.2,.92]}))}).tag,null)
})
