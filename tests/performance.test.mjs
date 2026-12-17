import {test} from 'node:test'
import assert from 'node:assert/strict'
import {personal,reviewed} from '../src/domain.ts'

const shot={id:'first',kind:'hit',frame:1,time_s:.04,side:'near',stroke:'forehand',hit_uv:[.65,1],image_xy:[360,171]}
const bounce={id:'drop',kind:'bounce',shot_id:'first',frame:11,time_s:.44,court_uv:[.28,.29]}
const answer={id:'second',kind:'hit',side:'far',frame:18,time_s:.72,hit_uv:[.33,.26],image_xy:[270,120]}
const fixture=(events,patch={})=>({
  vision:'contact-review-mix',duration:2,multi:true,calibration:'auto',landing_links:true,
  positions:Array.from({length:50},(_,i)=>[350-4*i,180-3*i]),fps:25,
  rallies:[{start:0,end:2,complete:false,count:events.filter(e=>e.kind==='hit').length}],
  court_frames:{1:[[225,100],[414,100],[470,285],[170,285]]},
  racket_frames:{1:[[[365,175],[367,183]]]},events,...patch,
})
const first=(r)=>personal(r,r.events[0].side).shots[0]
test('分段首拍需有底线高点击球和拍面证据，识别发球不要求进区，尊重人工拍型',()=>{
  const serve={...shot,stroke:undefined}
  const r=fixture([serve,bounce])
  const saved=structuredClone(r)
  assert.equal(reviewed(r)[0].stroke,'serve')
  assert.equal(first(r).success,true)
  assert.equal(first(r).zone,'right')
  assert.deepEqual(r,saved)
  for(const target of [[.7,.24],[.23,.12],[-.05,.33]]){
    const s=first(fixture([serve,{...bounce,court_uv:target}]))
    assert.equal(s.stroke,'serve')
    assert.equal(s.success,false)
  }
  assert.equal(first({...r,racket_frames:{}}).stroke,undefined)
  assert.equal(first({...r,edits:[{id:shot.id,kind:'hit',side:'near',stroke:'unknown'}]}).stroke,undefined)
  assert.equal(first(fixture([shot,bounce])).stroke,'forehand')
  assert.equal(first(fixture([{...serve,image_xy:[360,250]},bounce])).stroke,undefined)
  assert.equal(reviewed(fixture([{...bounce,id:'entry',time_s:0,frame:0,shot_id:undefined},serve,bounce]))[1].stroke,undefined)
})
test('发球左右区取发球人视角，远近端都要过网并落在对角发球区',()=>{
  for(const side of ['near','far']){
    for(const x of [.35,.65]){
      const hit={...shot,side,stroke:'serve',hit_uv:[x,side==='near'?1:0]}
      const target=side==='near'?.32:.68
      const at=(u,v)=>first(fixture([hit,{...bounce,court_uv:[u,v]}]))
      const s=at(1-x,target)
      assert.equal(s.zone,(x<.5)===(side==='near')?'left':'right')
      assert.equal(s.success,true)
      assert.equal(at(x,target).success,false)
      assert.equal(at(1-x,side==='near'?.1:.9).success,false)
      assert.equal(at(1-x,1-target).success,false)
      assert.equal(at(1-x,1-target).fault,'short')
      assert.equal(at(.5,target).outcome,'close')
    }
  }
})
test('失误进入有效分母，区分出边线、出底线、发长、错区和未过网',()=>{
  for(const side of ['near','far']){
    const hit={...shot,side,hit_uv:[.65,side==='near'?1:0]}
    const at=(x,d,stroke='forehand')=>first(fixture([{...hit,stroke},
      {...bounce,court_uv:[x,side==='near'?1-d:d]}]))
    for(const stroke of ['forehand','serve']){
      const cases=[at(.3,.7,stroke),at(1.1,.7,stroke),at(.3,1.1,stroke),at(.4,.38,stroke),at(.99,.68,stroke)]
      assert.deepEqual(cases.slice(0,4).map(s=>s.success),[true,false,false,false])
      assert.deepEqual(cases.slice(1,4).map(s=>s.fault),['wide',stroke==='serve'?'serveLong':'long','short'])
    }
    assert.equal(at(.7,.65,'serve').fault,'wrongBox')
    assert.equal(at(.7,.65,'backhand').success,true)
  }
})
test('旧报告未绑定的本方首弹有连续追踪才计失误，切镜、丢球和无证据均不猜',()=>{
  const loose={...bounce,shot_id:undefined,court_uv:[.44,.57],image_xy:[306,180]}
  const r=fixture([shot,loose])
  for(let j=7;j<=11;j++)r.positions[j][1]=160+5*(j-7)
  assert.equal(first(r).fault,'short')
  assert.equal(first({...r,positions:Array(50).fill(null)}).success,undefined)
  assert.equal(first({...r,rallies:[{start:0,end:.24},{start:.24,end:2}]}).success,undefined)
  assert.equal(first(fixture([shot])).success,undefined)
})
test('人工更正单拍结果可以覆盖自动结果和还原，不改动原始落点与录像标记',()=>{
  const source=fixture([shot,bounce])
  for(const [verdict,result] of [['net',false],['out',false],['unknown',undefined],['in',true]]){
    const corrected=first({...source,edits:[{id:shot.id,side:'near',kind:'hit',verdict}]})
    assert.equal(corrected.success,result)
    assert.equal(corrected.outcome,'manual')
    assert.deepEqual(corrected.landing,verdict==='net'?undefined:bounce.court_uv)
  }
  assert.equal(first(source).success,true)
  assert.deepEqual(first(source).landing,bounce.court_uv)
  assert.equal(shot.verdict,undefined)
})
test('确认出界才计失误，压线、相互矛盾和未配对的落点留待复核',()=>{
  assert.equal(first(fixture([shot,bounce])).success,true)
  const out={...bounce,court_uv:[.25,-.04]}
  assert.equal(first(fixture([shot,out])).success,false)
  const conflict=first(fixture([shot,out,answer]))
  assert.equal(conflict.success,undefined)
  assert.equal(conflict.outcome,'conflict')
  assert.equal(first(fixture([shot,{...bounce,court_uv:[.99,.23]}])).outcome,'close')
  assert.equal(first(fixture([shot,{...bounce,shot_id:'other'}])).success,undefined)
  assert.equal(first(fixture([shot,out,answer],{edits:[{id:'drop',kind:'bounce',court_uv:[.3,0]}]})).success,true)
  assert.equal(first(fixture([shot,bounce,answer],{edits:[{id:'drop',kind:'deleted'}]})).success,undefined)
})
test('有连续球路且对手在网前回击时计成功，不补落点、速度或线路',()=>{
  const r=fixture([shot,answer])
  const s=first(r)
  assert.equal(s.outcome,'return')
  assert.equal(s.success,true)
  for(const key of ['landing','speed','direction'])assert.equal(s[key],undefined)
  assert.equal(first({...r,positions:r.positions.map(()=>null)}).success,undefined)
  assert.equal(first(fixture([shot,{...answer,side:'near'}])).success,undefined)
  assert.equal(first(fixture([shot,{...answer,hit_uv:[.3,.01]}])).success,undefined)
  assert.equal(first(fixture([{...shot,stroke:'serve'},answer])).success,undefined)
  const cuts=[{start:0,end:.3,count:1},{start:.3,end:2,count:1}]
  assert.equal(first({...r,rallies:cuts}).success,undefined)
  assert.equal(first(fixture([shot,bounce],{rallies:cuts})).success,undefined)
})
test('线路由触球点与落点推算，横移很小的过中线球仍属直线，缺几何信息时不强判',()=>{
  const hit={...shot,image_xy:[360,225]}
  const at=u=>first(fixture([hit,{...bounce,court_uv:[u,.3]}])).direction
  assert.equal(at(.24),'cross')
  assert.equal(at(.49),'line')
  assert.equal(at(.8),'line')
  assert.equal(first(fixture([{...hit,hit_uv:undefined},bounce])).direction,undefined)
})
test('仅凭遮挡中推断的截击不能判定这两拍，已有报告结论和其他版本不变',()=>{
  const r=fixture([shot,{...answer,estimated:true},{...bounce,shot_id:answer.id,time_s:1.2,frame:30,court_uv:[.3,.8]}])
  r.positions[answer.frame]=null
  assert.equal(first(r).outcome,'reply')
  assert.equal(personal(r,'far').shots[0].outcome,'contact')
  assert.equal(first(fixture([shot,bounce],{vision:'contact-review'})).success,undefined)
  assert.equal(first(fixture([shot,bounce],{calibration:'estimated'})).success,undefined)
  const s=first(fixture([{...shot,success:false,direction:'cross',speed:79},bounce]))
  assert.equal(s.success,false)
  assert.equal(s.speed,79)
  assert.equal(s.direction,'cross')
})
