import {test} from 'node:test'
import assert from 'node:assert/strict'
import {netFault} from '../src/netFault.ts'

// A perspective court with the net base at y=172, width 240 px. Each
// sample is a projected vertical offset in metres, positive towards camera.
const corners=[[220,100],[420,100],[470,280],[170,280]]
const near=[1.6,1.2,.8,.44,.07,-.28,-.63,-.62,-.57,-.51,-.38,-.24,-.1,.09,.17,.05,-.02]
const far=[-2.8,-2.4,-2,-1.66,-1.31,-.98,-.66,-.66,-.60,-.53,-.4,-.28,-.15,-.1,-.22,-.30,-.25]
const across=[...far.slice(0,14),.05,.18,.3]
function fixture(ys,side='near') {
  const positions=ys.map(y=>[320,172+y*240/8.23])
  const hit={id:'shot',kind:'hit',side,frame:0,time_s:0}
  const r={fps:25,positions,corners,calibration:'auto',events:[hit],duration:ys.length/25}
  return {r,hit,end:r.duration}
}
function check(ys,side='near') {
  const {r,hit,end}=fixture(ys,side)
  return netFault(r,hit,end)
}

test('球急停后落回本方网脚，远端需看到回弹或停住',()=>{
  assert.equal(check(near),true)
  assert.equal(check(far,'far'),true)
  assert.equal(check([...far.slice(0,14),-.1,-.1,-.1,-.1],'far'),true)
  assert.equal(check(far.slice(0,14),'far'),false)
  assert.equal(check(near,'far'),false)
  assert.equal(check(far,'near'),false)
})

test('正常过网、擦网后过网、挑高和普通弧顶均不判下网',()=>{
  assert.equal(check([...near.slice(0,7),-1,-1.35,-1.5,-1.7,-1.8,-2,-2.1]),false)
  assert.equal(check(across,'far'),false)
  assert.equal(check([...near.slice(0,7),-.65,-.75,-.95,-1.2,-1.6,-1.7,-1.9]),false)
  assert.equal(check(near.map(y=>y-1.1)),false)
  assert.equal(check([.2,-.08,-.30,-.46,-.56,-.60,-.59,-.53,-.43,-.29,-.10,.15,.36]),false)
})

test('短轨迹、遮挡、横向飞离和异常标定都不能作为下网依据',()=>{
  const {r,hit,end}=fixture(near)
  for (const frame of [3,6,9,12]) {
    const positions=r.positions.slice()
    positions[frame]=null
    assert.equal(netFault({...r,positions},hit,end),false)
  }
  const positions=r.positions.map(([x,y],i)=>[x+8*i,y])
  assert.equal(netFault({...r,positions},hit,end),false)
  for (const patch of [{calibration:'estimated'},{corners:[]},{corners:Array(4).fill([0,0])},{fps:0}]) {
    assert.equal(netFault({...r,...patch},hit,end),false)
  }
})

test('截止帧不参与判断，不跨分段或镜头取证',()=>{
  const {r,hit,end}=fixture(near)
  assert.equal(netFault(r,hit,13/25),false)
  const clip={...r,multi:true,corners:[],court_frames:{0:corners},rallies:[{start:0,end}]}
  assert.equal(netFault(clip,hit,end),true)
  assert.equal(netFault({...clip,court_frames:{}},hit,end),false)
  assert.equal(netFault({...clip,rallies:[{start:0,end:13/25},{start:13/25,end}]},hit,end),false)
  const court_frames={0:corners,9:corners.map(([x,y])=>[x+80,y])}
  assert.equal(netFault({...clip,court_frames},hit,end),false)
})

test('红土实拍远端救球撞网，第 348 帧急停，359 帧落地后回弹',()=>{
  // Manually marked singles lines and ball in 1920 × 1080 frames 332–366.
  const raw=[
    [659,226],[654,222],[650,218],[646,217],[642,217],[638,218],[634,221],
    [631,225],[627,232],[624,240],[621,251],[618,263],[615,277],[612,294],
    [609,314],[608,337],[605,363],[600,363],[600,359],[601,357],[602,355],
    [604,355],[604,356],[606,359],[608,363],[609,368],[611,375],[612,383],
    [613,380],[614,374],[614,368],[615,363],[615,361],[616,360],[616,359],
  ]
  const third=([x,y])=>[x/3,y/3]
  const r={calibration:'manual',fps:25,corners:[[722,264],[1184,273],[1880,932],[42,920]].map(third),
    positions:raw.map(third)}
  const hit={frame:0,time_s:0,side:'far',kind:'hit',id:'c'}
  assert.equal(netFault(r,hit,raw.length/25),true)
  assert.equal(netFault(r,hit,28/25),false)
})

// Two frame rates of one partially occluded net shot. Each track starts
// at contact, in the same 640 × 360 coordinate system used by the tracker.
const occluded = [
  [25, [
    null,null,[235,125],[245,108],[251,100],[257,92],[264,84],[268,79],[274,73],
    [278,71],[281,68],[286.5,66],[289,64.5],[292.218,62.902],[294,63],
    null,null,null,null,null,null,null,[299,72.5],null,null,null,null,null,
    [299,75],[299,76.5],[299,77],[299,77],[299,77],[299,76],[299.25,76.75],
    [299.5,77.5],[299.75,78.25],[300,79],[299,80],[299.25,80.25],[299.5,80.5],
    [299.75,80.75],[300,81],[300,81],[300,81],[300+2/3,81+1/3],[301+1/3,81+2/3],
    [302,82],[300,83],[300,83],[300,83],[300,83],[300,84],[300,84+1/3],[300,84+2/3],
    [300,85],[300,85],[300,85]
  ]],
  [30, [
    null,null,[232,130],[238,118.5],[245,108],[251,100],[257,92],[262,87],
    [266,81],[270,77],[274,73],[278,71],[281,68.5],[284,67],[287.5,65],
    [289,64],[291.5,63.5],[294,63],[294.8,63.8],[295.6,64.6],[296.4,65.4],
    [297.2,66.2],[298,67],null,null,null,null,null,null,null,null,null,null,null,
    [299,76],[299,76.5],[299,77],[299,77],[299,77],[299,77],[299.2,77.4],
    [299.4,77.8],[299.6,78.2],[299.8,78.6],[300,79],[299,80],[300.5,78],[302,76],
    [301.5,77.25],[301,78.5],[300.5,79.75],[300,81],[300,81],[301,81],
    [300.75,81.25],[300.5,81.5],[300.25,81.75],[300,82],[300,83],[300,83],
    [300,83],[300,83],[300,83],[300,83],[299+1/3,84],[298+2/3,85],[298,86],
    [299,85.5],[300,85],[299.25,92],[298.5,99],[297.75,106],[297,113]
  ]],
]
for (const [fps,positions] of occluded) {
  test(fps+' fps 近端击球被遮挡，需看到球停在本方网脚',()=>{
    const r={fps,positions,calibration:'auto',corners:[[265.5,45.5],[382.5,46.5],[533.5,212],[107,207.5]]}
    const hit={frame:0,time_s:0,kind:'hit',side:'near'}
    assert.equal(netFault(r,hit,positions.length/fps),true)
    assert.equal(netFault(r,hit,.93),false)
    const jump=positions.map((p,i)=>p&&i>=fps?[p[0]+25,p[1]]:p)
    assert.equal(netFault({...r,positions:jump},hit,2.25),false)
  })
}
