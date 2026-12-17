import assert from 'node:assert/strict'
import {test} from 'node:test'
import {calories,personal,validWeight,movement} from '../src/domain.ts'

const report={duration:90, events:[],calibration:'manual',
 distance:{near:100.3, far:30.4},tracked_seconds:{near:90,far:52.1},active_seconds:{near:60,far:39}}
test('按侧读取追踪距离、有效时长，不随击球改判或手动分段重复累计',()=>{
 const near=personal({...report,rallies:[{count:0,start:0,end:30},{count:1,start:30,end:90}]},'near')
 assert.deepEqual([near.distance,near.tracked,near.active],[100.3,90,60])
 assert.deepEqual(movement(report,'far'),{distance:30.4,tracked:52.1,active:39})
 assert.equal(calories(near.active,70),9.8)
 assert.equal(calories(near.active,80),11.2)
 assert.equal(calories(3600,70),588)
})
test('缺失、未校准和静止是三种不同状态',()=>{
 assert.deepEqual(movement({...report,calibration:'estimated'},'near'),{})
 assert.deepEqual(movement({duration:90,events:[]},'far'),{})
 assert.deepEqual(movement({...report,distance:{near:88}},'far'),{})
 assert.deepEqual(movement({...report,tracked_seconds:undefined},'far'),{distance:30.4})
 assert.deepEqual(movement({...report,distance:{far:0},active_seconds:{far:0}},'far'),{distance:0,tracked:52.1,active:0})
 assert.equal(calories(0,70),0)
 for(const seconds of [undefined,null,-1,NaN,Infinity])assert.equal(calories(seconds,70),undefined)
 for(const seconds of [-1,Infinity,NaN,53])assert.equal(movement({...report,active_seconds:{far:seconds}},'far').active,undefined)
})
test('体重保留一位小数，拒绝错误值',()=>{
 for(const kg of [undefined,0,19,301,-25,Infinity,NaN,99.12,'70']){
   assert.equal(validWeight(kg),false)
   assert.equal(calories(60,kg),undefined)
 }
 for(const kg of [20,63.4,70,120.9,300])assert.equal(validWeight(kg),true)
})
