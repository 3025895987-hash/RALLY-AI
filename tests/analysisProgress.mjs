// Exercise the compiled UI with controlled queue responses. No server, video
// analysis or user history is needed. tests/live.mjs covers the full pipeline.
import {chromium} from 'playwright'
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {resolve} from 'node:path'

assert.ok(existsSync('dist/index.html'),'请先执行 npm run build')
const browser=await chromium.launch({headless:true})
try {
  const page=await browser.newPage({viewport:{width:390,height:844},locale:'zh-CN'})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  const job={
    id:'a'.repeat(32),title:'单打训练',createdAt:new Date().toISOString(),
    status:'queued',stage:'等待分析',progress:0,error:null,side:null,duration:null,revision:0,
  }
  let submitted=false
  await page.route('**/*',async(route,request)=>{
    const {pathname}=new URL(request.url())
    if(pathname==='/')return route.fulfill({path:resolve('dist/index.html')})
    if(/^\/assets\/[\w.-]+$/.test(pathname))return route.fulfill({path:resolve('dist'+pathname)})
    if(pathname==='/api/connect')return route.fulfill({json:{urls:[]}})
    if(pathname==='/api/jobs'){
      if(request.method()==='POST'){
        submitted=true
        return route.fulfill({json:job})
      }
      return route.fulfill({json:submitted?[job]:[]})
    }
    if(pathname==='/api/jobs/'+job.id+'/retry'){
      Object.assign(job,{status:'queued',stage:'等待重试',progress:0,error:null})
      return route.fulfill({json:job})
    }
    if(pathname.startsWith('/api/jobs/'+job.id+'/media/'))return route.fulfill({status:204})
    errors.push(pathname)
    return route.fulfill({status:404})
  })

  await page.goto('http://127.0.0.1/')
  await page.locator('.new-hint').waitFor()
  assert.equal(await page.locator('.record').count(),0)
  const button=name=>page.getByRole('button',{name,exact:true})
  async function submit(){
    await page.locator('input[type=file]').setInputFiles(resolve('examples/hardcourt-singles.mp4'))
    await page.evaluate(()=>{
      window.progressValues=[]
      const observer=new MutationObserver(()=>{
        const bar=document.querySelector('.status-panel progress')
        if(bar&&window.progressValues.at(-1)!==bar.value)window.progressValues.push(bar.value)
        if(document.querySelector('.identity'))observer.disconnect()
      })
      observer.observe(document.body,{childList:true,attributes:true,subtree:true})
    })
    await button('开始分析').click()
  }
  async function check(){
    await page.getByText(job.stage,{exact:true}).waitFor()
    assert.equal(await page.locator('.status-panel progress').evaluate(el=>el.value),job.progress)
    assert.equal(await page.locator('.status-panel .num').textContent(),job.progress+'%')
  }
  await submit()
  await check()
  for(const [progress,stage] of [[0,'准备录像'],[37,'分析球路'],[98,'生成个人报告']]){
    Object.assign(job,{status:'running',stage,progress})
    await check()
  }
  Object.assign(job,{status:'failed',error:'录像读取失败'})
  await page.getByText(job.error,{exact:true}).waitFor()
  assert.equal(await page.locator('.status-panel progress').count(),0)
  await button('重新分析').click()
  await page.getByText('等待重试',{exact:true}).waitFor()
  await check()
  Object.assign(job,{status:'ready',stage:'分析完成',progress:100,revision:1})
  await page.locator('.identity').waitFor()
  assert.deepEqual(await page.evaluate(()=>window.progressValues),[0,37,98,0])
  await page.locator('.identity .back-btn').click()
  await page.locator('.record').waitFor()
  // An already completed request must go straight to player selection.
  await submit()
  await page.locator('.identity').waitFor()
  assert.deepEqual(await page.evaluate(()=>window.progressValues),[])
  assert.deepEqual(errors,[])
  console.log('进度与任务状态一致，失败可重试，已完成的任务直接进入球员选择。')
} finally {
  await browser.close()
}
