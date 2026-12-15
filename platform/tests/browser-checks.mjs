// Run inside the CUA browser REPL: await run(tab, outputFolder).
// Only documented CUA/Playwright APIs are used for UI actions.
import {writeFile} from 'node:fs/promises';
export async function run(tab,out){
  const tests=[];
  async function check(name,fn){try{await fn();tests.push({name,status:'passed'})}catch(e){tests.push({name,status:'failed',message:String(e)})}}
  const nav=name=>tab.playwright.getByRole('link',{name,exact:true}).click();
  await check('六个页面导航',async()=>{for(const name of ['数据总览','时空探索','历史查询','智能排序','管理模拟','模型研究']){await nav(name);if(!await tab.playwright.getByRole('heading',{level:1}).isVisible())throw Error(name);}});
  await check('州级选择、指标与 URL 恢复',async()=>{await nav('时空探索');await tab.playwright.locator('.map-wrap[data-ready="true"]').waitFor({state:'visible'});await tab.playwright.getByLabel('地区选择').selectOption('CA');await tab.playwright.getByRole('button',{name:'记录起止间隔中位数',exact:true}).click();await tab.reload();await tab.playwright.locator('.map-wrap[data-ready="true"]').waitFor({state:'visible'});if(!(await tab.url()).includes('metric=median'))throw Error('URL metric missing');if(!await tab.playwright.getByRole('heading',{name:'CA 已锁定区域'}).isVisible())throw Error('State missing');});
  await check('全国及四个局部真实格网',async()=>{for(const layer of ['grid20','los-angeles','bay-area','new-york','miami']){await tab.playwright.getByRole('combobox').first().selectOption(layer);await tab.playwright.locator('.map-wrap[data-ready="true"]').waitFor({state:'visible'});if(!(await tab.url()).includes('layer='+layer))throw Error('Layer URL missing');}});
  await check('历史情景比较',async()=>{await nav('历史查询');await tab.playwright.getByRole('heading',{name:'情景 B',exact:true}).waitFor({state:'visible'});const n=await tab.playwright.locator('.result-n').allTextContents();if(n.length!==2||n[0]===n[1])throw Error('Expected distinct true cohorts');});
  await check('不可行队列参数禁用',async()=>{await nav('管理模拟');await tab.playwright.getByRole('combobox').nth(1).selectOption('30');const disabled=await tab.playwright.getByRole('combobox').nth(3).locator('option').first().getAttribute('disabled');if(disabled===null)throw Error('Impossible deadline enabled');});
  await check('真实时长评价与标签隔离',async()=>{await nav('模型研究');await tab.playwright.getByRole('button',{name:'时长模型',exact:true}).click();await tab.playwright.getByRole('img',{name:'真实混淆矩阵'}).waitFor({state:'visible'});await tab.playwright.getByRole('button',{name:'历史案例回放',exact:true}).click();if(await tab.playwright.getByRole('button',{name:'查看历史真实结果',exact:true}).isEnabled())throw Error('Truth enabled without score');});
  await writeFile(out+'/browser-results.json',JSON.stringify({runner:'CUA in-app browser',tests},null,2));
  return tests;
}
