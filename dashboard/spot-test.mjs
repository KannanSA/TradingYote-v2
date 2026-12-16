import { chromium } from "playwright";
import { existsSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
const mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({executablePath: existsSync(mac) ? mac : undefined});
const out = process.env.YOTE_SPOT || resolve("../work/spot");
mkdirSync(out,{recursive:true});
try {
 const page=await browser.newPage({viewport:{width:1440,height:1020}});
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 for(const target of [pathToFileURL(resolve("public/spot.html")).href, process.argv[2]].filter(Boolean)){
   await page.goto(target);
   if(target.startsWith("http")){
     await page.getByRole("button",{name:"Backtest",exact:true}).click();
     const a=page.getByRole("link",{name:/Spot research/});
     assert.equal(await a.getAttribute("href"),"/spot.html");
     await page.goto(new URL("/spot.html",target).href);
   }
   const get=id=>page.locator('#'+id).textContent();
   assert.equal(await get('annual'),'+10.85%');
   assert.equal(await get('net'),'+104.64%');
   assert.equal(await page.locator('#years tr').count(),7);
   assert.equal(await get('prevPick'),'15.26%');
   assert.equal(await page.locator('#auditRows tr').count(),5);
   await page.screenshot({path:resolve(out,'spot-overview.png')});
   await page.locator('#plot').hover();
   assert(await page.locator('#tip').isVisible());
   await page.locator('#passive').check();
   assert.equal(await page.locator('polyline').count(),3);
   await page.locator('#passive').uncheck();
   await page.locator('button[data-p=extended]').click();
   assert.equal(await get('annual'),'+8.82%');
   await page.locator('#period').selectOption('earlier');
   assert.equal(await get('net'),'-0.33%');
   await page.locator('button[data-p=late]').click();
   assert.equal(await get('net'),'+36.55%');
   assert.equal(await page.locator('#trades tr').count(),63);
   await page.locator('#ledger summary').click();
   await page.locator('#filter').selectOption('ETH');
   assert.equal(await page.locator('#trades tr').count(),25);
   assert.equal(await page.locator('#finalists tr').count(),14);
   await page.locator('#period').selectOption('early');
   await page.locator('button[data-p=full]').click();
   for(const width of [320,390,768,1200]){
     await page.setViewportSize({width,height:844});
     assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow '+width);
     if(width===390){
       await page.evaluate(()=>window.scrollTo(0,0));
       await page.screenshot({path:resolve(out,'spot-mobile.png')});
     }
   }
   assert.deepEqual(errors,[]);
   await page.setViewportSize({width:1440,height:1020});
 }
 console.log('Spot report controls, period returns, asset filter, hover, comparison and four widths passed.');
}finally{ await browser.close(); }
