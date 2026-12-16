import { chromium } from "playwright";
import { existsSync,mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
const mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({executablePath:existsSync(mac)?mac:undefined});
const out=process.env.YOTE_SWARM||resolve("../work/swarm");
mkdirSync(out,{recursive:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1040}});
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 for(const url of [pathToFileURL(resolve("public/swarm.html")).href,process.argv[2]].filter(Boolean)){
   await page.goto(url);
   if(url.startsWith("http")){
     await page.getByRole("button",{name:"Backtest",exact:true}).click();
     let href=await page.getByRole("link",{name:/Swarm vs hold/}).getAttribute("href");
     assert.equal(href,"/swarm.html");
     await page.goto(new URL(href,url).href);
   }
   const get=id=>page.locator("#"+id).textContent();
   assert.equal(await get("years"),"5 / 7");
   assert.equal(await get("rolling"),"46 / 72");
   assert.equal(await get("balance"),"30,102.80");
   assert.equal(await get("cagr"),"+73.93%");
   assert.equal(await get('priorDD'),'37.63%');
   assert.equal(await page.locator('#auditRows tr').count(),6);
   await page.screenshot({path:resolve(out,"overview.png")});
   await page.locator("#plot").hover();
   assert(await page.locator("#tip").isVisible());
   await page.locator("#scale").uncheck();
   await page.locator('[data-i="13"]').click();
   assert.match(await get("hint"),/2021-02-01/);
   await page.locator('[data-cost="stress"]').click();
   assert.equal(await get("rolling"),"44 / 72");
   assert.equal(await get("dd"),"-24.10%");
   await page.locator('[data-cost="base"]').click();
   for(const [k,d] of Object.entries({earlier:"-28.91%",extended:"-30.50%",late:"-23.00%",early:"-23.69%",full:"-23.69%"})){
     await page.locator("#period").selectOption(k);
     assert.equal(await get("dd"),d);
   }
   await page.locator("#scale").check();
   await page.locator("#sizing summary").click();
   assert.equal(await page.locator("#sizeRows tr").count(),9);
   assert.match(await get("sizeRows"),/18.17%/);
   await page.locator('[data-cost="stress"]').click();
   assert.match(await get("sizeRows"),/18.11%/);
   await page.locator('[data-cost="base"]').click();
   await page.locator("summary").first().click();
   assert.equal(await page.locator("#costs tr").count(),7);
   for(const width of [320,390,768,1200]){
      await page.setViewportSize({width,height:875});
      await page.evaluate(()=>window.scrollTo(0,0));
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"overflow "+width);
      if(width===390)await page.screenshot({path:resolve(out,"mobile.png")});
   }
   await page.setViewportSize({width:1440,height:1040});
   assert.deepEqual(errors,[]);
 }
 console.log("Benchmark link, 5 account periods, costs, rolling starts, log scale, hover, details and four widths passed.");
}finally{await browser.close();}
