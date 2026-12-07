import sys, json
from playwright.sync_api import sync_playwright
url = __import__('pathlib').Path(__file__).resolve().parent.parent.joinpath('docs','index.html').as_uri()
out = str(__import__('pathlib').Path(__file__).resolve().parent / 'screenshots')
import os; os.makedirs(out, exist_ok=True)
tabs = ['overview','plan','mmm','incr','brand','dec','val']
with sync_playwright() as p:
    b = p.chromium.launch()
    for lang in ['pt','en']:
        for vw,vh,tag in [(1366,900,'d'),(390,844,'m')]:
            if tag=='m' and lang=='en': continue
            pg = b.new_page(viewport={'width':vw,'height':vh})
            errs=[]
            pg.on('console', lambda m: errs.append(m.type+': '+m.text) if m.type in ('error','warning') else None)
            pg.on('pageerror', lambda e: errs.append('PAGEERROR '+str(e)))
            pg.goto(url); pg.wait_for_timeout(600)
            pg.evaluate(f"localStorage.clear(); localStorage.setItem('triangula.lang','{lang}')"); pg.reload(); pg.wait_for_timeout(700)
            for tb in tabs:
                pg.set_viewport_size({'width':vw,'height':vh})
                pg.click(f'#tabs .tab[data-t="{tb}"]'); pg.wait_for_timeout(400)
                h = pg.evaluate('document.documentElement.scrollHeight')
                pg.set_viewport_size({'width':vw,'height':h}); pg.wait_for_timeout(1200)
                pg.screenshot(path=f'{out}/{lang}_{tag}_{tb}.png')
            print(lang, tag, 'errors:', errs[:8])
            pg.close()
    b.close()
