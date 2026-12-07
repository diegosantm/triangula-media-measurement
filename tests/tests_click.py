from playwright.sync_api import sync_playwright
url=__import__('pathlib').Path(__file__).resolve().parent.parent.joinpath('docs','index.html').as_uri()
with sync_playwright() as p:
    b=p.chromium.launch(); pg=b.new_page(viewport={'width':1366,'height':1000})
    errs=[]; pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto(url); pg.evaluate("localStorage.clear()"); pg.reload(); pg.wait_for_timeout(800)
    hidden = lambda: pg.evaluate("document.getElementById('modal').hidden")
    def hit(tab, cid, fx, fy):
        pg.click(f'#tabs .tab[data-t="{tab}"]'); pg.wait_for_timeout(300)
        loc = pg.locator('#'+cid); loc.scroll_into_view_if_needed(); pg.wait_for_timeout(400)
        bb = loc.bounding_box(); loc.click(position={'x':bb['width']*fx,'y':bb['height']*fy}); pg.wait_for_timeout(250)
        print(cid, 'open' if not hidden() else 'NOT OPEN', '|', pg.inner_text('#m-title'), '|', pg.inner_text('#m-meta')[:14])
        pg.keyboard.press('Escape')
    hit('overview','ch-decomp',0.5,0.85); hit('overview','ch-gap',0.4,0.1)
    hit('plan','ch-wf',0.32,0.45); hit('plan','ch-month',0.2,0.8); hit('plan','ch-fcline',0.5,0.5)
    hit('mmm','ch-share',0.2,0.08); hit('mmm','ch-roici',0.2,0.08)
    hit('incr','ch-tests',0.3,0.12); hit('brand','ch-bl',0.6,0.04); hit('dec','ch-realloc',0.12,0.6)
    print('ERR', errs); b.close()
