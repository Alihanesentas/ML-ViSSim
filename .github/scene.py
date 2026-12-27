def tour(size, tag):
    d = dict(p.devices["Pixel 7"]); d.pop("default_browser_type", None); d.update(device_scale_factor=2, viewport=size)
    c = b.new_context(**d); c.add_init_script(SEEN); g = c.new_page(); g.on("pageerror", lambda e: print("ERR", tag, e))
    g.goto(at + "network.html"); g.wait_for_function(DONE)
    g.select_option("#example", label="What a score is worth"); g.wait_for_timeout(500); g.wait_for_function(DONE, timeout=60000); g.locator("#best").click(); g.wait_for_timeout(1200); g.screenshot(path=out / f"{tag}-worth.png")
    c.close()
tour({"width": 360, "height": 640}, "s"); tour({"width": 412, "height": 839}, "p")
