"""The walk as a video. Only the browser itself can tell whether the file is a good one."""

import base64

import pytest
from playwright.sync_api import expect
from test_page import SEEN, address, alone, browser, page, ready  # noqa: F401

# Opens the file in the page and tells its size and how many colours a picture of it has.
WATCH = """async ([content, format]) => {
    const video = document.createElement("video");
    video.muted = true;
    video.src = `data:video/${format};base64,${content}`;
    const pictures = [];
    const look = () => {
        const canvas = document.createElement("canvas");
        [canvas.width, canvas.height] = [video.videoWidth, video.videoHeight];
        const pen = canvas.getContext("2d");
        pen.drawImage(video, 0, 0);
        const { data } = pen.getImageData(0, 0, canvas.width, canvas.height);
        const colors = new Set();
        for (let k = 0; k < data.length; k += 4)
            colors.add(data[k] << 16 | data[k + 1] << 8 | data[k + 2]);
        pictures.push({ colors: colors.size, image: canvas.toDataURL() });
    };
    await new Promise((done, fail) => {
        Object.assign(video, { onended: done, onerror: () => fail("no video") });
        video.requestVideoFrameCallback(look);
        video.play();
    });
    look();
    return { size: [video.videoWidth, video.videoHeight], seconds: video.currentTime, pictures };
}"""


# Keeps the lines about steps that are written into a film.
LISTEN = """() => {
    window.written = [];
    const write = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (text, ...place) {
        if (/^(Step|.*, step) \\d/.test(text)) window.written.push(text);
        return write.call(this, text, ...place);
    };
}"""


def saved(page, act):  # noqa: F811
    with page.expect_download(timeout=60_000) as download:
        act()
    # The page says so for a few seconds, which is less than it takes to watch the film.
    expect(page.locator("#message")).to_contain_text("ml-vissim.")
    content = base64.b64encode(download.value.path().read_bytes()).decode()
    name, _, format = download.value.suggested_filename.partition(".")
    assert name == "ml-vissim" and format in ("mp4", "webm")
    return format, page.evaluate(WATCH, [content, format])


def test_the_walk_is_saved_as_a_video(page):  # noqa: F811
    page.select_option("#speed", "120")
    button = page.locator("#film")
    page.evaluate(LISTEN)

    def film():
        button.click()
        expect(button).to_have_text("Stop and save")

    _, video = saved(page, film)
    stage = page.locator("#surface").bounding_box()
    assert video["size"] == pytest.approx([stage["width"], stage["height"]], abs=2)
    # 300 steps at 120 a second, and the last picture stays for a moment. A slow browser loses some.
    assert video["seconds"] > 1.5
    # One algorithm needs all steps, the other one arrives earlier.
    assert any(", step 300: " in line for line in page.evaluate("written.slice(-2)"))
    first, last = video["pictures"]
    assert first["colors"] > 500 and last["colors"] > 500
    assert first["image"] != last["image"]
    expect(button).to_have_text("Save video")
    expect(page.locator("#now")).to_have_text("300 of 300")


def test_a_film_can_be_ended_early(page):  # noqa: F811
    page.select_option("#speed", "2")
    button = page.locator("#film")
    button.click()
    # The walk begins when the camera runs.
    expect(page.locator("#play")).to_have_attribute("aria-label", "Pause", timeout=15000)
    page.wait_for_timeout(800)
    _, video = saved(page, button.click)
    assert 0.3 < video["seconds"] < 20
    expect(button).to_have_text("Save video")
    # The playback goes on, and a second film begins at the start.
    ready(page)


def test_a_browser_that_cannot_film_says_so(browser, address):  # noqa: F811
    page = browser.new_page()  # noqa: F811
    page.add_init_script(SEEN + "delete window.MediaRecorder")
    page.goto(alone(address))
    ready(page)
    expect(page.locator("#film")).to_have_text("Video not supported")
    expect(page.locator("#film")).to_be_disabled()
    page.close()
