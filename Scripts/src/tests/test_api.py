import io

from PIL import Image


def _png(size=(48, 40), color=(10, 200, 30)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model"] == "VOSR_0.5B_os"


def test_normalize(client):
    r = client.post("/normalize", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert (r.headers["X-Width"], r.headers["X-Height"]) == ("192", "160")
    assert Image.open(io.BytesIO(r.content)).size == (192, 160)


def test_preprocess(client):
    r = client.post("/preprocess", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200 and (r.headers["X-Width"], r.headers["X-Height"]) == ("448", "448")


def test_infer(client):
    r = client.post("/infer", files={"file": ("a.png", _png((64, 64)), "image/png")})
    assert r.status_code == 200
    assert Image.open(io.BytesIO(r.content)).size == (256, 256) and r.headers["X-Width"] == "256"


def test_visualize(client):
    files = [("files", ("a.png", _png(), "image/png")), ("files", ("b.png", _png((96, 96)), "image/png"))]
    r = client.post("/visualize", files=files, data={"labels": "a,b"})
    assert r.status_code == 200 and int(r.headers["X-Width"]) == 512


def test_rejects_non_image(client):
    assert client.post("/infer", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 422


def test_rejects_too_large(client):
    assert client.post("/normalize", files={"file": ("a.png", _png((600, 10)), "image/png")}).status_code == 422


def test_rejects_cfg_on_one_step(client):
    r = client.post("/infer?cfg_scale=0.5", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 422


def test_rejects_label_mismatch(client):
    r = client.post("/visualize", files=[("files", ("a.png", _png(), "image/png"))], data={"labels": "a,b"})
    assert r.status_code == 422


def test_rejects_bad_query(client):
    assert client.post("/infer?upscale=99", files={"file": ("a.png", _png(), "image/png")}).status_code == 422
