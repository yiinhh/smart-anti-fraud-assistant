from http.server import ThreadingHTTPServer
from threading import Thread
import json
import urllib.request
import urllib.error
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scripts.serve_api import make_handler


def test_local_http_api():
    v = TfidfVectorizer(analyzer="char", ngram_range=(2, 3))
    x = v.fit_transform(["课程安排正常", "图书馆开放", "安全风险测试", "风险提示案例"])
    model = {"vectorizer":v, "classifier":LogisticRegression().fit(x, [0,0,1,1]),
             "threshold":.5, "score_type":"uncalibrated_probability", "model_name":"test"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, "http://localhost:5173"))
    thread = Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(url+"/health",timeout=5) as r:
            assert json.load(r)["status"]=="ok"
        req=urllib.request.Request(url+"/predict",data=json.dumps({"text":"课程安排正常"}).encode(),
                                   headers={"Content-Type":"application/json","Origin":"http://localhost:5173"})
        with urllib.request.urlopen(req,timeout=5) as r:
            data=json.load(r)
            assert data["label"] in ("normal","suspected_fraud")
            assert r.headers["Access-Control-Allow-Origin"]=="http://localhost:5173"
            assert "notice" in data and "较短" in data["notice"]
        req=urllib.request.Request(url+"/predict",data=b'{"text":""}',headers={"Content-Type":"application/json"})
        try:
            urllib.request.urlopen(req,timeout=5)
        except urllib.error.HTTPError as e:
            assert e.code==400 and "error" in json.load(e)
        else:
            raise AssertionError("Expected bad input rejection")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
