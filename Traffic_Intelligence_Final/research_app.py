from flask import Flask, jsonify, render_template, request, send_file
from pathlib import Path
from threading import Thread
from research_engine import ResearchEngine, ROOT
import traceback

app=Flask(__name__)
engine=ResearchEngine()

@app.get('/')
def home(): return render_template('research.html')
@app.get('/api/videos')
def videos(): return jsonify({'videos':engine.videos()})
@app.get('/api/status')
def status(): return jsonify(engine.status)
@app.post('/api/process')
def process():
    data=request.get_json(silent=True) or {}
    if engine.status.get('state')=='processing': return jsonify({'error':'A processing job is already running.'}),409
    path=data.get('path','')
    def job():
        try: engine.process(path, data.get('stride',2), data.get('confidence',.30))
        except Exception as e:
            engine.status={'state':'error','message':str(e),'details':traceback.format_exc()}
    Thread(target=job,daemon=True).start()
    return jsonify({'started':True,'message':'Video analysis started.'}),202
@app.get('/api/latest')
def latest(): return jsonify(engine.latest or {})
@app.get('/media/<path:filename>')
def media(filename):
    p=(ROOT/filename).resolve()
    if ROOT.resolve() not in p.parents or not p.is_file(): return jsonify({'error':'File not found'}),404
    return send_file(p, as_attachment=False, conditional=True, mimetype='video/mp4' if p.suffix.lower()=='.mp4' else None)
@app.get('/download/<path:filename>')
def download(filename):
    p=(ROOT/filename).resolve()
    if ROOT.resolve() not in p.parents or not p.is_file(): return jsonify({'error':'File not found'}),404
    return send_file(p,as_attachment=True)
if __name__=='__main__':
    print('\nTRAFFIC INTELLIGENCE RESEARCH PLATFORM')
    print('Open http://127.0.0.1:5000')
    app.run(host='127.0.0.1',port=5000,debug=False,threaded=True)
