from flask import Flask, jsonify, render_template, request, send_file
from pathlib import Path
from threading import Lock, Thread
from research_engine import ResearchEngine, ROOT
import traceback

app=Flask(__name__)
engine=ResearchEngine()
job_lock=Lock()

@app.get('/')
def home(): return render_template('research.html')
@app.get('/api/videos')
def videos(): return jsonify({'videos':engine.videos()})
@app.get('/api/status')
def status(): return jsonify(engine.status)
@app.post('/api/process')
def process():
    data=request.get_json(silent=True) or {}
    path=data.get('path','')
    try:
        engine.resolve_video_path(path)
        stride=int(data.get('stride',2))
        confidence=float(data.get('confidence',.30))
        if stride < 1:
            raise ValueError('Frame stride must be at least 1.')
        if not (0.0 < confidence <= 1.0):
            raise ValueError('Confidence threshold must be between 0 (exclusive) and 1.')
    except (TypeError, ValueError) as e:
        return jsonify({'error':str(e)}),400
    with job_lock:
        if engine.status.get('state')=='processing':
            return jsonify({'error':'A processing job is already running.'}),409
        engine.status={'state':'processing','message':f'Starting {Path(path).name}','progress':0}
    def job():
        try: engine.process(path, stride, confidence)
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
