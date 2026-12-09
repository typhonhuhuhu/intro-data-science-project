"""Local research HTTP wrapper. Run: python severity_local_service.py --port8765"""
from severity import ROOT, source_path
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Lock
from severity_runtime import SeverityRuntime

def create_server(port=8765, runtime=None):
    runtime=SeverityRuntime() if runtime is None else runtime
    model_version=getattr(runtime,'model_version','runtime_frozen_region_v1')
    lock=Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,payload):
            data=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path!='/health': return self.reply(404,{'error':'not_found'})
            self.reply(200,{'status':'research_only','model_version':model_version,'source_generalization_accepted':False})
        def do_POST(self):
            if self.path!='/predict': return self.reply(404,{'error':'not_found'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1000000: raise ValueError('Body must contain1..1000000 bytes')
                obj=json.loads(self.rfile.read(size))
                if not isinstance(obj,dict): raise ValueError('Body must be an object')
                with lock: result=runtime.predict(obj.get('records'))
                self.reply(200,result)
            except (ValueError,TypeError,KeyError) as error: self.reply(400,{'error':'invalid_input','message':str(error)})
        def log_message(self,*args): pass
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8765)
    p.add_argument('--model',choices=['existing','b-research'],default='existing')
    args=p.parse_args()
    runtime=None
    if args.model=='b-research':
        from severity_research_b import SeverityResearchB
        runtime=SeverityResearchB()
    print(f'Research endpoint http://127.0.0.1:{args.port}',flush=True)
    server=create_server(args.port,runtime)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
